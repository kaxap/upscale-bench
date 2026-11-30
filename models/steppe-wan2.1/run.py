"""
upscale-bench runner for TensorForger/Steppe-Wan2.1.

Pipeline per clip: RGB frames -> Wan 2.1 VAE encode (cached) -> Steppe latent upscaler (2x space and/or 2x time)
-> Wan 2.1 VAE decode -> uint8 RGB frames in work/outputs/steppe-wan2.1/<experiment>/<clip>/<config>.npy, with a
JSON sidecar holding the settings, per-phase wall time and per-phase peak RSS.

The upscale mode follows the experiment's meta.json: spatial when target_size != input_size, temporal when
target_frames != input_frames (both = 2x resolution and 2x frame rate in one pass).

    uv run python run.py --experiment sr2x_ref --configs steppe-200M-1step steppe-20M-1step
    uv run python run.py --experiment sr2x_native --clips closeup --configs steppe-200M-1step
    uv run --no-sync python run.py --device cuda ...   # after `uv sync --no-group cpu --group cu128`

Device and precision: --device auto picks CUDA when available, else the CPU. --vae-dtype auto picks bfloat16 on
CUDA, and on the CPU bfloat16 only when oneDNN has native bf16 kernels (AVX-512 BF16 / AMX); otherwise float32,
because emulated bf16 convolutions are slower than float32 ones. Steppe itself always runs in bfloat16.

Decode tiling (outputs above 640x480 only): --tile-grid auto splits the frame into 2x2 tiles on the CPU (~6 GB of RAM
at 1280x960) and 3x3 tiles on CUDA (~7 GB of VRAM allocated). The 2x2 tiles allocate 12.7 GB on a GPU and reserve
more; on a 16 GB card under Windows that spills into shared system memory and the decode gets ~3.5x slower.

GPU timing hygiene: before anything is timed, the VAE gets a small warm-up pass and every Steppe model one pass per
input shape; every timed phase starts from an emptied CUDA cache. GPU outputs are bit-identical from run to run.
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
os.environ.setdefault("HF_HOME", str(HERE / ".cache" / "hf"))

import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
from diffusers import AutoencoderKLWan  # noqa: E402
from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402
from PIL import Image  # noqa: E402
import steppe  # noqa: E402
from steppe import UpscaleSettings, load_upscaler_file  # noqa: E402

GROUP = "steppe-wan2.1"
STEPPE_REPO = "TensorForger/Steppe-Wan2.1"
STEPPE_REVISION = "8dab912655c383d835647f488aaba4bec45aefe1"
VAE_REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
VAE_REVISION = "0fad780a534b6463e45facd96134c9f345acfa5b"
WORK = ROOT / "work"
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        sys.exit("--device cuda: this torch build has no CUDA (torch %s); run `uv sync --no-group cpu --group cu128` "
                 "and then `uv run --no-sync ...`" % torch.__version__)
    return torch.device(name)


def resolve_vae_dtype(name: str, device: torch.device) -> str:
    if name != "auto":
        return name
    if device.type == "cuda":
        return "bfloat16"
    native_bf16 = torch.backends.mkldnn.is_available() and torch.ops.mkldnn._is_mkldnn_bf16_supported()
    return "bfloat16" if native_bf16 else "float32"


class PeakMemory:
    """
    Samples the process RSS every 50 ms; `phase()` reports wall time and the peak RSS seen inside the block, plus the
    peak allocated VRAM on CUDA (synchronizing first, so the time covers the GPU work).
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.process = psutil.Process()
        self.peak = 0
        self.running = True
        threading.Thread(target=self._sample, daemon=True).start()

    def _sample(self) -> None:
        while self.running:
            self.peak = max(self.peak, self.process.memory_info().rss)
            time.sleep(0.05)

    @contextmanager
    def phase(self, record: dict, name: str):
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.device)
            # hand blocks cached by the previous phase back to the driver: on a 16 GB card the Steppe upscale's cache
            # plus a 640x480 decode otherwise exceed the VRAM, and Windows silently spills into system memory (~3x slower)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
        self.peak = self.process.memory_info().rss
        start = time.perf_counter()
        yield
        if cuda:
            torch.cuda.synchronize(self.device)
        record[f"{name}_seconds"] = round(time.perf_counter() - start, 3)
        record[f"{name}_peak_rss_gb"] = round(max(self.peak, self.process.memory_info().rss) / 2**30, 3)
        if cuda:
            record[f"{name}_peak_vram_gb"] = round(torch.cuda.max_memory_allocated(self.device) / 2**30, 3)


def load_vae(dtype: torch.dtype, device: torch.device) -> AutoencoderKLWan:
    path = snapshot_download(VAE_REPO, revision=VAE_REVISION, allow_patterns=["vae/*"])
    vae = AutoencoderKLWan.from_pretrained(path, subfolder="vae", torch_dtype=dtype).eval().requires_grad_(False)
    vae.to(device)
    if dtype == torch.bfloat16 and device.type == "cpu":
        # oneDNN/AMX picks much faster kernels for channels-last bf16 convolutions on CPU (~2.5x here)
        for module in vae.modules():
            if isinstance(module, torch.nn.Conv3d):
                module.weight.data = module.weight.data.to(memory_format=torch.channels_last_3d)
            elif isinstance(module, torch.nn.Conv2d):
                module.weight.data = module.weight.data.to(memory_format=torch.channels_last)
    return vae


def to_pixels(frames: np.ndarray, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """[T, H, W, 3] uint8 -> [1, 3, T, H, W] in [-1, 1]"""
    pixels = torch.from_numpy(frames).permute(3, 0, 1, 2)[None].float() / 127.5 - 1.0
    if dtype == torch.bfloat16 and device.type == "cpu":
        pixels = pixels.to(memory_format=torch.channels_last_3d)
    return pixels.to(device=device, dtype=dtype)


def to_frames(pixels: torch.Tensor) -> np.ndarray:
    """[1, 3, T, H, W] in [-1, 1] -> [T, H, W, 3] uint8"""
    return ((pixels[0].float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).contiguous().cpu().numpy()


@torch.no_grad()
def encode(vae: AutoencoderKLWan, frames: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    """returns float32 latents on the CPU"""
    assert (frames.shape[0] - 1) % 4 == 0, "the Wan VAE needs 1 + 4k frames"
    # always untiled: diffusers also tiles the encode while tiling is on (left on by the last tiled decode) and the
    # frame is larger than a tile, which would make the latents depend on the order of the runs
    vae.disable_tiling()
    return vae.encode(to_pixels(frames, dtype, vae.device)).latent_dist.mode().float().cpu()


@torch.no_grad()
def decode(vae: AutoencoderKLWan, latents: torch.Tensor, dtype: torch.dtype, grid: int) -> np.ndarray:
    """grid: 0 = untiled, n = n x n spatial tiles with a 64 px blended overlap"""
    height, width = latents.shape[-2] * 8, latents.shape[-1] * 8
    if grid:
        # tile sides are multiples of 8 (one latent pixel); 2x2 at 1280x960 = 576x736 tiles (~6 GB of RAM on the CPU),
        # 3x3 = 416x528 tiles (~9 GB of VRAM)
        tile_h, tile_w = (-(-size // (grid * 8)) * 8 + 96 for size in (height, width))
        vae.enable_tiling(
            tile_sample_min_height=tile_h, tile_sample_min_width=tile_w,
            tile_sample_stride_height=tile_h - 64, tile_sample_stride_width=tile_w - 64,
        )
    else:
        vae.disable_tiling()
    return to_frames(vae.decode(latents.to(device=vae.device, dtype=dtype)).sample)


@torch.no_grad()
def warm_up_vae(vae: AutoencoderKLWan, dtype: torch.dtype) -> None:
    """one small untimed encode + tiled decode, so CUDA context, kernel loading and cuDNN setup are not timed"""
    frames = np.random.default_rng(0).integers(0, 256, (5, 128, 128, 3), dtype=np.uint8)
    decode(vae, encode(vae, frames, dtype), dtype, grid=2)


def warm_up_upscaler(upscaler, latents: torch.Tensor, settings: UpscaleSettings) -> None:
    """an untimed pass on the real input: the first call at a new shape is ~0.4 s slower (CUDA library heuristics)"""
    upscaler.upscale(latents, replace(settings, steps=1) if settings.steps else settings)


def lanczos(frames: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.stack([np.asarray(Image.fromarray(frame).resize(size, Image.Resampling.LANCZOS)) for frame in frames])


def cached_latents(vae, frames: np.ndarray, dtype: torch.dtype, cache: Path, memory: PeakMemory, record: dict) -> torch.Tensor:
    if cache.exists():
        payload = torch.load(cache, map_location="cpu")
        record.update(payload["record"])
        return payload["latents"]
    encode_record: dict = {}
    with memory.phase(encode_record, "encode"):
        latents = encode(vae, frames, dtype)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"latents": latents, "record": encode_record}, cache)
    record.update(encode_record)
    return latents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--vae-dtype", choices=["auto", *DTYPES], default="auto",
                        help="auto: bfloat16 on CUDA and on CPUs with native bf16, else float32")
    parser.add_argument("--threads", type=int, default=os.cpu_count(), help="CPU threads")
    parser.add_argument("--tile", choices=["auto", "on", "off"], default="auto",
                        help="spatial tiling of the VAE decode; auto = on above 640x480 output")
    parser.add_argument("--tile-grid", choices=["auto", "2", "3", "4"], default="auto",
                        help="n x n decode tiles when tiling; auto = 2 on the CPU, 3 on CUDA")
    parser.add_argument("--suffix", default="", help="appended to the output name, e.g. @fp32vae")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    configs = json.loads((HERE / "configs.json").read_text(encoding="utf-8"))
    device = resolve_device(args.device)
    vae_dtype = resolve_vae_dtype(args.vae_dtype, device)
    dtype = DTYPES[vae_dtype]
    print(f"device {device}, VAE {vae_dtype}, torch {torch.__version__}", flush=True)
    tile_grid = (3 if device.type == "cuda" else 2) if args.tile_grid == "auto" else int(args.tile_grid)
    memory = PeakMemory(device)
    vae = load_vae(dtype, device)
    if device.type == "cuda":
        warm_up_vae(vae, dtype)
    upscalers: dict[str, object] = {}
    warmed: set[tuple] = set()
    experiment_dir = WORK / "inputs" / args.experiment
    clips = args.clips or sorted(p.name for p in experiment_dir.iterdir())
    environment = {
        "torch": torch.__version__, "steppe": steppe.__version__, "python": platform.python_version(),
        "os": platform.platform(), "cpu": platform.processor() or platform.machine(), "threads": args.threads,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "vae_dtype": vae_dtype,
        "steppe_revision": STEPPE_REVISION, "vae_repo": VAE_REPO, "vae_revision": VAE_REVISION,
    }

    for clip in clips:
        clip_dir = experiment_dir / clip
        meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
        frames = np.load(clip_dir / "input.npy")
        spatial = meta["target_size"] != meta["input_size"]
        temporal = meta["target_frames"] != meta["input_frames"]
        target_w, target_h = meta["target_size"]
        tile = args.tile == "on" or (args.tile == "auto" and target_w * target_h > 640 * 480)
        grid = tile_grid if tile else 0
        out_dir = WORK / "outputs" / GROUP / args.experiment / clip
        digest = hashlib.sha256(frames.tobytes()).hexdigest()[:16]
        latent_cache = WORK / "cache" / GROUP / f"latents_{digest}_{vae_dtype}_{device.type}.pt"

        for name in args.configs:
            config = configs[name]
            out_path = out_dir / f"{name}{args.suffix}.npy"
            if out_path.exists() and not args.force:
                print(f"skip {args.experiment}/{clip}/{out_path.name} (exists)", flush=True)
                continue
            record = {"method": name + args.suffix, "config": config, "experiment": args.experiment, "clip": clip,
                      "spatial": spatial, "temporal": temporal, "tiled_decode": tile,
                      "decode_tile_grid": grid or None, "environment": environment}
            kind = config["kind"]
            if kind == "floor":
                if not (clip_dir / "reference.npy").exists():
                    print(f"skip {name}: no reference for {args.experiment}", flush=True)
                    continue
                reference = np.load(clip_dir / "reference.npy")
                with memory.phase(record, "encode"):
                    latents = encode(vae, reference, dtype)
                with memory.phase(record, "decode"):
                    output = decode(vae, latents, dtype, grid)
            else:
                latents = cached_latents(vae, frames, dtype, latent_cache, memory, record)
                if kind == "roundtrip":
                    if temporal:
                        print(f"skip {name}: roundtrip is defined for spatial experiments only", flush=True)
                        continue
                    with memory.phase(record, "decode"):
                        output = decode(vae, latents, dtype, grid=0)
                    with memory.phase(record, "resize"):
                        output = lanczos(output, (target_w, target_h))
                else:
                    if config["file"] not in upscalers:
                        path = hf_hub_download(STEPPE_REPO, config["file"], revision=STEPPE_REVISION)
                        upscalers.clear()
                        upscalers[config["file"]] = load_upscaler_file(path)
                        upscalers[config["file"]].model.to(device)
                    upscaler = upscalers[config["file"]]
                    settings = UpscaleSettings(
                        spatial=spatial, temporal=temporal, hff=config["hff"], guidance=config["guidance"],
                        steps=config.get("steps"), shift=config.get("shift"), seed=config.get("seed", 0),
                        temporal_window=config.get("temporal_window", 0),
                        temporal_context=config.get("temporal_context", 2),
                    )
                    shape_key = (config["file"], tuple(latents.shape), spatial, temporal,
                                 settings.temporal_window, settings.temporal_context)
                    if device.type == "cuda" and shape_key not in warmed:
                        warm_up_upscaler(upscaler, latents, settings)
                        warmed.add(shape_key)
                    record["resolved_settings"] = {
                        k: v for k, v in vars(upscaler.resolve_settings(settings)).items()
                    }
                    with memory.phase(record, "upscale"):
                        upscaled = upscaler.upscale(latents, settings)
                    record["latent_shape_in"] = list(latents.shape)
                    record["latent_shape_out"] = list(upscaled.shape)
                    with memory.phase(record, "decode"):
                        output = decode(vae, upscaled, dtype, grid)
            assert output.shape[0] == meta["target_frames"], (output.shape, meta)
            assert (output.shape[2], output.shape[1]) == (target_w, target_h), (output.shape, meta)
            phases = [k for k in record if k.endswith("_seconds")]
            record["frames_out"] = int(output.shape[0])
            record["seconds_total"] = round(sum(record[k] for k in phases), 3)
            record["seconds_per_output_frame"] = round(record["seconds_total"] / output.shape[0], 4)
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_path, output)
            out_path.with_suffix(".json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
            print(f"{args.experiment}/{clip}/{out_path.name}: {output.shape} "
                  + " ".join(f"{k}={record[k]}" for k in record if k.endswith(("_seconds", "_gb"))), flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    memory.running = False


if __name__ == "__main__":
    sys.exit(main())
