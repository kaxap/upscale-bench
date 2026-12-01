"""
upscale-bench runner for DOVE (Chen et al., NeurIPS 2025, "Efficient One-Step Diffusion Model for Real-World Video
Super-Resolution"): CogVideoX1.5-5B fine-tuned in two stages (latent, then pixel space) to restore a bilinearly
upscaled video in one transformer step. The input is upscaled by the factor, encoded by the CogVideoX VAE, refined by
one transformer evaluation at timestep 399 with the empty prompt, and decoded.

    dove   ZhengChen1999/DOVE (transformer, T5 text encoder) + the stock CogVideoX1.5-5B VAE, bf16, upscale 2

The upscale factor is a free parameter of DOVE's script (bilinear upscale, then refinement; the authors run it at 4x,
and at 1x for RealVSR and MVSR4x), so 2x is native here. The Hub repo has no VAE folder: DOVE trains only the
transformer, and its sibling SparkVSR ships the stock CogVideoX1.5-5B VAE byte for byte, so that VAE is used.

The per-clip computation is the authors' own process_video from inference_script.py at a pinned commit (downloaded at
run time; its unused imports decord and pyiqa are stubbed). As in the authors' runs (--is_vae_st), the VAE uses
slicing and tiling. Seed 42 (the script's default), reset for every clip: the VAE encoding samples its posterior.

    uv run python run.py
    uv run python run.py --experiments sr2x_ref --clips closeup
"""

import argparse
import importlib.util
import sys
import types
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import benchio  # noqa: E402

benchio.model_cache(HERE)

import diffusers  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from diffusers import AutoencoderKLCogVideoX, CogVideoXDPMScheduler, CogVideoXPipeline  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

GROUP, NAME = "dove", "dove"
CODE_COMMIT = "1a499a84bb6733f71ba5a9cf20394f2373f635ba"  # zhengchen1999/DOVE main
REPO, REVISION = "ZhengChen1999/DOVE", "55ea86b7b2fbad77019a300e785b7fe1be065924"
VAE_REPO, VAE_REVISION = "zai-org/CogVideoX1.5-5B", "fdc5267c90b5c06492985b966e43aae984e189e0"
SCALE, SEED, NOISE_STEP, SR_NOISE_STEP = 2, 42, 0, 399  # inference_script.py defaults (upscale 4 there)


def load_dove_script():
    """the authors' inference_script.py; decord (video reading) and pyiqa (metrics) are not used here"""
    import torchvision.io

    if not hasattr(torchvision.io, "write_video"):  # removed from recent torchvision; the script only imports it
        torchvision.io.write_video = None
    decord = types.ModuleType("decord")
    decord.bridge = types.SimpleNamespace(set_bridge=lambda name: None)
    sys.modules.setdefault("decord", decord)
    sys.modules.setdefault("pyiqa", types.ModuleType("pyiqa"))
    path = HERE / ".cache" / "src" / f"dove-{CODE_COMMIT[:7]}" / "inference_script.py"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/zhengchen1999/DOVE/{CODE_COMMIT}/inference_script.py"
        urllib.request.urlretrieve(url, path.with_suffix(".part"))
        path.with_suffix(".part").rename(path)
    spec = importlib.util.spec_from_file_location("dove_inference_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def empty_prompt_embedding(model_path: Path, max_length: int, dtype: torch.dtype) -> torch.Tensor:
    """T5 embedding of "" exactly as process_video computes it when no cached embedding exists; cached on disk"""
    cache = HERE / ".cache" / f"empty_prompt_embedding_{REVISION[:7]}.safetensors"
    if not cache.exists():
        from transformers import T5EncoderModel, T5Tokenizer

        tokenizer = T5Tokenizer.from_pretrained(model_path, subfolder="tokenizer")
        encoder = T5EncoderModel.from_pretrained(model_path, subfolder="text_encoder", torch_dtype=dtype).to("cuda")
        ids = tokenizer("", padding="max_length", max_length=max_length, truncation=True, add_special_tokens=True,
                        return_tensors="pt").input_ids
        with torch.no_grad():
            embedding = encoder(ids.to("cuda"))[0].cpu()
        del encoder
        torch.cuda.empty_cache()
        save_file({"prompt_embedding": embedding.contiguous()}, cache)
    return load_file(cache)["prompt_embedding"]


def swap_transformer(pipe, device: torch.device) -> None:
    """Keeps the VAE on the GPU and moves the 11 GB transformer there only for its forward pass. (diffusers' model CPU
    offload does not work with the authors' code: it sends the video to pipe.vae.device, which reports the CPU while the
    VAE is offloaded, and the offload hook moves only the VAE, not its input, to the GPU.)"""
    pipe.vae.to(device)
    transformer = pipe.transformer.to("cpu")
    forward = transformer.forward

    def forward_on_gpu(*args, **kwargs):
        transformer.to(device)
        try:
            return forward(*args, **kwargs)
        finally:
            transformer.to("cpu")
            torch.cuda.empty_cache()

    transformer.forward = forward_on_gpu


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["sr2x_native", "sr2x_ref"])
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device, dtype = torch.device("cuda"), torch.bfloat16
    dove = load_dove_script()
    model_path = Path(snapshot_download(REPO, revision=REVISION))
    vae_path = Path(snapshot_download(VAE_REPO, revision=VAE_REVISION, allow_patterns=["vae/*"]))
    vae = AutoencoderKLCogVideoX.from_pretrained(vae_path, subfolder="vae", torch_dtype=dtype)
    pipe = CogVideoXPipeline.from_pretrained(model_path, vae=vae, text_encoder=None, tokenizer=None, torch_dtype=dtype)
    pipe.scheduler = CogVideoXDPMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    embedding = empty_prompt_embedding(model_path, pipe.transformer.config.max_text_seq_length, dtype)
    swap_transformer(pipe, device)  # transformer (11 GB) and VAE activations take turns on the GPU
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    environment = benchio.environment(device, diffusers=diffusers.__version__, repo=REPO, revision=REVISION,
                                      vae=f"{VAE_REPO}@{VAE_REVISION}", code_commit=CODE_COMMIT, dtype="bfloat16",
                                      upscale=SCALE, upscale_mode="bilinear", noise_step=NOISE_STEP,
                                      sr_noise_step=SR_NOISE_STEP, seed=SEED, vae_slicing_tiling=True,
                                      cpu_offload="transformer between calls")
    meter = benchio.Meter(device)

    def restore(frames: np.ndarray) -> np.ndarray:
        assert (len(frames) - 1) % 8 == 0 and frames.shape[1] % 16 == 0 and frames.shape[2] % 16 == 0  # no padding
        torch.manual_seed(SEED)
        video = torch.from_numpy(frames).permute(0, 3, 1, 2).float()  # [F, C, H, W], 0..255, as the script reads it
        video = F.interpolate(video, size=(frames.shape[1] * SCALE, frames.shape[2] * SCALE), mode="bilinear",
                              align_corners=False)
        video = (video / 255.0 * 2.0 - 1.0)[None].permute(0, 2, 1, 3, 4).contiguous()  # [1, C, F, H, W], -1..1
        with torch.no_grad():
            out = dove.process_video(pipe=pipe, video=video, prompt="", noise_step=NOISE_STEP,
                                     sr_noise_step=SR_NOISE_STEP, empty_prompt_embedding=embedding)
        out = out[0].permute(1, 2, 3, 0).float().cpu()  # [F, H, W, C], 0..1
        return (out * 255.0).round().to(torch.uint8).numpy()

    warmed = set()
    for experiment in args.experiments:
        for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
            path = benchio.output_path(GROUP, experiment, clip, NAME)
            if path.exists() and not args.force:
                print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                continue
            frames = benchio.load_input(clip_dir)
            if frames.shape[1:] not in warmed:  # untimed: first-call CUDA / cuDNN setup at this frame size
                restore(frames[:9])
                warmed.add(frames.shape[1:])
            record = {"method": NAME, "experiment": experiment, "clip": clip, "environment": environment,
                      "native_scale": SCALE}
            with meter.phase(record, "upscale"):
                output = restore(frames)
            benchio.save(path, output, record, meta)
            print(f"{experiment}/{clip}: {record['upscale_seconds']:.1f} s", flush=True)
    meter.close()


if __name__ == "__main__":
    main()
