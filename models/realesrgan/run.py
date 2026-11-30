"""
upscale-bench runner for Real-ESRGAN (Wang et al. 2021): a frame-wise RRDB GAN trained on synthetic real-world
degradations (blur, noise, JPEG). No temporal model: every frame is upscaled on its own.

    realesrgan-x2plus   official RealESRGAN_x2plus (2x native)          github.com/xinntao/Real-ESRGAN release v0.2.1
    realesrgan-x4plus   official RealESRGAN_x4plus (4x, then Lanczos down to the 2x target)
                        safetensors repack Comfy-Org/Real-ESRGAN

    uv run python run.py                                  # both methods, sr2x_native + sr2x_ref, all clips
    uv run python run.py --experiments sr2x_ref --methods realesrgan-x2plus --clips closeup
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import benchio  # noqa: E402

benchio.model_cache(HERE)

import numpy as np  # noqa: E402
import spandrel  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

GROUP = "realesrgan"
METHODS = {
    "realesrgan-x2plus": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "sha256": "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
    },
    "realesrgan-x4plus": {
        "repo": "Comfy-Org/Real-ESRGAN", "revision": "5fd49b7b278836f48af63ecd314d0f98ab336105",
        "file": "RealESRGAN_x4plus.safetensors",
    },
}


def fetch(name: str) -> Path:
    spec = METHODS[name]
    if "repo" in spec:
        return Path(hf_hub_download(spec["repo"], spec["file"], revision=spec["revision"]))
    path = HERE / ".cache" / "weights" / spec["url"].rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(spec["url"], path.with_suffix(".part"))
        path.with_suffix(".part").rename(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        raise SystemExit(f"{path.name}: sha256 {digest} does not match the pinned {spec['sha256']}")
    return path


@torch.no_grad()
def upscale(model, frames: np.ndarray, device: torch.device, dtype: torch.dtype) -> np.ndarray:
    out = []
    for frame in frames:
        x = torch.from_numpy(frame).to(device).permute(2, 0, 1)[None].to(dtype) / 255.0
        y = model(x).float().clamp(0, 1)
        out.append((y[0].permute(1, 2, 0) * 255.0).round().to(torch.uint8).cpu().numpy())
    return np.stack(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["sr2x_native", "sr2x_ref"])
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    meter = benchio.Meter(device)
    for name in args.methods:
        weights = fetch(name)
        descriptor = spandrel.ModelLoader(device=device).load_from_file(weights)
        model = descriptor.model.eval().to(dtype)
        environment = benchio.environment(device, spandrel=spandrel.__version__, weights=weights.name,
                                          architecture=descriptor.architecture.name, model_scale=descriptor.scale,
                                          dtype=str(dtype).removeprefix("torch."), **{k: v for k, v in METHODS[name].items()})
        warmed = set()
        for experiment in args.experiments:
            for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
                path = benchio.output_path(GROUP, experiment, clip, name)
                if path.exists() and not args.force:
                    print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                    continue
                frames = benchio.load_input(clip_dir)
                if frames.shape[1:] not in warmed and device.type == "cuda":
                    upscale(model, frames[:2], device, dtype)  # untimed: cuDNN autotuning for this shape
                    warmed.add(frames.shape[1:])
                record = {"method": name, "experiment": experiment, "clip": clip, "environment": environment,
                          "native_scale": descriptor.scale}
                with meter.phase(record, "upscale"):
                    output = upscale(model, frames, device, dtype)
                if descriptor.scale != 2:
                    with meter.phase(record, "resize"):
                        output = benchio.resize(output, meta["target_size"], "lanczos")
                    record["resize_to_target"] = "lanczos"
                benchio.save(path, output, record, meta)
        del model, descriptor
        if device.type == "cuda":
            torch.cuda.empty_cache()
    meter.close()


if __name__ == "__main__":
    main()
