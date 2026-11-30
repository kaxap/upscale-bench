"""
upscale-bench runner for Swin2SR (Conde et al. 2022): a SwinV2 transformer for image super-resolution and compressed
image restoration, run frame by frame (no temporal model). All three checkpoints are trained with an L1 (PSNR) loss,
so they restore rather than invent texture.

    swin2sr-classical-x2    caidas/swin2SR-classical-sr-x2-64        bicubic-downscaled DIV2K/Flickr2K, 2x native
    swin2sr-realworld-x4    caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr  BSRGAN real-world degradations, 4x
    swin2sr-compressed-x4   caidas/swin2SR-compressed-sr-x4-48       JPEG-compressed low-resolution input, 4x
    (4x outputs are resized to the 2x target with Lanczos)

    uv run python run.py
    uv run python run.py --experiments sr2x_ref --methods swin2sr-classical-x2 --clips closeup
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import benchio  # noqa: E402

benchio.model_cache(HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import Swin2SRForImageSuperResolution  # noqa: E402

GROUP = "swin2sr"
METHODS = {
    "swin2sr-classical-x2": ("caidas/swin2SR-classical-sr-x2-64", "cee1c923c6a37361c6e5650b65dcf4be821e5d52"),
    "swin2sr-realworld-x4": ("caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr", "bb13f02e45e88d00b6c202b3fbe6a181af144606"),
    "swin2sr-compressed-x4": ("caidas/swin2SR-compressed-sr-x4-48", "1079c3c5fcea8a2c047b270ac8f4c6c18adb27c9"),
}


@torch.no_grad()
def upscale(model, frames: np.ndarray, device: torch.device) -> np.ndarray:
    out = []
    for frame in frames:
        x = torch.from_numpy(frame).to(device).permute(2, 0, 1)[None].float() / 255.0
        y = model(pixel_values=x).reconstruction.clamp(0, 1)  # the model pads to its window size and crops back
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
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    meter = benchio.Meter(device)
    for name in args.methods:
        repo, revision = METHODS[name]
        model = Swin2SRForImageSuperResolution.from_pretrained(repo, revision=revision).eval().to(device)
        scale = model.config.upscale
        environment = benchio.environment(device, transformers=transformers.__version__, repo=repo, revision=revision,
                                          dtype="float32 (TF32 matmuls)")
        warmed = set()
        for experiment in args.experiments:
            for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
                path = benchio.output_path(GROUP, experiment, clip, name)
                if path.exists() and not args.force:
                    print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                    continue
                frames = benchio.load_input(clip_dir)
                if frames.shape[1:] not in warmed and device.type == "cuda":
                    upscale(model, frames[:1], device)
                    warmed.add(frames.shape[1:])
                record = {"method": name, "experiment": experiment, "clip": clip, "environment": environment,
                          "native_scale": scale}
                with meter.phase(record, "upscale"):
                    output = upscale(model, frames, device)
                if scale != 2:
                    with meter.phase(record, "resize"):
                        output = benchio.resize(output, meta["target_size"], "lanczos")
                    record["resize_to_target"] = "lanczos"
                benchio.save(path, output, record, meta)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    meter.close()


if __name__ == "__main__":
    main()
