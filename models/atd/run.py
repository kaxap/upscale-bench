"""
upscale-bench runner for ATD (Adaptive Token Dictionary, Zhang et al., CVPR 2024) as trained by Philip Hofmann for
real web photos: 4xRealWebPhoto_v3_atd, fine-tuned from the official ATD SRx4 model on photos degraded like web uploads
(noise, JPEG and WebP re-compression down to quality 40, re-scaling, a little lens blur). The author recommends it over
his later DRCT-L model. Frame-wise, no temporal model; 4x, then Lanczos down to the 2x target.

    atd-4x-realwebphoto   Phips/4xRealWebPhoto_v3_atd (4x -> Lanczos)

    uv run python run.py                                  # sr2x_native + sr2x_ref, all clips
    uv run python run.py --experiments sr2x_ref --clips closeup
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import benchio  # noqa: E402

benchio.model_cache(HERE)

import numpy as np  # noqa: E402
import spandrel  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

GROUP = "atd"
METHODS = {
    "atd-4x-realwebphoto": {
        "repo": "Phips/4xRealWebPhoto_v3_atd", "revision": "f472be3ac8a6616c106c71aa364730b8545e4296",
        "file": "4xRealWebPhoto_v3_atd.safetensors",
    },
}


def pick_dtype(descriptor, device: torch.device) -> torch.dtype:
    # float32: spandrel 0.4.1's ATD keeps some attention tensors in float32 and fails in bfloat16 ("expected scalar type
    # Float but found BFloat16"); TF32 matmuls keep it fast (outputs are rounded to 8 bits anyway)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    return torch.float32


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
    meter = benchio.Meter(device)
    for name in args.methods:
        spec = METHODS[name]
        weights = Path(hf_hub_download(spec["repo"], spec["file"], revision=spec["revision"]))
        descriptor = spandrel.ModelLoader(device=device).load_from_file(weights)
        dtype = pick_dtype(descriptor, device)
        model = descriptor.model.eval().to(dtype)
        environment = benchio.environment(device, spandrel=spandrel.__version__, weights=weights.name,
                                          architecture=descriptor.architecture.name, model_scale=descriptor.scale,
                                          dtype=str(dtype).removeprefix("torch."), tf32=device.type == "cuda", **spec)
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
                print(f"{experiment}/{clip}: {record['upscale_seconds']:.1f} s", flush=True)
        del model, descriptor
        if device.type == "cuda":
            torch.cuda.empty_cache()
    meter.close()


if __name__ == "__main__":
    main()
