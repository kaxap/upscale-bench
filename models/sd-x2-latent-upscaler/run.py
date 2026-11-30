"""
upscale-bench runner for stabilityai/sd-x2-latent-upscaler (Stability AI / Katherine Crowson, 2023): a
text-conditioned diffusion model that doubles the resolution of Stable Diffusion VAE latents (k-diffusion Euler
sampler). Run on real video frame by frame: SD VAE encode -> 20 Euler steps at 2x -> SD VAE decode. There is no
temporal model; every frame gets the same noise seed, which is the most temporally stable choice available.
Frames are reflect-padded to multiples of 64 px and the output is cropped back.

    sd-x2-latent   empty prompt, guidance 0, 20 steps (the model card's settings, without its descriptive prompt),
                   seed 0 for every frame, fp16

    uv run python run.py
    uv run python run.py --experiments sr2x_ref --clips closeup
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import benchio  # noqa: E402

benchio.model_cache(HERE)

import diffusers  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from diffusers import StableDiffusionLatentUpscalePipeline  # noqa: E402
from PIL import Image  # noqa: E402

GROUP = "sd-x2-latent-upscaler"
REPO, REVISION = "stabilityai/sd-x2-latent-upscaler", "416b1f2c11d0abe15a73e2f30c697c408dfdb2a9"
NAME, STEPS, GUIDANCE, SEED = "sd-x2-latent", 20, 0.0, 0


@torch.no_grad()
def upscale(pipe, frames: np.ndarray, device) -> np.ndarray:
    """frames are reflect-padded to multiples of 64 px (the 2x latent must pass the UNet's three 2x downsamplings)"""
    height, width = frames.shape[1:3]
    pad = ((0, (-height) % 64), (0, (-width) % 64), (0, 0))
    out = []
    for frame in frames:
        generator = torch.Generator(device).manual_seed(SEED)
        image = pipe(prompt="", image=Image.fromarray(np.pad(frame, pad, mode="reflect")), num_inference_steps=STEPS,
                     guidance_scale=GUIDANCE, generator=generator, output_type="np").images[0]
        out.append((np.clip(image[: 2 * height, : 2 * width], 0, 1) * 255.0).round().astype(np.uint8))
    return np.stack(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["sr2x_native", "sr2x_ref"])
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    pipe = StableDiffusionLatentUpscalePipeline.from_pretrained(REPO, revision=REVISION, torch_dtype=torch.float16,
                                                                use_safetensors=True).to(device)
    pipe.set_progress_bar_config(disable=True)
    environment = benchio.environment(device, diffusers=diffusers.__version__, repo=REPO, revision=REVISION,
                                      steps=STEPS, guidance=GUIDANCE, prompt="", seed=SEED, dtype="float16")
    meter = benchio.Meter(device)
    warmed = set()
    for experiment in args.experiments:
        for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
            path = benchio.output_path(GROUP, experiment, clip, NAME)
            if path.exists() and not args.force:
                print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                continue
            frames = benchio.load_input(clip_dir)
            if frames.shape[1:] not in warmed:
                upscale(pipe, frames[:1], device)
                warmed.add(frames.shape[1:])
            record = {"method": NAME, "experiment": experiment, "clip": clip, "environment": environment, "native_scale": 2}
            with meter.phase(record, "upscale"):
                output = upscale(pipe, frames, device)
            benchio.save(path, output, record, meta)
    meter.close()


if __name__ == "__main__":
    main()
