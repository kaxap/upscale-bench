"""
upscale-bench runner for Lightricks/ltxv-spatial-upscaler-0.9.7: a convolutional 2x upsampler for the 128-channel
latents of the LTX-Video 0.9.7 VAE (32x spatial, 8x temporal compression). In LTX's multi-scale pipeline it sits
between a low-resolution generation pass and a short high-resolution refinement pass of the 13B video model; here it
is applied to real video on its own, without the refinement pass (which would need the 13B model).

    ltxv-upscaler        LTX VAE encode -> latent upsampler 2x -> LTX VAE decode (timestep 0, no decode noise)
    ltxv-vae-roundtrip   LTX VAE encode -> decode at the input size -> Lanczos 2x (control: what the VAE alone costs)

The LTX VAE needs 8k + 1 frames (49 ok) and sides divisible by 32: 320x240 inputs are reflect-padded to 320x256 and the
output is cropped back.

    uv run python run.py
    uv run python run.py --experiments sr2x_ref --methods ltxv-upscaler --clips closeup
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
import torch.nn.functional as F  # noqa: E402
from diffusers import AutoencoderKLLTXVideo  # noqa: E402
from diffusers.pipelines.ltx.modeling_latent_upsampler import LTXLatentUpsamplerModel  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

GROUP = "ltxv-spatial-upscaler"
REPO, REVISION = "Lightricks/ltxv-spatial-upscaler-0.9.7", "c96c168c2bd8bbc82c9fe8259e5f89f8b2ea293f"
METHODS = ["ltxv-upscaler", "ltxv-vae-roundtrip"]


def to_pixels(frames: np.ndarray, device, dtype) -> tuple[torch.Tensor, tuple[int, int]]:
    """[T, H, W, 3] uint8 -> [1, 3, T, H', W'] in [-1, 1], reflect-padded to multiples of 32; returns the padding"""
    x = torch.from_numpy(frames).to(device).permute(3, 0, 1, 2)[None].float() / 127.5 - 1.0
    pad_h, pad_w = (-frames.shape[1]) % 32, (-frames.shape[2]) % 32
    if pad_h or pad_w:
        x = F.pad(x[0], (0, pad_w, 0, pad_h), mode="reflect")[None]
    return x.to(dtype), (pad_h, pad_w)


def to_frames(pixels: torch.Tensor, height: int, width: int) -> np.ndarray:
    pixels = pixels[:, :, :, :height, :width]
    return ((pixels[0].float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).contiguous().cpu().numpy()


@torch.no_grad()
def decode(vae, latents: torch.Tensor) -> torch.Tensor:
    timestep = torch.zeros(latents.shape[0], device=latents.device, dtype=latents.dtype) if vae.config.timestep_conditioning else None
    return vae.decode(latents, timestep, return_dict=False)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["sr2x_native", "sr2x_ref"])
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    path = snapshot_download(REPO, revision=REVISION, allow_patterns=["vae/*", "latent_upsampler/*", "model_index.json"])
    vae = AutoencoderKLLTXVideo.from_pretrained(path, subfolder="vae", torch_dtype=dtype).eval().to(device)
    upsampler = LTXLatentUpsamplerModel.from_pretrained(path, subfolder="latent_upsampler", torch_dtype=dtype).eval().to(device)
    vae.enable_tiling()  # diffusers' default 512 px tiles; only kicks in above that size
    environment = benchio.environment(device, diffusers=diffusers.__version__, repo=REPO, revision=REVISION,
                                      dtype=str(dtype).removeprefix("torch."), vae_tiling="diffusers default (512 px tiles)")
    meter = benchio.Meter(device)
    if device.type == "cuda":  # untimed warm-up
        with torch.no_grad():
            x, _ = to_pixels(np.zeros((9, 64, 64, 3), np.uint8), device, dtype)
            decode(vae, upsampler(vae.encode(x).latent_dist.mode()))
    for experiment in args.experiments:
        for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
            frames = benchio.load_input(clip_dir)
            latents = None
            for name in args.methods:
                path_out = benchio.output_path(GROUP, experiment, clip, name)
                if path_out.exists() and not args.force:
                    print(f"skip {experiment}/{clip}/{path_out.name} (exists)", flush=True)
                    continue
                record = {"method": name, "experiment": experiment, "clip": clip, "environment": environment}
                with torch.no_grad():
                    with meter.phase(record, "encode"):
                        x, (pad_h, pad_w) = to_pixels(frames, device, dtype)
                        latents = vae.encode(x).latent_dist.mode()
                    record["latent_shape_in"] = list(latents.shape)
                    record["padding"] = [pad_h, pad_w]
                    height, width = frames.shape[1:3]
                    if name == "ltxv-upscaler":
                        with meter.phase(record, "upscale"):
                            upscaled = upsampler(latents)
                        with meter.phase(record, "decode"):
                            output = to_frames(decode(vae, upscaled), 2 * height, 2 * width)
                        record["native_scale"] = 2
                    else:
                        with meter.phase(record, "decode"):
                            output = to_frames(decode(vae, latents), height, width)
                        with meter.phase(record, "resize"):
                            output = benchio.resize(output, meta["target_size"], "lanczos")
                benchio.save(path_out, output, record, meta)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    meter.close()


if __name__ == "__main__":
    main()
