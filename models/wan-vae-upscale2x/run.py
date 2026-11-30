"""
upscale-bench runner for spacepxl/Wan2.1-VAE-upscale2x: the Wan 2.1 video VAE with an unchanged encoder and a decoder
fine-tuned (L1 + LPIPS + FDL + GAN losses, real images only) to output 12 channels that pixel-shuffle into a 2x frame.
The released decoder ("imageonly") was trained on single images only, so it is applied per frame:

    wan-vae-upscale2x                every frame encoded and decoded on its own as a 1-frame Wan "video" (the image
                                     mode the decoder was trained for), 2x decode, pixel-shuffle
    wan-vae-upscale2x-videolatents   the whole 49-frame clip encoded as one video latent (4x temporal compression,
                                     the latent a Wan video generation produces) and decoded with the 2x decoder.
                                     Only the first latent frame decodes correctly: the decoder's temporal layers were
                                     never trained for 2x output, so frames 2-49 lose ~11 dB and shift colour (kept to
                                     document that; a video version of the decoder is announced on the model card)

    uv run python run.py
    uv run python run.py --experiments sr2x_ref --methods wan-vae-upscale2x --clips closeup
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
from diffusers import AutoencoderKLWan  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

GROUP = "wan-vae-upscale2x"
REPO, REVISION = "spacepxl/Wan2.1-VAE-upscale2x", "384fb7de682e60bd54b59d6eea810ca9d9993497"
SUBFOLDER = "diffusers/Wan2.1_VAE_upscale2x_imageonly_real_v1"


def to_pixels(frames: np.ndarray, device, dtype) -> torch.Tensor:
    """[T, H, W, 3] uint8 -> [1, 3, T, H, W] in [-1, 1]"""
    return (torch.from_numpy(frames).permute(3, 0, 1, 2)[None].float() / 127.5 - 1.0).to(device=device, dtype=dtype)


def to_frames(pixels: torch.Tensor) -> np.ndarray:
    """[1, 3, T, H, W] in [-1, 1] -> [T, H, W, 3] uint8"""
    return ((pixels[0].float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).contiguous().cpu().numpy()


METHODS = ["wan-vae-upscale2x", "wan-vae-upscale2x-videolatents"]
IMAGE_BATCH = 7  # frames per call in image mode (batch dimension); 49 = 7 x 7


@torch.no_grad()
def encode(vae, frames: np.ndarray, dtype) -> torch.Tensor:
    assert (frames.shape[0] - 1) % 4 == 0, "the Wan VAE needs 1 + 4k frames"
    vae.disable_tiling()
    return vae.encode(to_pixels(frames, vae.device, dtype)).latent_dist.mode()


@torch.no_grad()
def decode_2x(vae, latents: torch.Tensor) -> np.ndarray:
    vae.disable_tiling()
    out = vae.decode(latents, return_dict=False)[0]                       # [B, 12, T, H, W]
    out = F.pixel_shuffle(out.movedim(2, 1), upscale_factor=2).movedim(1, 2)  # [B, 3, T, 2H, 2W]
    return np.concatenate([to_frames(out[i:i + 1]) for i in range(out.shape[0])])


@torch.no_grad()
def encode_images(vae, frames: np.ndarray, dtype) -> torch.Tensor:
    """every frame as its own 1-frame clip: [T, H, W, 3] -> latents [T, 16, 1, h, w]"""
    vae.disable_tiling()
    pixels = to_pixels(frames, vae.device, dtype)[0].transpose(0, 1)[:, :, None]  # [T, 3, 1, H, W]
    return torch.cat([vae.encode(pixels[i:i + IMAGE_BATCH]).latent_dist.mode() for i in range(0, len(pixels), IMAGE_BATCH)])


@torch.no_grad()
def decode_images_2x(vae, latents: torch.Tensor) -> np.ndarray:
    return np.concatenate([decode_2x(vae, latents[i:i + IMAGE_BATCH]) for i in range(0, len(latents), IMAGE_BATCH)])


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
    path = snapshot_download(REPO, revision=REVISION, allow_patterns=[f"{SUBFOLDER}/*"])
    vae = AutoencoderKLWan.from_pretrained(path, subfolder=SUBFOLDER, torch_dtype=dtype).eval().requires_grad_(False).to(device)
    environment = benchio.environment(device, diffusers=diffusers.__version__, repo=REPO, revision=REVISION,
                                      subfolder=SUBFOLDER, dtype=str(dtype).removeprefix("torch."))
    meter = benchio.Meter(device)
    if device.type == "cuda":  # untimed warm-up: CUDA context, cuDNN heuristics
        decode_2x(vae, encode(vae, np.zeros((5, 128, 128, 3), np.uint8), dtype))
    warmed = set()
    for name in args.methods:
        for experiment in args.experiments:
            for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
                out_path = benchio.output_path(GROUP, experiment, clip, name)
                if out_path.exists() and not args.force:
                    print(f"skip {experiment}/{clip}/{out_path.name} (exists)", flush=True)
                    continue
                frames = benchio.load_input(clip_dir)
                image_mode = name == "wan-vae-upscale2x"
                if image_mode and device.type == "cuda" and frames.shape[1:] not in warmed:
                    decode_images_2x(vae, encode_images(vae, frames[:IMAGE_BATCH], dtype))
                    warmed.add(frames.shape[1:])
                record = {"method": name, "experiment": experiment, "clip": clip, "environment": environment,
                          "native_scale": 2, "mode": "per-frame image" if image_mode else "video latents"}
                with meter.phase(record, "encode"):
                    latents = encode_images(vae, frames, dtype) if image_mode else encode(vae, frames, dtype)
                with meter.phase(record, "decode"):
                    output = decode_images_2x(vae, latents) if image_mode else decode_2x(vae, latents)
                benchio.save(out_path, output, record, meta)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    meter.close()


if __name__ == "__main__":
    main()
