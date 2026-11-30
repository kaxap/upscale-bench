"""
upscale-bench runner for Kandinsky 6.0 VSR 2.0 (kandinskylab, 2026): the video super-resolution stage of the
Kandinsky 6.0 video family as a diffusers pipeline (`Kandinsky6SRPipeline`). The low-resolution video is encoded once
by the K-VAE (16x spatial, 4x temporal), a 2x latent upscaler (3.65B bank) lifts overlapping tiles to the trained
tile size (512x768 or 512x512 px at the output), a 1.41B SR DiT distilled with pi-Flow refines every tile in 2 model
evaluations, and the decoded tiles are blended with Hann windows. Attention is flex attention with a sparse block
mask, compiled with torch.compile (Triton; `triton-windows` on Windows), as the model card requires.

    kandinsky6-vsr   kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers, bf16, resolution_scale 2,
                     num_inference_steps 2 (the card's required value), lq_noise_scale 0.7 (default), seed 1137 (the
                     card's example), model CPU offload (the card's setting; all modules do not fit 16 GB at once)

A 2x tile covers at least 256x256 input px, so smaller inputs (sr2x_ref's 320x240) are reflect-padded to 256 rows
and the output is cropped back. To fit 16 GB without changing the output, the K-VAE decodes in 4-frame segments and its
large convolutions run in height slices (see patch_vae_memory): one 512x768 tile then decodes at a 10 GB peak in ~4 s,
instead of 19.5 GB (spilling into system memory, ~35 s) or, with diffusers' defaults, a request for ~76 GB.

    uv run python run.py
    uv run python run.py --experiments sr2x_ref --clips closeup
"""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import benchio  # noqa: E402

benchio.model_cache(HERE)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # offloading fragments the cache

import diffusers  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from diffusers import Kandinsky6SRPipeline  # noqa: E402
from PIL import Image  # noqa: E402

GROUP, NAME = "kandinsky6-vsr", "kandinsky6-vsr"
REPO, REVISION = "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers", "97dec7ebe8b617aecbaac1938d265c7b6cdb35a3"
STEPS, SCALE, SEED, MIN_SIDE = 2, 2, 1137, 256
VAE_SEGMENT_FRAMES, VAE_CONV_CHUNK = 4, 500_000_000  # diffusers defaults: 16 frames, 2e9 elements
VAE_CONV_ROWS_ELEMENTS = 20_000_000  # input elements per height slice of a large K-VAE convolution


def patch_vae_memory() -> None:
    """
    Fits the K-VAE into 16 GB without changing its output.
    1. Shorter decode segments and conv time-chunks (module constants; the code carries the causal padding across
       segments, so results match a single pass).
    2. Large convolutions are split along the frame height: each slice is convolved with exactly the input rows its
       output rows need (kernel halo included; zero rows outside the frame, as the layer's own zero padding would
       add), and written into a preallocated output. Measured before: decoding one 512x768 tile peaked at 13.4 GB above
       the resident models, enough to spill on a 16 GB card.
    """
    import diffusers.models.autoencoders.autoencoder_kandinsky6_sr as kvae
    import torch.nn.functional as F

    kvae.SEGMENT_FRAMES, kvae.CONV_CHUNK_ELEMENTS = VAE_SEGMENT_FRAMES, VAE_CONV_CHUNK
    original_forward = kvae.Kandinsky6SRSafeConv3d.forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        (kt, kh, kw), (st, sh, sw), (pt, ph, pw) = self.kernel_size, self.stride, self.padding
        if (x.numel() <= VAE_CONV_ROWS_ELEMENTS or self.padding_mode != "zeros" or self.dilation != (1, 1, 1)
                or isinstance(self.padding, str)):
            return original_forward(self, x)
        height = x.size(3)
        out_t = (x.size(2) + 2 * pt - kt) // st + 1
        out_h = (height + 2 * ph - kh) // sh + 1
        out_w = (x.size(4) + 2 * pw - kw) // sw + 1
        rows_per_slice = max(1, VAE_CONV_ROWS_ELEMENTS // (x.numel() // height) // sh)
        out = x.new_empty((x.size(0), self.out_channels, out_t, out_h, out_w))
        for o0 in range(0, out_h, rows_per_slice):
            o1 = min(o0 + rows_per_slice, out_h)
            i0, i1 = o0 * sh - ph, (o1 - 1) * sh - ph + kh  # input rows needed, in unpadded coordinates
            piece = x[:, :, :, max(i0, 0): min(i1, height)]
            if i0 < 0 or i1 > height:
                piece = F.pad(piece, (0, 0, max(0, -i0), max(0, i1 - height)))
            out[:, :, :, o0:o1] = F.conv3d(piece, self.weight, self.bias, self.stride, (pt, 0, pw), self.dilation, self.groups)
        return out

    kvae.Kandinsky6SRSafeConv3d.forward = forward


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["sr2x_native", "sr2x_ref"])
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--no-compile", action="store_true", help="eager flex attention (needs far more memory)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    patch_vae_memory()
    torch._inductor.config.max_autotune = True
    pipe = Kandinsky6SRPipeline.from_pretrained(REPO, revision=REVISION, torch_dtype=torch.bfloat16)
    # the latent-upscaler bank holds an x2 and an x4 model (1.83B parameters each) and moves both to the GPU; only the
    # x2 one is used at resolution_scale 2, so the x4 one is dropped (3.7 GB of VRAM)
    scales = list(pipe.latent_upscaler.config.scales)
    for index, scale in enumerate(scales):
        if scale != SCALE:
            pipe.latent_upscaler._models[index] = torch.nn.Identity()
    pipe.enable_model_cpu_offload()
    pipe.transformer.set_attention_backend("flex")
    if not args.no_compile:
        pipe.transformer.compile_repeated_blocks(fullgraph=True)
    pipe.set_progress_bar_config(disable=True)
    environment = benchio.environment(device, diffusers=diffusers.__version__, repo=REPO, revision=REVISION,
                                      dtype="bfloat16", steps=STEPS, resolution_scale=SCALE, seed=SEED,
                                      attention="flex", compiled=not args.no_compile, cpu_offload="model",
                                      vae_segment_frames=VAE_SEGMENT_FRAMES, vae_conv_chunk_elements=VAE_CONV_CHUNK,
                                      vae_conv_rows_elements=VAE_CONV_ROWS_ELEMENTS)
    meter = benchio.Meter(device)

    def restore(frames: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        height, width = frames.shape[1:3]
        pad_h, pad_w = max(0, MIN_SIDE - height) + (-max(height, MIN_SIDE)) % 16, max(0, MIN_SIDE - width) + (-max(width, MIN_SIDE)) % 16
        if pad_h or pad_w:
            frames = np.pad(frames, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        video = [Image.fromarray(frame) for frame in frames]
        out = pipe(video=video, resolution_scale=SCALE, num_inference_steps=STEPS,
                   generator=torch.Generator("cuda").manual_seed(SEED), output_type="np").frames[0]
        out = np.asarray(out)[:, : SCALE * height, : SCALE * width]
        return (np.clip(out, 0, 1) * 255.0).round().astype(np.uint8), (pad_h, pad_w)

    for experiment in args.experiments:
        warmed = False
        for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
            path = benchio.output_path(GROUP, experiment, clip, NAME)
            if path.exists() and not args.force:
                print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                continue
            frames = benchio.load_input(clip_dir)
            if not warmed:  # untimed full pass: compilation + autotuning for these exact shapes
                restore(frames)
                warmed = True
            record = {"method": NAME, "experiment": experiment, "clip": clip, "environment": environment, "native_scale": SCALE}
            with meter.phase(record, "upscale"):
                output, padding = restore(frames)
            record["padding"] = list(padding)
            benchio.save(path, np.ascontiguousarray(output), record, meta)
    meter.close()


if __name__ == "__main__":
    main()
