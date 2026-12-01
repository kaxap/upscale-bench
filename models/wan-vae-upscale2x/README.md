# Report card: Wan2.1 VAE upscale2x (spacepxl)

> The Wan 2.1 video VAE with an unchanged encoder and a decoder fine-tuned (L1 + LPIPS + FDL + GAN losses, real
> images only) to output 12 channels that pixel-shuffle into a 2x frame. Made to clean up Wan / Qwen-Image generations
> and to double their resolution at decode time. Tested here on real video: Wan encode → 2x decode, the same latent
> path as [Steppe](../steppe-wan2.1/README.md) minus its latent upscaler.

| | |
|---|---|
| model | [spacepxl/Wan2.1-VAE-upscale2x](https://huggingface.co/spacepxl/Wan2.1-VAE-upscale2x) @ `384fb7d`, `diffusers/Wan2.1_VAE_upscale2x_imageonly_real_v1` · Apache-2.0 |
| code | 🧨 diffusers 0.35.2 `AutoencoderKLWan` + `pixel_shuffle`, as on the model card |
| methods | `wan-vae-upscale2x`: every frame encoded and decoded on its own as a 1-frame Wan "video", the image mode the decoder was trained for (default) · `wan-vae-upscale2x-videolatents`: the whole 49-frame clip as one video latent (4x temporal compression, what a Wan video generation produces) |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128, bfloat16 |
| date | 2026-11-30 |

## Verdict

**The best result on this video among the latent-space methods, and a better choice than Steppe, but only per
frame.** Decoding every frame as an image, the 2x decoder adds real detail (hff 0.28) while staying closer to the
input than Steppe does (back-projection 45.2 vs 40.9 dB). Against ground truth its LPIPS beats Lanczos (0.035 vs
0.038; Steppe 0.044), which besides it only the bicubic-matched Swin2SR classical, the classic video models
(BasicVSR, BasicVSR++, EDVR, VRT) and Stream-DiffVSR manage. Faces keep their identity, with a little grain on top.
It flickers less than Steppe (warp error 1.15 vs 1.37) and is 2.6x faster (0.34 vs 0.88 s per 1280x960 frame). **On Wan video latents it is broken**, as its
"imageonly" name warns: only the first latent frame decodes correctly. Every later frame comes out ~11 dB worse,
with a grid pattern and a colour shift (ΔE00 9.3). So it cannot replace the decoder inside a Wan video generation yet;
a video version is announced on the model card.

| question | answer on this video |
|---|---|
| Sharper than Lanczos at 1280x960? | **Yes**: hff 0.28 vs 0.02 (Steppe 0.19); MUSIQ 35.8 vs 32.7 |
| Faithful to the input? | Moderately: back-projection 45.2 dB vs 57.3 dB for Lanczos (Steppe 40.9, Wan VAE round trip 44.1) |
| Against ground truth (320x240 → 640x480)? | PSNR-Y 39.1 vs 44.3 dB, but **LPIPS 0.035 vs 0.038** and DISTS 0.050 vs 0.049 for Lanczos |
| Faces | Identity kept; grainy texture added |
| Temporal stability | Warp error 1.15 vs 0.70 for the input (Steppe 1.37); per-frame decoding, yet steadier than Steppe |
| Video latents | **Broken**: PSNR-Y 26.2 dB against ground truth, ΔE00 12.8, grid artefacts |
| Cost | 0.34 s / 1280x960 frame (encode + decode, 7 frames per batch); 8.7 GB VRAM |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,wan-vae-upscale2x,wan-vae-upscale2x-videolatents metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | **57.29** | **0.11** | **0.73** | 0.024 | 7.76 | 32.7 | **0.208** | 0.01 (CPU) |
| Wan VAE upscale2x (per frame) | 45.17 | 0.81 | 1.15 | 0.283 | **6.41** | **35.8** | 0.176 | 0.34 |
| Wan VAE upscale2x (video latents) | 29.20 | 9.33 | 8.31 | 0.936 | 13.12 | 27.7 | 0.180 | 0.23 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,wan-vae-upscale2x,wan-vae-upscale2x-videolatents metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | 0.0383 | **0.0486** | **0.44** | 0.71 | 40.6 |
| Wan VAE upscale2x (per frame) | 39.11 | 0.9744 | **0.0354** | 0.0500 | 1.25 | 1.25 | **46.1** |
| Wan VAE upscale2x (video latents) | 26.17 | 0.6655 | 0.2409 | 0.3750 | 12.79 | 8.40 | 38.9 |
| *Ground truth (original frames)* | – | – | – | – | – | 0.70 | – |
<!-- /table -->

Per frame of a video latent (closeup, 320x240 → 640x480, first 5 frames, float32): frame 0 39.2 dB, frames 1-4
27.4-28.7 dB with the red channel ~10 levels too dark. Decoding the same frames one by one as images: 39.4 dB.

Figures (frame 24): [faces, real video](results/figures/faces_sr2x_native.jpg) ·
[faces vs ground truth](results/figures/faces_sr2x_ref.jpg) · crops
[wide](results/figures/crops_sr2x_native_wide.jpg) · [spin](results/figures/crops_sr2x_native_spin.jpg) ·
[pan](results/figures/crops_sr2x_native_pan.jpg) · [closeup](results/figures/crops_sr2x_native_closeup.jpg) ·
[side-by-side video](results/figures/compare_sr2x_native.mp4)

![faces](results/figures/faces_sr2x_native.jpg)

## How it was run

```bash
cd models/wan-vae-upscale2x
uv sync
uv run python run.py              # sr2x_native + sr2x_ref, both modes, all clips (~3 min)
cd ../../bench
uv run python evaluate.py --groups wan-vae-upscale2x
uv run python figures.py --group wan-vae-upscale2x --default wan-vae-upscale2x
uv run python tables.py ../models/wan-vae-upscale2x/README.md
```
