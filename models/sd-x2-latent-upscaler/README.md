# Report card: Stable Diffusion x2 latent upscaler (Stability AI)

> A text-conditioned diffusion model (by Katherine Crowson) that doubles the resolution of Stable Diffusion VAE
> latents, sampled with k-diffusion's Euler sampler. Made for SD image generations; run here on real video frame by
> frame: SD VAE encode → 20 Euler steps at 2x → SD VAE decode.

| | |
|---|---|
| model | [stabilityai/sd-x2-latent-upscaler](https://huggingface.co/stabilityai/sd-x2-latent-upscaler) @ `416b1f2` · CreativeML Open RAIL++-M |
| code | 🧨 diffusers 0.35.2 `StableDiffusionLatentUpscalePipeline` |
| method | `sd-x2-latent`: empty prompt, guidance 0, 20 steps (the model card's settings, without its descriptive prompt), seed 0 for every frame, fp16. Frames are reflect-padded to multiples of 64 px (the UNet's downsampling) and cropped back |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128 |
| date | 2026-11-30 |

## Verdict

**Not recommended for video.** It invents the most texture of any generative model in the bench (hff 0.37 vs 0.02
for Lanczos), but it does so independently in every frame. The result flickers more than any other frame-wise model (warp
error 1.77 vs 0.70 for the input) and drifts in colour (ΔE00 1.45). The 10-20 px faces are destroyed: blocky,
glitched patches replace eyes and mouths. Even the same noise seed on every frame cannot hold the hallucinated
detail still. At 1.6 s per 1280x960 frame it is also one of the slower options.

| question | answer on this video |
|---|---|
| Sharper than Lanczos at 1280x960? | **Yes, too much**: hff 0.37 vs 0.02 |
| Faithful to the input? | **No**: back-projection 38.9 dB vs 57.3 dB, colour shift ΔE00 1.45 |
| Against ground truth (320x240 → 640x480)? | **Loses clearly**: PSNR-Y 33.7 vs 44.3 dB, LPIPS 0.088 vs 0.038 |
| Faces | Destroyed in every clip |
| Temporal stability | Worst of the frame-wise models: warp error 1.77 (input 0.70) |
| Cost | 1.64 s / 1280x960 frame; 4.1 GB VRAM |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,sd-x2-latent metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | **57.29** | **0.11** | **0.73** | 0.024 | 7.76 | 32.7 | 0.208 | 0.01 (CPU) |
| SD x2 latent upscaler | 38.93 | 1.45 | 1.77 | 0.371 | **7.02** | **34.1** | **0.209** | 1.64 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,sd-x2-latent metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0486** | **0.44** | 0.71 | 40.6 |
| SD x2 latent upscaler | 33.72 | 0.9338 | 0.0878 | 0.1046 | 1.98 | 2.06 | **44.7** |
| *Ground truth (original frames)* | – | – | – | – | – | 0.70 | – |
<!-- /table -->

Figures (frame 24): [faces, real video](results/figures/faces_sr2x_native.jpg) ·
[faces vs ground truth](results/figures/faces_sr2x_ref.jpg) · crops
[wide](results/figures/crops_sr2x_native_wide.jpg) · [spin](results/figures/crops_sr2x_native_spin.jpg) ·
[pan](results/figures/crops_sr2x_native_pan.jpg) · [closeup](results/figures/crops_sr2x_native_closeup.jpg) ·
[side-by-side video](results/figures/compare_sr2x_native.mp4)

![faces](results/figures/faces_sr2x_native.jpg)

## How it was run

```bash
cd models/sd-x2-latent-upscaler
uv sync
uv run python run.py              # sr2x_native + sr2x_ref, all clips (~10 min)
cd ../../bench
uv run python evaluate.py --groups sd-x2-latent-upscaler
uv run python figures.py --group sd-x2-latent-upscaler --default sd-x2-latent
uv run python tables.py ../models/sd-x2-latent-upscaler/README.md
```
