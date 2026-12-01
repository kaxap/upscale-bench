# Report card: DOVE (Chen et al., NeurIPS 2025)

> "Efficient One-Step Diffusion Model for Real-World Video Super-Resolution": CogVideoX1.5-5B fine-tuned in two
> stages (first in latent space, then with pixel-space losses through the VAE) to restore a bilinearly upscaled video
> in a single transformer step. The upscaled video is encoded by the CogVideoX VAE, refined by one transformer
> evaluation at timestep 399 with the empty prompt, and decoded.

| | |
|---|---|
| model | [ZhengChen1999/DOVE](https://huggingface.co/ZhengChen1999/DOVE) @ `55ea86b` (transformer 5B + T5 text encoder, 41 GB) and the stock CogVideoX1.5-5B VAE ([zai-org/CogVideoX1.5-5B](https://huggingface.co/zai-org/CogVideoX1.5-5B) @ `fdc5267`, `vae/` only) · code Apache-2.0, built on CogVideoX (CogVideoX license) · [paper](https://arxiv.org/abs/2505.16239) |
| why the stock VAE | the Hub repo has no VAE folder. DOVE trains only the transformer, and its sibling SparkVSR (same training recipe) ships the stock CogVideoX1.5-5B VAE byte for byte (same sha256) |
| code | the authors' `process_video` from `inference_script.py` at commit `1a499a8`, downloaded at run time (its unused imports `decord` and `pyiqa` are stubbed); the empty-prompt T5 embedding is computed once exactly as the script does and cached |
| method | `dove`: bf16, upscale 2 (bilinear, then refinement; the authors run it at 4x, and at 1x on RealVSR and MVSR4x), sr_noise_step 399, seed 42 reset for every clip, VAE slicing and tiling (the authors' `--is_vae_st`); all 49 frames in one pass |
| fitting a 16 GB card | the VAE stays on the GPU and the 11 GB transformer is moved there only for its single forward pass. (diffusers' model CPU offload does not work with the authors' code: it sends the video to `pipe.vae.device`, which reports the CPU while the VAE is offloaded.) Peak 13.7 GB |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128, diffusers 0.35.2 |
| date | 2026-12-01 |

## Verdict

**Re-draws the dancers, and breaks on small inputs.** On the real video DOVE produces clean frames with a high MUSIQ
(48.5 vs 32.7 for Lanczos) and, for a diffusion model, little flicker (warp error 1.20; SeedVR2 1.70, InfVSR 2.13).
But the faces are new people: in `closeup` the soloist becomes a different woman with a wide, open-mouthed grin. It
does not agree with its input (back-projection 36.1 dB vs 57.3) and brightens the image (ΔE00 1.7). From the
320x240 input it fails outright: blocky, distorted faces with painted-on teeth, LPIPS 0.093 vs 0.038 for Lanczos. The
low-band swap (see the main README) pulls it back to the input's faces. Slow on this card: 4.0 s per 1280x960 frame,
much of it in the tiled CogVideoX VAE.

| question | answer on this video |
|---|---|
| Sharper / nicer than Lanczos at 1280x960? | **Cleaner**: MUSIQ 48.5 vs 32.7, hff 0.17 vs 0.02 (NIQE 6.9 vs 7.8) |
| Faithful to the input? | **No**: back-projection 36.1 dB vs 57.3 dB, colour shift ΔE00 1.7 |
| Against ground truth (320x240 → 640x480)? | **Fails**: PSNR-Y 34.6 vs 44.3 dB, LPIPS 0.093 vs 0.038; distorted faces |
| Faces | Re-drawn into different people on the real video; distorted from 320x240 |
| Temporal stability | Warp error 1.20 vs 0.70 for the input (steadier than most diffusion models) |
| Cost | 4.0 s / 1280x960 frame, 13.7 GB VRAM peak; 0.80 s / 640x480 frame |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,dove metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | **57.29** | **0.11** | **0.73** | 0.024 | 7.76 | 32.7 | 0.208 | 0.01 (CPU) |
| DOVE | 36.10 | 1.74 | 1.20 | 0.172 | **6.94** | **48.4** | **0.255** | 4.00 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,dove metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0486** | **0.44** | 0.71 | 40.6 |
| DOVE | 34.63 | 0.9571 | 0.0927 | 0.0986 | 1.83 | 1.24 | **57.5** |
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
cd models/dove
uv sync
uv run python run.py              # sr2x_native + sr2x_ref, all clips (~20 min + 42 GB of downloads)
cd ../../bench
uv run python evaluate.py --groups dove
uv run python figures.py --group dove --default dove
uv run python tables.py ../models/dove/README.md
```
