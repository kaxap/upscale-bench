# Report card: STAR (Xie et al., ICCV 2025)

> "Spatial-Temporal Augmentation with Text-to-Video Models for Real-World Video Super-Resolution", the I2VGen-XL-based
> version: a video diffusion UNet with a ControlNet on the upscaled input, trained for real-world video
> super-resolution with a local information enhancement module and a dynamic frequency loss. The input is bilinearly
> upscaled, encoded by the Stable Video Diffusion temporal VAE, noised to t = 899 of 1000 and denoised in 15 DPM++ 2M
> SDE steps with classifier-free guidance 7.5, then colour-matched to the input (AdaIN).

| | |
|---|---|
| model | [SherryX/STAR](https://huggingface.co/SherryX/STAR) @ `fa65054`, `I2VGen-XL-based/light_deg.pt` (the light-degradation model, 2.0B parameters, 8 GB) · MIT (I2VGen-XL-based models) · [paper](https://arxiv.org/abs/2501.02976). Pinned companions: the SVD temporal VAE ([stabilityai/stable-video-diffusion-img2vid](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid) @ `9cf024d`) and the OpenCLIP ViT-H-14 text encoder ([laion/CLIP-ViT-H-14-laion2B-s32B-b79K](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K) @ `1c2b849`, safetensors) |
| code | the authors' repository at commit `69b8bc5` (downloaded at run time), called as `inference_sr.py` does; the checkpoint loads with `weights_only=True` and no missing or unexpected keys. Replaced imports: xformers' attention by PyTorch's SDPA (no xformers wheel for this torch on Windows; a heads dimension is added so SDPA uses its memory-efficient kernel), fairscale's checkpoint wrapper (training only); the text encoder drops two layout permutes that current open_clip no longer needs |
| method | `star-light`: upscale 2 (the script's target is factor x input; the authors run 4x), prompt "a good video" (the script's default) + the model's positive prompt, 15 steps (`fast`), guidance 7.5, seed 666, AdaIN colour fix |
| fitting a 16 GB card | three changes: the frames are denoised in chunks of 8 (`max_chunk_len`, 50% overlap as upstream) instead of 32; the float16 generator is repacked through the CPU (upstream halves it on the GPU, leaving 8 GB of fragmented float32 blocks); and the generator and text encoder wait on the CPU during the VAE decode. Without them 10 GB spilled into system memory and one denoising step took more than 9 minutes. Only the chunking changes the output |
| **sr2x_ref only** | even so, one 49-frame 640x480 clip takes ~17 minutes; the 1280x960 output of `sr2x_native` (4x the pixels) would take hours |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128, diffusers 0.35.2 |
| date | 2026-12-01 |

## Verdict

**The most generative model in the bench, and not usable on this footage.** With the input latent noised to t = 899 of
1000 and text guidance at 7.5, STAR draws a new scene: in `closeup` (frame 24 of the clip) the tutu becomes pleated,
the tights get a lace pattern, floor and backdrop gain ornaments, and the faces turn into painted, mask-like
caricatures. It has the highest MUSIQ on the 320x240 test (67.6 vs 40.6 for Lanczos) and the worst everything else:
LPIPS 0.36 against ground truth (Lanczos 0.038; FlashVSR+ Base, the next worst, 0.21), PSNR-Y 25.6 dB, a colour shift
of ΔE00 4.2, and a warp error of 4.3 against 0.70 for the original frames: the invented texture boils from frame to
frame. The low-band swap cannot rescue it (LPIPS 0.22). It is also by far the slowest model in the bench: 21 s per
640x480 output frame.

| question | answer on this video |
|---|---|
| Sharper / nicer than Lanczos at 1280x960? | not run (hours per clip on this card) |
| Faithful to the input? | not run on the real video |
| Against ground truth (320x240 → 640x480)? | **Fails**: PSNR-Y 25.6 vs 44.3 dB, LPIPS 0.36 vs 0.038 (the worst in the bench) |
| Faces | Painted, mask-like caricatures |
| Temporal stability | Warp error 4.3 vs 0.70 for the original frames (the worst in the bench) |
| Cost | 21 s / 640x480 frame (8-frame chunks, 15 steps x 2 for guidance), 11.6 GB VRAM |

## Results

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,star-light metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0486** | **0.44** | 0.71 | 40.6 |
| STAR (light degradation) | 25.56 | 0.7385 | 0.3627 | 0.2332 | 4.20 | 4.32 | **67.6** |
| *Ground truth (original frames)* | – | – | – | – | – | 0.70 | – |
<!-- /table -->

Figures (frame 24): [faces vs ground truth](results/figures/faces_sr2x_ref.jpg) · crops
[wide](results/figures/crops_sr2x_ref_wide.jpg) · [spin](results/figures/crops_sr2x_ref_spin.jpg) ·
[pan](results/figures/crops_sr2x_ref_pan.jpg) · [closeup](results/figures/crops_sr2x_ref_closeup.jpg)

![faces vs ground truth](results/figures/faces_sr2x_ref.jpg)

## How it was run

```bash
cd models/star
uv sync
uv run python run.py              # sr2x_ref, all clips (~70 min + 12 GB of downloads)
cd ../../bench
uv run python evaluate.py --groups star
uv run python figures.py --group star --default star-light
uv run python tables.py ../models/star/README.md
```
