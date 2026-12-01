# Report card: Stream-DiffVSR (Shiu et al., 2025)

> "Low-Latency Streamable Video Super-Resolution via Auto-Regressive Diffusion": a 4-step distilled Stable Diffusion
> x4-upscaler UNet with a ControlNet that is fed the previous output frame, warped to the current one by RAFT optical
> flow (auto-regressive temporal guidance: past frames only, so it can stream), and a tiny VAE decoder with a temporal
> module. Built for low latency (the authors report 0.33 s per 720p frame on an RTX 4090 with TensorRT).

| | |
|---|---|
| model | [Jamichsu/Stream-DiffVSR](https://huggingface.co/Jamichsu/Stream-DiffVSR) @ `1a13be9` (UNet, ControlNet, temporal tiny VAE, CLIP text encoder; 4 GB) · Apache-2.0 · [paper](https://arxiv.org/abs/2512.23709) |
| caveat from the model card | "a toy / proof-of-concept model trained on a limited amount of data ... artifacts and inconsistent visual quality are therefore expected" |
| code | the authors' repository at commit `1910625` (downloaded at run time), run as their `inference.py` does: float32, 4 steps, guidance 0, empty prompt, seed 42, RAFT-large (torchvision DEFAULT weights) for the flow. One change: PyTorch's SDPA attention instead of xformers (no xformers wheel for this torch on Windows) |
| method | `stream-diffvsr`: 4x, then Lanczos down to the 2x target |
| **sr2x_ref only** | the 640x480 → 1280x960 test does not fit 16 GB: the pipeline works at 4x (2560x1920), where RAFT's correlation volume alone asks for 22 GB. With the flow computed at the input resolution and the pipeline in float16 it still spilled 2-3 GB into shared system memory, at more than 20 minutes per clip |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128, diffusers 0.31.0 |
| date | 2026-12-01 |

## Verdict

**The most faithful diffusion model in the bench, on the one test it fits.** From the 320x240 input Stream-DiffVSR
stays close to the ground truth: PSNR-Y 43.9 dB (Lanczos 44.3) and an LPIPS of 0.027 that beats Lanczos's 0.038,
something no other diffusion model manages without the low-band swap. The faces stay the same people, a little sharper
than Lanczos. Its faults: it flickers (warp error 1.34 vs 0.70 for the original frames), shifts colour slightly
(ΔE00 1.1) and its DISTS is worse than Lanczos's (0.056 vs 0.049). It is far from its advertised speed here: 1.9 s
per 640x480 output frame in float32 PyTorch, and the real 640x480 video (2560x1920 inside the pipeline) does not fit a
16 GB card at all.

| question | answer on this video |
|---|---|
| Sharper / nicer than Lanczos at 1280x960? | not run (does not fit 16 GB) |
| Faithful to the input? | not run on the real video |
| Against ground truth (320x240 → 640x480)? | **Close to Lanczos, better on LPIPS**: PSNR-Y 43.9 vs 44.3 dB, LPIPS 0.027 vs 0.038, DISTS 0.056 vs 0.049 |
| Faces | The same faces as the ground truth, a little sharper than Lanczos |
| Temporal stability | Warp error 1.34 vs 0.70 for the original frames |
| Cost | 1.9 s / 640x480 frame (1280x960 computed), 9.7 GB VRAM |

## Results

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,stream-diffvsr metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | 0.0383 | **0.0486** | **0.44** | 0.71 | 40.6 |
| Stream-DiffVSR (4x→Lanczos) | 43.87 | 0.9884 | **0.0271** | 0.0560 | 1.13 | 1.34 | **47.4** |
| *Ground truth (original frames)* | – | – | – | – | – | 0.70 | – |
<!-- /table -->

Figures (frame 24): [faces vs ground truth](results/figures/faces_sr2x_ref.jpg) · crops
[wide](results/figures/crops_sr2x_ref_wide.jpg) · [spin](results/figures/crops_sr2x_ref_spin.jpg) ·
[pan](results/figures/crops_sr2x_ref_pan.jpg) · [closeup](results/figures/crops_sr2x_ref_closeup.jpg)

![faces vs ground truth](results/figures/faces_sr2x_ref.jpg)

## How it was run

```bash
cd models/stream-diffvsr
uv sync
uv run python run.py              # sr2x_ref, all clips (~6 min + 4 GB of downloads)
cd ../../bench
uv run python evaluate.py --groups stream-diffvsr
uv run python figures.py --group stream-diffvsr --default stream-diffvsr
uv run python tables.py ../models/stream-diffvsr/README.md
```
