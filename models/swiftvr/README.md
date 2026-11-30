# Report card: SwiftVR (2026)

> A streaming, one-step generative video restoration model built for real time: a Wan2.2-TI2V-5B DiT with
> mask-free shifted-window attention refines the latents of a light "restoration-aware autoencoder" (ReAE) that
> replaces the heavy Wan VAE, chunk by chunk and causally. The input is bilinearly resized to the output size first.
> Its authors report ~26 FPS at 1080p on an RTX 5090.

| | |
|---|---|
| model | [H-oliday/SwiftVR](https://huggingface.co/H-oliday/SwiftVR) @ `a0b0946` (19 GB, fp32) · weights under the SwiftVR Research License · [paper](https://arxiv.org/abs/2606.09516) |
| code | [H-oliday/SwiftVR](https://github.com/H-oliday/SwiftVR) @ `4fb8265` (Apache-2.0), cloned at run time; the runner drives its causal `pipe.stream()` session in the same chunks as its offline `restore_video` (first chunk clip_len + 4 frames, then clip_len). `decord` (video-file reading only, no Windows wheel) is stubbed |
| methods | `swiftvr`: bfloat16, clip_len 24, dit_overlap 0 (the `restore_video` defaults), PyTorch SDPA · `swiftvr-clip8`: the same with 8-frame streaming chunks, which fit 16 GB at 1280x960 (used for the cross-model comparison) |
| memory fix | `prepare_for_inference` fuses Q/K/V into new layers but keeps the originals on the GPU: 1.42B unused parameters (2.8 GB). The runner frees them; without that, even a 9-frame chunk at 1280x960 did not fit |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.10.0+cu128 |
| date | 2026-11-30 |

## Verdict

**Fast, but it mangles small faces.** At 640x480 SwiftVR is by far the fastest generative model in the bench: a
49-frame clip in 0.85 s, ~58 frames per second, close to its real-time claim. The no-reference metrics like its
output (MUSIQ 53.7 vs 32.7 for Lanczos), but the dancers' faces come out swirled, smeared or replaced. Its output
contradicts its input more than most (back-projection 34.8 dB vs 57.3) and flickers (warp error 1.89 vs 0.70).
Against ground truth it loses clearly (LPIPS 0.106 vs 0.038). At 1280x960 the default 24-frame chunks need
15.4 GB and spill into system memory on this 16 GB card (83-156 s per clip). 8-frame chunks fit (12.8 GB) and give
the same quality on every metric, at **0.10 s per 1280x960 frame**: the fastest generative model in the bench.

| question | answer on this video |
|---|---|
| Sharper / nicer than Lanczos at 1280x960? | Sharper (hff 0.27 vs 0.02), MUSIQ 53.7 vs 32.7, NIQE 6.1 vs 7.8 |
| Faithful to the input? | **No**: back-projection 34.8 dB vs 57.3 dB, colour shift ΔE00 2.0 |
| Against ground truth (320x240 → 640x480)? | **Loses clearly**: PSNR-Y 32.2 vs 44.3 dB, LPIPS 0.106 vs 0.038 |
| Faces | Distorted: swirled (`wide`), smeared (`pan`), a different face (`closeup`) |
| Temporal stability | Warp error 1.89 vs 0.70 for the input |
| Cost | 1280x960: 0.10 s / frame with 8-frame chunks (12.8 GB VRAM); clip_len 24 spills (2.4 s / frame, not representative). 640x480: 0.02 s / frame |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,swiftvr,swiftvr-clip8 metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | **57.29** | **0.11** | **0.73** | 0.024 | 7.76 | 32.7 | 0.208 | 0.01 (CPU) |
| SwiftVR | 34.82 | 1.99 | 1.89 | 0.266 | 6.09 | 53.7 | 0.305 | 2.38 |
| SwiftVR (8-frame chunks) | 34.64 | 2.01 | 1.95 | 0.268 | **6.05** | **54.4** | **0.306** | 0.10 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,swiftvr,swiftvr-clip8 metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0486** | **0.44** | 0.71 | 40.6 |
| SwiftVR | 32.19 | 0.9302 | 0.1063 | 0.1153 | 2.31 | 2.38 | 60.9 |
| SwiftVR (8-frame chunks) | 32.05 | 0.9286 | 0.1038 | 0.1141 | 2.33 | 2.43 | **61.5** |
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
cd models/swiftvr
uv sync
uv run python run.py                                          # sr2x_native + sr2x_ref, clip_len 24 (19 GB download)
uv run python run.py --clip-len 8                             # the 16 GB-friendly variant
cd ../../bench
uv run python evaluate.py --groups swiftvr
uv run python figures.py --group swiftvr --default swiftvr-clip8
uv run python tables.py ../models/swiftvr/README.md
```
