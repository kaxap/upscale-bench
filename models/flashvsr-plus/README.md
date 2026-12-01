# Report card: FlashVSR+ (OpenImagingLab)

> One-step, streaming diffusion video super-resolution on a Wan2.1-1.3B DiT with hybrid (local + sparse global)
> causal attention, a tiny conditional decoder in place of the Wan VAE decoder, and preference-aligned distillation
> (RY-DMD). The October 2026 successor of FlashVSR. Built and recommended for 4x; the input is bicubic-resized to the
> output size and then restored there.

| | |
|---|---|
| model | [ruchangyao/FlashVSR_plus](https://huggingface.co/ruchangyao/FlashVSR_plus) @ `46b7952` (`turbo/`, `base/`, `TCDecoder.ckpt`) · Apache-2.0 · [paper](https://arxiv.org/abs/2610.17552) |
| code | [OpenImagingLab/FlashVSR_Plus](https://github.com/OpenImagingLab/FlashVSR_Plus) @ `b515ffc`, cloned at run time; the runner uses its Python API (`build_inference_pipeline`, `InferenceRequest(lq_video=...)`) |
| methods | `flashvsr-plus-turbo` (faster preset) · `flashvsr-plus-base` (quality preset) |
| settings | the CLI defaults: seed 1, temporal compression 4, no colour correction, tiny decoder |
| attention | PyTorch SDPA (`hardware_profile="generic"`). The Block-Sparse-Attention and Triton operators need a CUDA toolkit or a flash-attn build, unavailable on this Windows machine. The SDPA path expands the sparse block mask into a dense one and refuses above 2e9 entries (1280x1024 is above), so the runner computes it in chunks of query rows. That is the same arithmetic: outputs are bit-identical to the unchunked path, checked at 640x480 with tiny chunks |
| padding | output sides must be multiples of 128: the bicubic-upscaled input is reflect-padded (960 → 1024, 480 → 512 rows) and the output cropped back |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128 |
| date | 2026-11-30 |

## Verdict

**A no-reference-metrics favourite, and one of the two least faithful models in the bench (with InfVSR).** On the real 640x480 video,
FlashVSR+ rebuilds the dancers' faces into natural, detailed, believable faces, less "made-up" than SeedVR2's.
It scores near the top of every no-reference metric (MUSIQ 58.1 vs 32.7 for Lanczos, CLIP-IQA 0.40; only
RealBasicVSR and InfVSR score higher on NIQE and MUSIQ). The price:
- the output agrees with its own input less than any model but InfVSR (back-projection 32.6 dB vs 57.3);
- the colour drifts visibly (ΔE00 3.3, no colour correction by default);
- generated texture crawls (warp error 2.06 vs 0.70 for the input; only InfVSR is higher).

Given the 320x240 version, where faces are 5-10 px, it breaks down: distorted faces, a broken mouth in `closeup`,
and the second-worst LPIPS against ground truth in the bench (0.21; only STAR is worse). Turbo is a little more faithful and steadier than Base
at 0.75 s per 1280x960 frame (Base 0.97 s), even without the fast attention kernels.

| question | answer on this video |
|---|---|
| Sharper / nicer than Lanczos at 1280x960? | **Much**: hff 0.32 vs 0.02; NIQE 4.9, MUSIQ 58.1, CLIP-IQA 0.40 (among the highest in the bench) |
| Faithful to the input? | **No**: back-projection 32.6 dB (Base), 34.8 dB (Turbo) vs 57.3; colour shift ΔE00 3.0-3.3 |
| Against ground truth (320x240 → 640x480)? | **Second-worst LPIPS in the bench** (after STAR): 0.21 (Base) / 0.18 (Turbo) vs 0.038 |
| Faces | 640x480 input: natural, convincing, re-drawn. 320x240 input: distorted |
| Temporal stability | Warp error 2.06 (Base), 1.89 (Turbo) vs 0.70 for the input |
| Cost | 0.97 s (Base) / 0.75 s (Turbo) per 1280x960 frame with SDPA; 7.7-9.0 GB VRAM; ~22 GB CPU RAM |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,flashvsr-plus-base,flashvsr-plus-turbo metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | **57.29** | **0.11** | **0.73** | 0.024 | 7.76 | 32.7 | 0.208 | 0.01 (CPU) |
| FlashVSR+ Base | 32.59 | 3.28 | 2.06 | 0.315 | 4.92 | **58.1** | **0.402** | 0.97 |
| FlashVSR+ Turbo | 34.77 | 2.97 | 1.89 | 0.293 | **4.89** | 57.5 | 0.377 | 0.75 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,flashvsr-plus-base,flashvsr-plus-turbo metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0486** | **0.44** | 0.71 | 40.6 |
| FlashVSR+ Base | 29.20 | 0.8582 | 0.2097 | 0.1757 | 4.02 | 2.57 | **65.0** |
| FlashVSR+ Turbo | 31.68 | 0.8802 | 0.1843 | 0.1657 | 3.28 | 2.31 | 63.6 |
| *Ground truth (original frames)* | – | – | – | – | – | 0.70 | – |
<!-- /table -->

Figures (frame 24): [faces, real video](results/figures/faces_sr2x_native.jpg) ·
[faces vs ground truth](results/figures/faces_sr2x_ref.jpg) · crops
[wide](results/figures/crops_sr2x_native_wide.jpg) · [spin](results/figures/crops_sr2x_native_spin.jpg) ·
[pan](results/figures/crops_sr2x_native_pan.jpg) · [closeup](results/figures/crops_sr2x_native_closeup.jpg) ·
[side-by-side video](results/figures/compare_sr2x_native.mp4)

![faces](results/figures/faces_sr2x_native.jpg)

What was **not** tested: 4x upscaling (the setting the authors recommend), the optional colour correction (`--cf`),
temporal compression 1 or 2 (recommended for large motion), and the fast attention kernels.

## How it was run

```bash
cd models/flashvsr-plus
uv sync
uv run python run.py              # sr2x_native + sr2x_ref, Turbo and Base, all clips (~10 min + 13 GB of downloads)
cd ../../bench
uv run python evaluate.py --groups flashvsr-plus
uv run python figures.py --group flashvsr-plus --default flashvsr-plus-base
uv run python tables.py ../models/flashvsr-plus/README.md
```
