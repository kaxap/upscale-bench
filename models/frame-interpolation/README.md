# Report card: learned frame interpolation (RIFE 4.26, FILM)

> Two dedicated frame-interpolation networks, tested on the bench's 2x temporal experiment (12.5 → 25 fps, scored
> against the dropped frames). They are the learned baselines for the temporal half of generative "space + time"
> upscalers such as Steppe.

| | |
|---|---|
| models | RIFE v4.26 (Huang et al., [Practical-RIFE](https://github.com/hzwer/Practical-RIFE), MIT): IFNet, 5-level coarse-to-fine flow + fusion mask, 5M parameters · FILM (Reda et al. 2022, [google-research/frame-interpolation](https://github.com/google-research/frame-interpolation), Apache-2.0): shared feature pyramid, bidirectional flow, fusion |
| weights | [Comfy-Org/Frame-Interpolation](https://huggingface.co/Comfy-Org/Frame-Interpolation) @ `aa7009b`: `rife_v4.26.safetensors`, `film_net_fp16.safetensors` |
| code | ComfyUI's implementation (`comfy_extras/frame_interpolation_models/{ifnet,film_net}.py` @ `77a66bf`, GPL-3.0), fetched at run time into `.cache/src`, not vendored; `comfy.ops` replaced by a two-line shim |
| methods | `rife-4.26`, `film`: every input frame kept, one frame synthesized at t = 0.5 between each pair, float32 |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128 |
| date | 2026-11-30 |

## Verdict

**Use these for frame interpolation.** Both beat ffmpeg's `minterpolate` and Steppe on every metric of the
interpolated frames: PSNR-Y 38.7 dB vs 37.1 (minterpolate) and 37.0 (Steppe), LPIPS 0.014 vs 0.027 and 0.026.
They are also much steadier (warp error 0.78 vs 1.01 and 1.20; ground truth 0.60). Where blending and `minterpolate`
ghost the fast-moving arm and tambourine of the `spin` clip, both draw one coherent arm. RIFE needs 0.4 s and
0.2 GB of VRAM for a whole 97-frame clip, about 100x faster than FILM and ~45x faster than Steppe's temporal mode.
FILM is marginally better on LPIPS, RIFE on PSNR; on this video they are a tie.

| question | answer on this video |
|---|---|
| Better than ffmpeg `minterpolate` on the new frames? | **Yes**: 38.7 vs 37.1 dB, LPIPS 0.014 vs 0.027 |
| Better than Steppe's 2x temporal mode? | **Yes**: 38.7 vs 37.0 dB, LPIPS 0.014 vs 0.026, warp error 0.78 vs 1.20 |
| Fast motion (`spin`, `pan`) | One coherent arm and tambourine, slight blur; no ghosting |
| Cost | RIFE 0.004 s, FILM 0.04 s per output frame (640x480) |

## Results

12.5 → 25 fps against the dropped frames (metrics on the 48 new frames per clip; warp error on all 97):

<!-- table experiment=vfi2x_ref methods=repeat,blend,minterpolate,rife-4.26,film metrics=psnr_y_interp,ssim_y_interp,lpips_interp,warp_error,seconds_per_output_frame rows=+reference -->
| method | PSNR-Y dB ↑ (new frames) | SSIM-Y ↑ (new frames) | LPIPS ↓ (new frames) | warp error ↓ | GPU s / frame |
|---|---:|---:|---:|---:|---:|
| Frame repeat | 29.75 | 0.9274 | 0.0466 | 3.19 | 0.00 (CPU) |
| Linear blend | 32.57 | 0.9417 | 0.0560 | 2.37 | 0.00 (CPU) |
| ffmpeg minterpolate (MCI) | 37.14 | 0.9817 | 0.0265 | 1.01 | 0.05 (CPU) |
| RIFE 4.26 | **38.70** | 0.9866 | 0.0140 | **0.78** | 0.00 |
| FILM | 38.64 | **0.9868** | **0.0135** | 0.78 | 0.04 |
| *Ground truth (original frames)* | – | – | – | 0.60 | – |
<!-- /table -->

Per-clip PSNR-Y of the new frames:

<!-- table experiment=vfi2x_ref methods=minterpolate,rife-4.26,film per_clip=psnr_y_interp -->
| method | wide | spin | pan | closeup | mean |
|---|---:|---:|---:|---:|---:|
| ffmpeg minterpolate (MCI) | 37.76 | 35.52 | 34.98 | 40.28 | 37.14 |
| RIFE 4.26 | **39.42** | **36.48** | **37.31** | 41.60 | **38.70** |
| FILM | 39.29 | 36.48 | 37.14 | **41.65** | 38.64 |
<!-- /table -->

Figures (frame 49, an interpolated frame): crops [wide](results/figures/crops_vfi2x_ref_wide.jpg) ·
[spin](results/figures/crops_vfi2x_ref_spin.jpg) · [pan](results/figures/crops_vfi2x_ref_pan.jpg) ·
[closeup](results/figures/crops_vfi2x_ref_closeup.jpg). Steppe's own numbers are in
[its report card](../steppe-wan2.1/README.md).

![spin](results/figures/crops_vfi2x_ref_spin.jpg)

## How it was run

```bash
cd models/frame-interpolation
uv sync
uv run python run.py              # vfi2x_ref, both models, all clips (~30 s)
cd ../../bench
uv run python evaluate.py --groups frame-interpolation
uv run python figures.py --group frame-interpolation --default rife-4.26
uv run python tables.py ../models/frame-interpolation/README.md
```

Frames are reflect-padded to multiples of 64 (both networks build 64x pyramids) and cropped back; RIFE runs its
default 5-scale schedule (16, 8, 4, 2, 1), FILM 7 pyramid levels.
