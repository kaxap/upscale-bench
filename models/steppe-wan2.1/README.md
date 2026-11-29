# Report card: Steppe-Wan2.1 (TensorForger)

> Generative 2x latent upscaler for Wan 2.1 VAE latents: 2x resolution and/or 2x frame rate in one network pass,
> decoded straight by the Wan VAE. Tested here on the benchmark video, a soft, low-bitrate 640x480 ballet recording.

| | |
|---|---|
| model | [TensorForger/Steppe-Wan2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1) @ `8dab912` · code [ComfyUI-Steppe](https://github.com/TensorForger/ComfyUI-Steppe) `steppe` 1.1.0 @ `df0ab4b` · MIT |
| VAE (required, not in the repo) | Wan 2.1 VAE from [`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) @ `0fad780` (Apache-2.0), diffusers `AutoencoderKLWan` |
| video | [`video/yuka-fukuda-esmeralda-variation_480p.mp4`](../../video/README.md): 640x480, 25 fps, 115 s, 170 kb/s H.264 |
| hardware | **CPU only**: 4 vCPU Intel Xeon @ 2.1 GHz (Sapphire Rapids or newer: AVX-512, AMX-BF16), 15 GB RAM, no GPU |
| date | 2026-11-29 |

<!-- verdict -->

---

## 1. What the model is

Steppe is not a pixel upscaler. It is a small window-transformer (shifted 8x8 window attention + causal temporal
convolution, adaLN-zero) that works on the **latent grid of the Wan 2.1 VAE** (16 channels, 8x spatial and 4x
temporal compression). It predicts the residual between a bilinearly upsampled low-resolution latent and the
high-resolution latent with rectified flow, conditioned on a target sharpness value, **hff** (0–1, "high-frequency
feature": an absolute Immerkaer noise estimate calibrated on ReLAION photos). Its intended home is inside a Wan /
Qwen-Image / Krea generation graph, where the latent already exists and the VAE decode has to happen anyway:
`KSampler → Steppe Upscale Latent → VAE Decode`.

To apply it to an existing video, the frames first have to be **encoded** by the Wan VAE, and every result passes
through the Wan **decoder**. Both steps cost time and fidelity, and both are part of what is measured here.

| file | kind | parameters | network (width × depth) | recommended settings |
|---|---|---|---|---|
| `steppe_wan_2_1_200M_1step` | distilled single step (**default**) | 222.4 M | 768 × 16 | hff 0.9, guidance 1 |
| `steppe_wan_2_1_200M_base` | rectified flow, multi step | 222.0 M | 768 × 16 | hff 0.9, guidance 1, 20 Euler steps, shift 4 |
| `steppe_wan_2_1_20M_1step` | lite single step | 19.5 M | 256 × 10 | hff 0.9, guidance 1 |

All three take 2x space, 2x time or both. For time, T latent frames become 1 + 2(T − 1): 49 pixel frames → 97.

## 2. Test setup

* **Pipeline** ([`run.py`](run.py)): RGB frames (BT.709 limited → full range) → Wan 2.1 VAE encode (posterior mode)
  → Steppe → Wan 2.1 VAE decode → uint8 RGB. Steppe runs in bfloat16 (its loader's default); seed 0.
* **Precision / CPU tuning:** the VAE runs in **bfloat16 with channels-last weights** so oneDNN uses AMX (a Conv3d micro-benchmark:
  3.6 TFLOPS vs 0.5 TFLOPS in fp32 on this CPU); VAE encode and decode got 3.5–4x faster. The bf16-vs-fp32 effect on
  quality is measured in §8.
* **Decode tiling:** 1280x960 decodes use 2x2 spatial tiles with a 64 px blended overlap (diffusers tiling) to stay
  inside 15 GB of RAM; 640x480 decodes are untiled.
* **Clips:** four 49-frame clips (1.96 s) chosen for different content. See [`video/README.md`](../../video/README.md).
  The full 2875-frame video would take ~11 h per configuration on this CPU at 1280x960, so it was not processed in full.
* **Environment:** [`pyproject.toml`](pyproject.toml) + [`uv.lock`](uv.lock): Python 3.13, torch 2.9.1+cpu,
  diffusers 0.35.2, steppe 1.1.0, huggingface-hub, safetensors. Harness environment: [`bench/`](../../bench/).

### Experiments

| id | input → output | scored against | methods |
|---|---|---|---|
| `sr2x_native` | 640x480 → **1280x960** (the real use case) | nothing (no-reference) | Steppe 200M 1-step, Steppe 20M 1-step, Wan VAE round-trip + Lanczos, bicubic, Lanczos |
| `sr2x_ref` | 320x240 → 640x480 (input = original, bicubic-downscaled) | the original 480p frames | all of the above + Steppe 200M base (20 steps), Wan VAE floor, hff / guidance / seed / window ablations |
| `vfi2x_ref` | 12.5 fps → 25 fps at 640x480 (input = every 2nd frame) | the dropped frames | Steppe 200M 1-step, 20M 1-step, Wan VAE floor, frame repeat, linear blend, ffmpeg `minterpolate` (MCI) |
| `st2x_native` | 640x480 @ 25 fps → 1280x960 @ 50 fps, one clip | nothing (demo) | Steppe 200M 1-step vs Lanczos + `minterpolate` |

* **Wan VAE round-trip + Lanczos** = encode → decode at the input size → Lanczos 2x. It shows what the VAE alone
  does, so the difference to Steppe is the upscaler's own contribution.
* **Wan VAE floor** = the *ground truth* encoded and decoded. No method that goes through the Wan decoder can score
  better than this, so it is shown as an upper bound and not ranked.

### Metrics ([`bench/evaluate.py`](../../bench/evaluate.py))

| metric | meaning |
|---|---|
| PSNR-Y, SSIM-Y | pixel / structural fidelity on BT.601 luma, every frame |
| LPIPS (AlexNet), DISTS | perceptual distance to the reference (lower is better) |
| ΔE00 | mean CIEDE2000 colour error (lower is better; < 1 is invisible, > 2 is noticeable side by side) |
| back-projection PSNR-Y / SSIM-Y / ΔE00 | no-reference consistency: the 1280x960 output scaled back down to 640x480 vs the input. A faithful upscaler reproduces its input; low values mean it changed content, colour or position |
| hff | Steppe's own absolute sharpness scale, measured on the output (0 = blurry, 0.9 = the default target) |
| warp error | temporal stability: mean \|out[t+1] − warp(out[t])\| (0–255) on non-occluded pixels, using the same optical flow (DIS, computed on the input / ground truth) for every method. The reference frames' own value is the natural level; higher = flicker or crawling detail |
| NIQE ↓, MUSIQ ↑, CLIP-IQA ↑ | no-reference image-quality models (pyiqa 0.1.17), every 8th frame |

---

## 3. Native 2x: 640x480 → 1280x960

<!-- table experiment=sr2x_native methods=bicubic,lanczos,wanvae-roundtrip,steppe-20M-1step,steppe-200M-1step metrics=bp_psnr_y,bp_ssim_y,bp_delta_e00,hff,warp_error,niqe,musiq,clipiqa rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. SSIM-Y ↑ | back-proj. ΔE00 ↓ | hff | warp error ↓ | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 55.49 | 0.9993 | 0.12 | 0.022 | **0.71** | 7.77 | 31.7 | 0.207 |
| Lanczos | **57.29** | **0.9994** | **0.11** | 0.024 | 0.73 | 7.76 | 32.7 | **0.208** |
| Wan VAE round-trip + Lanczos | 44.14 | 0.9906 | 0.78 | 0.034 | 1.04 | 7.81 | 32.6 | 0.195 |
| Steppe 20M 1-step (lite) | 40.06 | 0.9816 | 1.05 | 0.190 | 1.53 | 7.19 | 35.0 | 0.195 |
| Steppe 200M 1-step (default) | 40.88 | 0.9851 | 0.94 | 0.186 | 1.38 | **7.18** | **37.9** | 0.191 |
| *Input frames (640x480)* | – | – | – | 0.165 | 0.70 | – | – | – |
<!-- /table -->

<!-- native-notes -->

## 4. Fidelity: 320x240 → 640x480 against the original frames

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,wanvae-roundtrip,steppe-20M-1step,steppe-200M-1step,steppe-200M-base,wanvae-floor metrics=psnr_y,ssim_y,lpips,dists,delta_e00,hff,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | hff | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0543 | 0.44 | 0.032 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0488** | **0.44** | 0.035 | 0.71 | **40.6** |
| Wan VAE round-trip + Lanczos | – | – | – | – | – | – | – | – |
| Steppe 20M 1-step (lite) | – | – | – | – | – | – | – | – |
| Steppe 200M 1-step (default) | – | – | – | – | – | – | – | – |
| Steppe 200M base, 20 steps | – | – | – | – | – | – | – | – |
| Wan VAE floor (GT enc→dec) | – | – | – | – | – | – | – | – |
| *Ground truth (original frames)* | – | – | – | – | – | – | 0.70 | – |
<!-- /table -->

<!-- ref-notes -->

## 5. Sharpness control: hff, guidance, seed

<!-- table experiment=sr2x_ref methods=steppe-200M-1step_hff-off,steppe-200M-1step_hff0.3,steppe-200M-1step_hff0.6,steppe-200M-1step,steppe-200M-1step_hff1.0,steppe-200M-1step_g2 metrics=psnr_y,lpips,dists,delta_e00,hff,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | hff | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 200M 1-step, hff off | – | – | – | – | – | – | – |
| 200M 1-step, hff 0.3 | – | – | – | – | – | – | – |
| 200M 1-step, hff 0.6 | – | – | – | – | – | – | – |
| Steppe 200M 1-step (default) | – | – | – | – | – | – | – |
| 200M 1-step, hff 1.0 | – | – | – | – | – | – | – |
| 200M 1-step, guidance 2 | – | – | – | – | – | – | – |
| *Ground truth (original frames)* | – | – | – | – | – | 0.70 | – |
<!-- /table -->

<!-- sweep-notes -->

## 6. Frame interpolation: 12.5 fps → 25 fps

<!-- table experiment=vfi2x_ref methods=repeat,blend,minterpolate,steppe-20M-1step,steppe-200M-1step,wanvae-floor metrics=psnr_y_interp,ssim_y_interp,lpips_interp,dists,psnr_y,warp_error rows=+reference -->
| method | PSNR-Y dB ↑ (new frames) | SSIM-Y ↑ (new frames) | LPIPS ↓ (new frames) | DISTS ↓ | PSNR-Y dB ↑ | warp error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Frame repeat | – | – | – | – | – | – |
| Linear blend | – | – | – | – | – | – |
| ffmpeg minterpolate (MCI) | – | – | – | – | – | – |
| Steppe 20M 1-step (lite) | – | – | – | – | – | – |
| Steppe 200M 1-step (default) | – | – | – | – | – | – |
| Wan VAE floor (GT enc→dec) | – | – | – | – | – | – |
| *Ground truth (original frames)* | – | – | – | – | – | – |
<!-- /table -->

<!-- vfi-notes -->

## 7. 2x space + 2x time in one pass (demo)

<!-- demo-notes -->

## 8. Speed, memory, reproducibility

<!-- speed-notes -->

---

## Reproduce

```bash
# from the repository root
cd bench && uv sync && uv run python prepare.py && uv run python baselines.py
cd ../models/steppe-wan2.1 && uv sync && ./run_all.sh        # downloads ~1.4 GB of weights on first use; ~5 h on 4 CPU cores
cd ../../bench && uv run python evaluate.py && uv run python figures.py --group steppe-wan2.1 --default steppe-200M-1step
uv run python tables.py ../models/steppe-wan2.1/README.md      # refreshes the tables in this file
```

Results are in [`results/`](results/) (`<experiment>.csv` / `.json`: mean over clips plus per-clip values; every
output's settings, timings and peak RAM are in the JSON). Lossless output frames are written to `work/` (git-ignored).
