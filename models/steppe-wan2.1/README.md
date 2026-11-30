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

Temporal stability per clip (warp error; the input's own level is the last row):

<!-- table experiment=sr2x_native methods=lanczos,wanvae-roundtrip,steppe-20M-1step,steppe-200M-1step per_clip=warp_error rows=+input -->
| method | wide | spin | pan | closeup | mean |
|---|---:|---:|---:|---:|---:|
| Lanczos | **0.33** | **0.75** | **1.03** | **0.80** | **0.73** |
| Wan VAE round-trip + Lanczos | 0.70 | 1.05 | 1.38 | 1.03 | 1.04 |
| Steppe 20M 1-step (lite) | 0.81 | 1.58 | 2.26 | 1.48 | 1.53 |
| Steppe 200M 1-step (default) | 0.78 | 1.39 | 2.02 | 1.32 | 1.38 |
| *Input frames (640x480)* | 0.32 | 0.72 | 0.99 | 0.77 | 0.70 |
<!-- /table -->

![Faces of the soloist, frame 24 of each clip](results/figures/faces_sr2x_native.jpg)

![spin, frame 24](results/figures/crops_sr2x_native_spin.jpg)

More: [wide](results/figures/crops_sr2x_native_wide.jpg) ·
[pan](results/figures/crops_sr2x_native_pan.jpg) ·
[closeup](results/figures/crops_sr2x_native_closeup.jpg) · full frames
([wide](results/figures/frame_sr2x_native_wide.jpg), [spin](results/figures/frame_sr2x_native_spin.jpg),
[pan](results/figures/frame_sr2x_native_pan.jpg), [closeup](results/figures/frame_sr2x_native_closeup.jpg)) ·
side-by-side video, Lanczos | Steppe 200M: [`compare_sr2x_native.mp4`](results/figures/compare_sr2x_native.mp4).

What happens on the real video:

* **Steppe does add detail.** A plain 2x interpolation lowers the per-pixel sharpness (hff) from the input's 0.165
  to about 0.02. Steppe's 1280x960 frames are back at 0.19, so it invents new high-frequency texture at roughly the
  density the 640x480 input had. You can see it on the bodice sequins, the tambourine rim, the tutu edge and the
  hair ornament. Two of the three no-reference IQA models prefer it: MUSIQ 37.9 vs 32.7 for Lanczos (+16 %), NIQE
  7.18 vs 7.76. CLIP-IQA does not (0.191 vs 0.208).
* **It does not reach the sharpness it was asked for.** The default target is hff 0.9 and the output measures
  0.19 on Steppe's own scale (computed with the quantile table from its `hff.py`). On a source this soft the
  conditioning is far from met. §5 shows how the output responds to the setting.
* **The faces are ruined.** The soloist's face is only 15–20 px tall in the source. Both Steppe models turn it into
  a mask-like face in all four clips: dark empty eye sockets, a zigzag of "teeth", smeared features. The Wan VAE
  round-trip alone already flattens the closeup face, but the texture Steppe generates on top is what makes it
  grotesque. On this footage that settles the verdict on its own: viewers look at the dancer's face first.
* **It is a different picture, not the same picture made sharper.** Scaling the output back down to 640x480 gives
  40.9 dB against the input; Lanczos gives 57.3 dB. Most of that loss (down to 44.1 dB) is already the Wan VAE
  encode→decode; Steppe costs another ~3 dB. The colour shifts too: back-projection ΔE00 is 0.94, versus 0.78 for
  the VAE alone and 0.11 for Lanczos. That is below the "noticeable side by side" level on average but concentrated
  in the saturated reds.
* **The generated texture flickers.** Warp error is 1.38 for 200M and 1.53 for 20M, against 0.73 for Lanczos and 0.70
  in the input itself. That is about 2x the natural level in every clip: 2.4x on the static wide shot (0.78 vs 0.32)
  and 2.0x on the pan (2.02 vs 0.99). The sequin sparkle and the face texture crawl from frame to frame. The VAE
  round-trip alone is at 1.04.
* **Motion blur is left alone.** Blurred arms and tutus stay blurred, with no ringing or invented edges, and the
  dark background stays clean. Steppe only changes areas that already have texture.
* **200M vs 20M:** the 200M model is better on every metric (back-projection +0.8 dB, warp error 1.38 vs 1.53, MUSIQ
  37.9 vs 35.0). At normal viewing size the two look alike, and they fail on the faces the same way.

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

Seed and temporal window (run on `spin` and `closeup` only, so the default row here is the mean of those two clips):

<!-- table experiment=sr2x_ref methods=steppe-200M-1step,steppe-200M-1step_seed1,steppe-200M-1step_win4 metrics=psnr_y,lpips,dists,delta_e00,hff,warp_error clips=spin,closeup rows=+reference -->
| method | PSNR-Y dB ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | hff | warp error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Steppe 200M 1-step (default) | – | – | – | – | – | – |
| 200M 1-step, seed 1 | – | – | – | – | – | – |
| 200M 1-step, temporal window 4 | – | – | – | – | – | – |
| *Ground truth (original frames)* | – | – | – | – | – | 0.74 |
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

Native 2x (640x480 → 1280x960, 49 frames per clip, mean per clip):

<!-- table experiment=sr2x_native methods=lanczos,wanvae-roundtrip,steppe-20M-1step,steppe-200M-1step metrics=encode_seconds,upscale_seconds,decode_seconds,seconds_per_output_frame,decode_peak_rss_gb -->
| method | encode s | upscale s | decode s | CPU s / frame | decode peak RAM GB |
|---|---:|---:|---:|---:|---:|
| Lanczos | – | – | – | 0.02 | – |
| Wan VAE round-trip + Lanczos | 60 | – | 106 | 3.39 | 5.0 |
| Steppe 20M 1-step (lite) | 60 | 15 | 498 | 11.68 | 6.1 |
| Steppe 200M 1-step (default) | 60 | 122 | 502 | 13.97 | 6.3 |
<!-- /table -->

Reference experiments (outputs at 640x480):

<!-- table experiment=sr2x_ref methods=wanvae-roundtrip,steppe-20M-1step,steppe-200M-1step,steppe-200M-base metrics=encode_seconds,upscale_seconds,decode_seconds,seconds_per_output_frame,decode_peak_rss_gb -->
| method | encode s | upscale s | decode s | CPU s / frame | decode peak RAM GB |
|---|---:|---:|---:|---:|---:|
| Wan VAE round-trip + Lanczos | – | – | – | – | – |
| Steppe 20M 1-step (lite) | – | – | – | – | – |
| Steppe 200M 1-step (default) | – | – | – | – | – |
| Steppe 200M base, 20 steps | – | – | – | – | – |
<!-- /table -->

<!-- table experiment=vfi2x_ref methods=minterpolate,steppe-20M-1step,steppe-200M-1step metrics=encode_seconds,upscale_seconds,decode_seconds,seconds_per_output_frame,decode_peak_rss_gb -->
| method | encode s | upscale s | decode s | CPU s / frame | decode peak RAM GB |
|---|---:|---:|---:|---:|---:|
| ffmpeg minterpolate (MCI) | – | – | – | – | – |
| Steppe 20M 1-step (lite) | – | – | – | – | – |
| Steppe 200M 1-step (default) | – | – | – | – | – |
<!-- /table -->

VAE precision: bfloat16 (used everywhere) vs float32 Wan VAE, `sr2x_ref` / `closeup`, Steppe 200M 1-step:

<!-- table experiment=sr2x_ref methods=steppe-200M-1step,steppe-200M-1step@fp32vae metrics=psnr_y,ssim_y,lpips,dists,delta_e00,hff,warp_error clips=closeup -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | hff | warp error ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Steppe 200M 1-step (default) | – | – | – | – | – | – | – |
| 200M 1-step, fp32 VAE | – | – | – | – | – | – | – |
<!-- /table -->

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
