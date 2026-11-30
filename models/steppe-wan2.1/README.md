# Report card: Steppe-Wan2.1 (TensorForger)

> Generative 2x latent upscaler for Wan 2.1 VAE latents: 2x resolution and/or 2x frame rate in one network pass,
> decoded straight by the Wan VAE. Tested here on the benchmark video, a soft, low-bitrate 640x480 ballet recording.

| | |
|---|---|
| model | [TensorForger/Steppe-Wan2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1) @ `8dab912` · code [ComfyUI-Steppe](https://github.com/TensorForger/ComfyUI-Steppe) `steppe` 1.1.0 @ `df0ab4b` · MIT |
| VAE (required, not in the repo) | Wan 2.1 VAE from [`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) @ `0fad780` (Apache-2.0), diffusers `AutoencoderKLWan` |
| video | [`video/yuka-fukuda-esmeralda-variation_480p.mp4`](../../video/README.md): 640x480, 25 fps, 115 s, 170 kb/s H.264 |
| hardware | **CPU only**: 4 vCPU Intel Xeon @ 2.1 GHz (Sapphire Rapids or newer: AVX-512, AMX-BF16), 15 GB RAM, no GPU. Re-run on an NVIDIA RTX 4090 Laptop GPU in [§9](#9-on-an-nvidia-gpu) |
| date | 2026-11-29 – 2026-11-30 |

## Verdict

**Not recommended for upscaling this video, or existing low-resolution footage like it.** Steppe does add
texture, and the no-reference quality models like the result. But it does not stay faithful to the input, it
flickers at about twice the source's level, and **it turns the dancer's 10–20 px faces into masks** at every setting
tried. On a 4-core CPU it also costs about 14 s per 1280x960 frame, three quarters of which is the Wan VAE decode.
A laptop RTX 4090 brings that to 0.9 s per frame with the same output ([§9](#9-on-an-nvidia-gpu)): the GPU fixes
the cost, not the faces.

| question | answer on this video |
|---|---|
| Does 640x480 → 1280x960 look sharper? | **Yes.** About 8x the fine-detail energy of Lanczos (hff 0.19 vs 0.02), MUSIQ 37.9 vs 32.7, crisper sequins and edges |
| Is it faithful to the input? | **No.** Back-projection 40.9 dB vs 57.3 dB for Lanczos; colour shift ΔE00 0.94 |
| Against ground truth (320x240 → 640x480)? | **Loses on average** on every full-reference metric: PSNR-Y 36.1 vs 44.3 dB, LPIPS 0.044 vs 0.038, DISTS 0.066 vs 0.049. It wins LPIPS only on the two slow clips |
| Faces | **Ruined** in all clips, all model sizes and all hff / guidance / step settings |
| Temporal stability | Warp error 1.38 vs 0.70 for the input (≈2x): the generated texture crawls |
| Frame interpolation (12.5 → 25 fps) | **On par with ffmpeg `minterpolate`** on the new frames (36.98 vs 37.14 dB, LPIPS 0.026 vs 0.027), but it re-renders the kept frames too and costs ~40x more |
| Do the knobs help? | Barely. hff 0 → 1 moves the output's sharpness only 0.245 → 0.272; 20-step base ≈ 1-step; 20M ≈ 200M visually |
| Cost | 4-core CPU: 14.0 s per 1280x960 frame (200M), 11.7 s (20M); ~11 h for the full 115 s video. RTX 4090 Laptop GPU: 0.88 s and 0.84 s; ~42 min for the full video (§9) |

What was **not** tested: Steppe's intended use, upscaling latents *inside* a Wan / Qwen-Image generation graph,
where there is no encode step, no source to stay faithful to, and the faces are generated rather than real. The
results here apply to restoring real, low-resolution footage.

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
  in the input itself. That is 1.7–2.4x the natural level depending on the clip: 2.4x on the static wide shot (0.78 vs 0.32)
  and 2.0x on the pan (2.02 vs 0.99). The sequin sparkle and the face texture crawl from frame to frame. The VAE
  round-trip alone is at 1.04.
* **Motion blur is left alone.** Blurred arms and tutus stay blurred, with no ringing or invented edges, and the
  dark background stays clean. Steppe only changes areas that already have texture.
* **200M vs 20M:** the 200M model is better on every metric (back-projection +0.8 dB, warp error 1.38 vs 1.53, MUSIQ
  37.9 vs 35.0). At normal viewing size the two look alike, and they fail on the faces the same way.

## 4. Fidelity: 320x240 → 640x480 against the original frames

Input: the original frames bicubic-downscaled to 320x240. The source only holds ~320x240 worth of detail (see
[`video/README.md`](../../video/README.md)), so this is a test against real detail, not against compression noise.

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,wanvae-roundtrip,steppe-20M-1step,steppe-200M-1step,steppe-200M-base,wanvae-floor metrics=psnr_y,ssim_y,lpips,dists,delta_e00,hff,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | hff | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | 0.032 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0486** | **0.44** | 0.035 | 0.71 | 40.6 |
| Wan VAE round-trip + Lanczos | 39.05 | 0.9769 | 0.0521 | 0.0698 | 1.10 | 0.043 | 1.12 | 40.1 |
| Steppe 20M 1-step (lite) | 35.36 | 0.9567 | 0.0567 | 0.0869 | 1.53 | 0.269 | 1.70 | 45.5 |
| Steppe 200M 1-step (default) | 36.08 | 0.9629 | 0.0441 | 0.0660 | 1.39 | 0.259 | 1.52 | **48.1** |
| Steppe 200M base, 20 steps | 36.04 | 0.9634 | 0.0429 | 0.0630 | 1.40 | 0.249 | 1.50 | 48.0 |
| Wan VAE floor (GT enc→dec) | 43.95 | 0.9901 | 0.0106 | 0.0188 | 0.78 | 0.200 | 1.00 | 47.4 |
| *Ground truth (original frames)* | – | – | – | – | – | 0.165 | 0.70 | – |
<!-- /table -->

LPIPS per clip:

<!-- table experiment=sr2x_ref methods=lanczos,wanvae-roundtrip,steppe-20M-1step,steppe-200M-1step,steppe-200M-base,wanvae-floor per_clip=lpips -->
| method | wide | spin | pan | closeup | mean |
|---|---:|---:|---:|---:|---:|
| Lanczos | 0.0451 | **0.0351** | **0.0363** | 0.0365 | **0.0383** |
| Wan VAE round-trip + Lanczos | 0.0552 | 0.0498 | 0.0558 | 0.0475 | 0.0521 |
| Steppe 20M 1-step (lite) | 0.0471 | 0.0486 | 0.0901 | 0.0411 | 0.0567 |
| Steppe 200M 1-step (default) | 0.0373 | 0.0395 | 0.0650 | 0.0346 | 0.0441 |
| Steppe 200M base, 20 steps | **0.0359** | 0.0389 | 0.0624 | **0.0344** | 0.0429 |
| Wan VAE floor (GT enc→dec) | 0.0061 | 0.0113 | 0.0159 | 0.0092 | 0.0106 |
<!-- /table -->

![Faces against the ground truth, sr2x_ref frame 24](results/figures/faces_sr2x_ref.jpg)

![Fidelity trade-off: LPIPS vs PSNR-Y](results/figures/chart_ref_tradeoff.png)

Crops with the ground truth: [wide](results/figures/crops_sr2x_ref_wide.jpg) ·
[spin](results/figures/crops_sr2x_ref_spin.jpg) · [pan](results/figures/crops_sr2x_ref_pan.jpg) ·
[closeup](results/figures/crops_sr2x_ref_closeup.jpg).

* **Steppe is less faithful than Lanczos on every averaged full-reference metric:** PSNR-Y 36.1 vs 44.3 dB,
  SSIM 0.963 vs 0.992, ΔE00 1.39 vs 0.44, and on the perceptual metrics too (LPIPS 0.044 vs 0.038, DISTS 0.066 vs
  0.049). Generative upscalers usually trade PSNR for better LPIPS. Here Steppe gets that trade only on the two slow
  clips (wide 0.037 vs 0.045, closeup 0.035 vs 0.036). On motion it loses badly (pan 0.065 vs 0.036, spin 0.040 vs
  0.035).
* **Most of the damage happens at encode time, not decode time.** The Wan VAE floor (the 640x480 ground truth
  encoded and decoded) scores 43.95 dB and LPIPS 0.011, so the decoder can represent these frames almost
  perfectly. A 320x240 input, though, becomes a 40x30 latent. The VAE round-trip of that input alone falls to
  39.1 dB, and Steppe has to invent everything between that and the 80x60 latent it hands to the decoder.
  Compared with that round-trip it improves LPIPS (0.044 vs 0.052) and costs another 3 dB of PSNR.
* **It over-sharpens relative to the truth.** Output hff is 0.259 against 0.165 for the original frames (0.200 for
  the VAE floor). The no-reference scores follow the texture, not the correctness: MUSIQ gives Steppe 48.1, more
  than the VAE floor (47.4) and far more than Lanczos (40.6).
* **Faces:** with the ground truth beside them the failure is plain. Every Steppe variant (20M, 200M, the 20-step
  base, hff 0.3, hff off) turns the closeup face into a mask with two dark holes for eyes and a slit for a mouth,
  and the pan face into a tangle of streaks. Lanczos and the VAE round-trip are blurry but still faces. The
  bodice sequins the original shows are flattened into smooth red with a few invented streaks
  ([closeup crops, all settings](results/figures/crops_sr2x_ref_sweep_closeup.jpg)).
* **20 Euler steps (base model) ≈ 1 step:** 36.04 vs 36.08 dB, LPIPS 0.043 vs 0.044, DISTS 0.063 vs 0.066, the same
  faces, for 17x the upscale time. The distillation loses nothing that matters here.
* **Temporal stability:** warp error 1.52 vs 0.70 in the original frames, the same ~2x as in the native test.

## 5. Sharpness control: hff, guidance, seed

<!-- table experiment=sr2x_ref methods=steppe-200M-1step_hff-off,steppe-200M-1step_hff0.3,steppe-200M-1step_hff0.6,steppe-200M-1step,steppe-200M-1step_hff1.0,steppe-200M-1step_g2 metrics=psnr_y,lpips,dists,delta_e00,hff,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | hff | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 200M 1-step, hff off | 36.22 | 0.0425 | 0.0633 | 1.38 | 0.245 | 1.50 | 46.7 |
| 200M 1-step, hff 0.3 | **36.23** | **0.0424** | **0.0629** | **1.38** | 0.243 | **1.50** | 46.5 |
| 200M 1-step, hff 0.6 | 36.17 | 0.0428 | 0.0639 | 1.38 | 0.249 | 1.50 | 47.2 |
| Steppe 200M 1-step (default) | 36.08 | 0.0441 | 0.0660 | 1.39 | 0.259 | 1.52 | 48.1 |
| 200M 1-step, hff 1.0 | 35.96 | 0.0464 | 0.0691 | 1.40 | 0.272 | 1.53 | **48.9** |
| 200M 1-step, guidance 2 | 36.03 | 0.0453 | 0.0677 | 1.39 | 0.268 | 1.53 | 48.6 |
| *Ground truth (original frames)* | – | – | – | – | 0.165 | 0.70 | – |
<!-- /table -->

Seed and temporal window (run on `spin` and `closeup` only, so the default row here is the mean of those two clips):

<!-- table experiment=sr2x_ref methods=steppe-200M-1step,steppe-200M-1step_seed1,steppe-200M-1step_win4 metrics=psnr_y,lpips,dists,delta_e00,hff,warp_error clips=spin,closeup rows=+reference -->
| method | PSNR-Y dB ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | hff | warp error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Steppe 200M 1-step (default) | 36.81 | 0.0371 | 0.0638 | 1.31 | 0.255 | 1.41 |
| 200M 1-step, seed 1 | 36.80 | 0.0367 | 0.0649 | 1.30 | 0.251 | **1.41** |
| 200M 1-step, temporal window 4 | **36.85** | **0.0367** | **0.0619** | **1.29** | 0.236 | 1.43 |
| *Ground truth (original frames)* | – | – | – | – | 0.159 | 0.74 |
<!-- /table -->

![hff sweep](results/figures/chart_hff_sweep.png)

Crops of every setting: [wide](results/figures/crops_sr2x_ref_sweep_wide.jpg) ·
[spin](results/figures/crops_sr2x_ref_sweep_spin.jpg) · [pan](results/figures/crops_sr2x_ref_sweep_pan.jpg) ·
[closeup](results/figures/crops_sr2x_ref_sweep_closeup.jpg).

* **The sharpness knob has little leverage on this footage.** Asking for hff 0 → 1 moves the measured output only
  from 0.245 to 0.272 (the original frames are at 0.165). The model generates about the same amount of texture
  whatever it is asked for, and it never comes near the 0.9 it is told to hit by default.
* **Lower settings are slightly more faithful:** hff 0.3 gives LPIPS 0.0424 and 36.23 dB against 0.0441 and
  36.08 dB at the default 0.9. The best setting is still far from Lanczos (0.0383, 44.25 dB). The difference
  between settings is hard to see at 100 %, and the faces look the same at every setting.
* **Guidance 2** behaves like hff 1.0: a bit more texture (hff 0.268), slightly worse fidelity.
* **Seed:** seed 0 vs seed 1 differ by 0.01 dB and 0.0004 LPIPS. The generated texture changes in detail, not in
  structure, so the results above are not a lucky or unlucky seed.
* **Temporal window 4** (process 4 latent frames at a time with 2 frames of context, meant for long videos)
  matches full-clip processing (36.85 vs 36.81 dB, warp error 1.43 vs 1.41). Windowing saves memory without
  costing quality here, but it does not reduce flicker either.
* If you use Steppe on footage like this anyway, use **hff 0.3–0.6**: slightly more faithful, otherwise identical.

## 6. Frame interpolation: 12.5 fps → 25 fps

Input: every second frame of 97-frame clips (12.5 fps); the model fills in the 48 dropped frames. DISTS is
measured on the new frames only.

<!-- table experiment=vfi2x_ref methods=repeat,blend,minterpolate,steppe-20M-1step,steppe-200M-1step,wanvae-floor metrics=psnr_y_interp,ssim_y_interp,lpips_interp,dists,warp_error rows=+reference -->
| method | PSNR-Y dB ↑ (new frames) | SSIM-Y ↑ (new frames) | LPIPS ↓ (new frames) | DISTS ↓ | warp error ↓ |
|---|---:|---:|---:|---:|---:|
| Frame repeat | 29.75 | 0.9274 | 0.0466 | **0.0377** | 3.19 |
| Linear blend | 32.57 | 0.9417 | 0.0560 | 0.0666 | 2.37 |
| ffmpeg minterpolate (MCI) | **37.14** | **0.9817** | 0.0265 | 0.0404 | **1.01** |
| Steppe 20M 1-step (lite) | 36.75 | 0.9769 | 0.0294 | 0.0463 | 1.23 |
| Steppe 200M 1-step (default) | 36.98 | 0.9785 | **0.0259** | 0.0393 | 1.20 |
| Wan VAE floor (GT enc→dec) | 44.60 | 0.9909 | 0.0096 | 0.0194 | 0.91 |
| *Ground truth (original frames)* | – | – | – | – | 0.60 |
<!-- /table -->

New frames, PSNR-Y per clip:

<!-- table experiment=vfi2x_ref methods=blend,minterpolate,steppe-20M-1step,steppe-200M-1step,wanvae-floor per_clip=psnr_y_interp -->
| method | wide | spin | pan | closeup | mean |
|---|---:|---:|---:|---:|---:|
| Linear blend | 34.04 | 32.23 | 29.76 | 34.25 | 32.57 |
| ffmpeg minterpolate (MCI) | **37.76** | 35.52 | 34.98 | **40.28** | **37.14** |
| Steppe 20M 1-step (lite) | 37.38 | **35.72** | 34.92 | 38.99 | 36.75 |
| Steppe 200M 1-step (default) | 37.63 | 35.70 | **35.22** | 39.38 | 36.98 |
| Wan VAE floor (GT enc→dec) | 44.62 | 44.79 | 44.27 | 44.73 | 44.60 |
<!-- /table -->

![Frame interpolation, pan, a generated frame](results/figures/crops_vfi2x_ref_pan.jpg)

More: [wide](results/figures/crops_vfi2x_ref_wide.jpg) · [spin](results/figures/crops_vfi2x_ref_spin.jpg) ·
[closeup](results/figures/crops_vfi2x_ref_closeup.jpg).

* **Steppe's frame interpolation matches ffmpeg's motion-compensated `minterpolate`, no more.** On the dropped
  frames: 36.98 vs 37.14 dB, SSIM 0.979 vs 0.982, LPIPS 0.0259 vs 0.0265 (best of all methods), DISTS 0.039 vs
  0.040. Steppe edges ahead on the two fast clips (pan 35.22 vs 34.98 dB, spin 35.70 vs 35.52) and falls behind on
  the slow ones (closeup 39.38 vs 40.28). Both are far ahead of frame repeat (29.8 dB) and of linear blending,
  which ghosts.
* **The Wan VAE is not the limit:** the VAE floor reproduces the dropped frames at 44.6 dB. The gap is the
  interpolation itself.
* **It also changes the frames it was given.** The baselines copy the 49 kept frames unchanged. Steppe re-renders
  them through the VAE: ≈41 dB against the originals (from the all-frame mean, 39.08 dB, and the new-frame mean,
  36.98 dB), versus 44.0 dB for the VAE floor. Temporal stability is worse than `minterpolate` (warp error 1.20 vs
  1.01; original 0.60).
* The 20M model is a little behind (36.75 dB, LPIPS 0.029). At 640x480, interpolation costs 3.5 s per output
  frame against 0.08 s for `minterpolate`.

## 7. 2x space + 2x time in one pass (demo)

The full Steppe mode: 49 frames at 640x480 / 25 fps in, 97 frames at **1280x960 / 50 fps** out, one network pass
(`closeup` clip, 200M 1-step, defaults). There is no reference at 1280x960 / 50 fps, so this is a demo with
no-reference scores. The even output frames are compared with the input for back-projection.

* Videos: [`demo_st2x_closeup.mp4`](results/figures/demo_st2x_closeup.mp4) (Steppe output) ·
  [`compare_st2x_closeup.mp4`](results/figures/compare_st2x_closeup.mp4) (Lanczos + `minterpolate` | Steppe,
  side by side).
* Crop of a generated frame: [`crops_st2x_native_closeup.jpg`](results/figures/crops_st2x_native_closeup.jpg).

<!-- table experiment=st2x_native methods=lanczos+blend,lanczos+minterpolate,steppe-200M-1step metrics=bp_psnr_y,bp_delta_e00,hff,niqe,musiq,clipiqa,seconds_per_output_frame -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | CPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lanczos + blend | **58.28** | **0.11** | 0.024 | 7.89 | 33.9 | **0.220** | 0.01 |
| Lanczos + minterpolate | 55.91 | 0.40 | 0.047 | 7.50 | 33.9 | 0.200 | 0.34 |
| Steppe 200M 1-step (default) | 40.78 | 0.97 | 0.188 | **7.01** | **40.3** | 0.210 | 12.22 |
<!-- /table -->

* The motion is smooth and the in-between frames show no ghosting. Spatially the output behaves exactly like the
  2x-only mode: more texture (MUSIQ 40.3 vs 33.9), back-projection 40.8 dB, and the same mask-like face.
* It took 1185 s for 97 output frames (12.2 s per frame). That is cheaper per frame than spatial-only 2x, because
  the encode is shared, but the 1280x960 decode of 97 frames alone took 895 s.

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
| Wan VAE round-trip + Lanczos | 14 | – | 23 | 0.76 | 2.7 |
| Steppe 20M 1-step (lite) | 13 | 5 | 112 | 2.66 | 4.8 |
| Steppe 200M 1-step (default) | 14 | 37 | 119 | 3.47 | 5.0 |
| Steppe 200M base, 20 steps | 14 | 635 | 114 | 15.57 | 5.1 |
<!-- /table -->

<!-- table experiment=vfi2x_ref methods=minterpolate,steppe-20M-1step,steppe-200M-1step metrics=encode_seconds,upscale_seconds,decode_seconds,seconds_per_output_frame,decode_peak_rss_gb -->
| method | encode s | upscale s | decode s | CPU s / frame | decode peak RAM GB |
|---|---:|---:|---:|---:|---:|
| ffmpeg minterpolate (MCI) | – | – | – | 0.08 | – |
| Steppe 20M 1-step (lite) | 65 | 9 | 209 | 2.92 | 4.9 |
| Steppe 200M 1-step (default) | 65 | 63 | 207 | 3.45 | 5.0 |
<!-- /table -->

VAE precision: bfloat16 (used everywhere) vs float32 Wan VAE, `sr2x_ref` / `closeup`, Steppe 200M 1-step:

<!-- table experiment=sr2x_ref methods=steppe-200M-1step,steppe-200M-1step@fp32vae metrics=psnr_y,ssim_y,lpips,dists,delta_e00,hff,warp_error clips=closeup -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | hff | warp error ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Steppe 200M 1-step (default) | 37.12 | 0.9667 | 0.0346 | 0.0623 | 1.28 | 0.262 | 1.38 |
| 200M 1-step, fp32 VAE | **37.15** | **0.9669** | **0.0345** | **0.0615** | **1.28** | 0.258 | **1.37** |
<!-- /table -->

![Where the time goes](results/figures/chart_speed.png)

* **The Wan VAE, not Steppe, is the cost.** For one 49-frame clip at 1280x960 with the 200M model, the run takes
  60 s to encode, 122 s to upscale and 502 s to decode. Decoding is 73 % of the time. That is why the 20M model is
  only 16 % faster end to end (11.7 vs 14.0 s per frame) even though its upscale step is 8x faster.
* **The base model's 20 steps** take 635 s per clip at 640x480 against 37 s for the 1-step model (17x) for the
  same quality (§4), so use the 1-step model.
* **Full video:** 2875 frames × 14 s ≈ 11 h at 1280x960 on this CPU; ≈ 42 min on a laptop RTX 4090 (§9).
* **Memory:** peak 6.3 GB during the tiled 1280x960 decode and 5 GB at 640x480. The untiled 1280x960 decode did not
  fit in 15 GB.
* **bf16 VAE is free speed.** On `closeup` the float32 VAE gives the same result (37.15 vs 37.12 dB, LPIPS
  0.0345 vs 0.0346) but takes 50 s instead of ~14 s to encode, 353 s instead of ~119 s to decode, and peaks at
  7.8 GB of RAM instead of 5.0.
* **Timing hygiene:** a few early runs overlapped with scoring jobs on the same 4 cores (the `closeup` clip of
  `sr2x_native` for 200M, 20M and the round-trip, and of `sr2x_ref` for 200M, the round-trip, the floor and the
  base model). Their sidecars carry `timing_contended: true` and are left out of the timing means above, which
  therefore average the other three clips. Their quality results are unaffected.
* **Reproducibility:** model weights, VAE and code are pinned to commits (header table); seed 0; every output's
  settings, latent shapes, timings and peak RAM are in [`results/`](results/) and the per-output JSON sidecars.

## 9. On an NVIDIA GPU

Every run in this report (all of [`run_all.py`](run_all.py), 70 outputs) was repeated on a laptop GPU and scored with
the same harness. The GPU results are in [`results/cuda/`](results/cuda/); every other section of this report
shows the CPU run.

| | |
|---|---|
| hardware | NVIDIA GeForce RTX 4090 Laptop GPU (16 GB, 175 W) in a laptop with an Intel Core i9-13980HX and 64 GB RAM, Windows 11, driver 566.07 (WDDM) |
| software | torch 2.9.1+cu128 (`uv sync --no-group cpu --group cu128`), Python 3.12.3; same diffusers, steppe, weights, settings and seeds as the CPU run. VAE and Steppe in bfloat16 |
| what differs from the CPU run | CUDA kernels instead of oneDNN; 1280x960 decodes in 3x3 tiles instead of 2x2 (VRAM, see below); one untimed warm-up pass per model and input shape |
| date | 2026-11-30 |

**Same pictures, 14–36x faster.** Every quality result of §3–§8 holds on the GPU to within the noise of the
metrics, and the faces are the same masks. The verdict does not change. The cost does: the default 200M model takes
**0.88 s per 1280x960 frame instead of 14.0 s**, all of `run_all.py` takes 19 min instead of ~6 h, and the full
115 s video would take about 42 min instead of 11 h. The speed-ups compare this GPU with the 4-core cloud CPU of the
main run; the laptop's own 24-core CPU was not measured.

### Speed

Native 2x (640x480 → 1280x960, 49 frames per clip, mean per clip), GPU:

<!-- table experiment=sr2x_native methods=wanvae-roundtrip,steppe-20M-1step,steppe-200M-1step metrics=encode_seconds,upscale_seconds,decode_seconds,seconds_per_output_frame,encode_peak_vram_gb,upscale_peak_vram_gb,decode_peak_vram_gb runs=cuda -->
| method | encode s | upscale s | decode s | GPU s / frame | encode peak VRAM GB | upscale peak VRAM GB | decode peak VRAM GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wan VAE round-trip + Lanczos | 4.1 | – | 6.7 | 0.23 | 8.2 | – | 9.0 |
| Steppe 20M 1-step (lite) | 4.1 | 0.4 | 36.4 | 0.84 | 8.2 | 0.8 | 6.7 |
| Steppe 200M 1-step (default) | 4.1 | 2.4 | 36.5 | 0.88 | 8.2 | 2.0 | 7.1 |
<!-- /table -->

CPU and GPU, seconds per output frame:

<!-- table experiment=sr2x_native methods=wanvae-roundtrip,steppe-20M-1step,steppe-200M-1step metrics=encode_seconds,upscale_seconds,decode_seconds,seconds_per_output_frame runs=cpu,cuda -->
| method | encode s | upscale s | decode s | s / frame |
|---|---:|---:|---:|---:|
| Wan VAE round-trip + Lanczos · CPU | 59.8 | – | 105.5 | 3.39 |
| Wan VAE round-trip + Lanczos · GPU | 4.1 | – | 6.7 | 0.23 |
| Steppe 20M 1-step (lite) · CPU | 59.8 | 15.0 | 497.7 | 11.68 |
| Steppe 20M 1-step (lite) · GPU | 4.1 | 0.4 | 36.4 | 0.84 |
| Steppe 200M 1-step (default) · CPU | 59.8 | 122.5 | 502.4 | 13.97 |
| Steppe 200M 1-step (default) · GPU | 4.1 | 2.4 | 36.5 | 0.88 |
<!-- /table -->

<!-- table experiment=sr2x_ref methods=wanvae-roundtrip,steppe-20M-1step,steppe-200M-1step,steppe-200M-base metrics=encode_seconds,upscale_seconds,decode_seconds,seconds_per_output_frame runs=cpu,cuda -->
| method | encode s | upscale s | decode s | s / frame |
|---|---:|---:|---:|---:|
| Wan VAE round-trip + Lanczos · CPU | 14.1 | – | 23.0 | 0.76 |
| Wan VAE round-trip + Lanczos · GPU | 1.6 | – | 2.5 | 0.09 |
| Steppe 20M 1-step (lite) · CPU | 13.4 | 4.6 | 112.2 | 2.66 |
| Steppe 20M 1-step (lite) · GPU | 1.6 | 0.1 | 6.8 | 0.17 |
| Steppe 200M 1-step (default) · CPU | 14.1 | 37.2 | 118.8 | 3.47 |
| Steppe 200M 1-step (default) · GPU | 1.6 | 0.6 | 6.7 | 0.18 |
| Steppe 200M base, 20 steps · CPU | 14.1 | 635.1 | 113.6 | 15.57 |
| Steppe 200M base, 20 steps · GPU | 1.6 | 12.7 | 6.7 | 0.43 |
<!-- /table -->

<!-- table experiment=vfi2x_ref methods=steppe-20M-1step,steppe-200M-1step metrics=encode_seconds,upscale_seconds,decode_seconds,seconds_per_output_frame runs=cpu,cuda -->
| method | encode s | upscale s | decode s | s / frame |
|---|---:|---:|---:|---:|
| Steppe 20M 1-step (lite) · CPU | 65.0 | 9.0 | 209.2 | 2.92 |
| Steppe 20M 1-step (lite) · GPU | 4.1 | 0.2 | 13.1 | 0.18 |
| Steppe 200M 1-step (default) · CPU | 65.0 | 62.7 | 207.2 | 3.45 |
| Steppe 200M 1-step (default) · GPU | 4.1 | 1.3 | 13.2 | 0.19 |
<!-- /table -->

![Where the time goes, CPU vs GPU](results/figures/chart_speed_cpu_cuda.png)

* **The Wan VAE is an even larger share of the time on the GPU.** Steppe itself gets ~50x faster (2.4 s instead
  of 122 s per 1280x960 clip; 12.7 s instead of 635 s for the 20-step base model), the VAE only ~14x (decode 36.5 s
  instead of 502 s, encode 4.1 s instead of 60 s). The 1280x960 decode is now 85 % of the time (73 % on the CPU),
  so the 20M model saves only 5 % end to end (0.84 vs 0.88 s per frame).
* **The 20-step base model** costs 2.3x the 1-step model on the GPU (0.43 vs 0.18 s per frame at 640x480; 4.5x on
  the CPU), still for the same quality.
* **2x space + 2x time** (§7): 97 frames at 1280x960 / 50 fps in 81 s (0.83 s per frame) instead of 1185 s.
* **Full video:** 2875 frames × 0.88 s ≈ 42 min at 1280x960. This is extrapolated from the clip timings; the full
  video was not processed. Real time (25 fps) would need a 22x faster pipeline.
* **VRAM:** peaks of 8.2 GB allocated for the 640x480 encode, 7.1 GB for the 3x3-tiled 1280x960 decode and 9.4 GB
  for the untiled 640x480 decodes. Steppe itself needs about 2 GB (4.7 GB in the 2x space + time demo). With its
  cache, PyTorch reserves up to ~12 GB in total, so plan on a 16 GB card.
* **Timing hygiene:** an untimed warm-up pass per model and input shape, an emptied CUDA cache at the start of
  every phase, and no other compute job on the GPU (it also drives the laptop's display). Two complete runs
  produced bit-identical outputs, and the total times of the clips of one configuration are within 2 % of each
  other. In the first run, before the cache was emptied between phases, the 200M frame-interpolation decode
  spilled out of VRAM on three of four clips (42–45 s instead of 13 s, see below). Those timings were discarded
  and the whole run was repeated.

### Same results as on the CPU

Native 2x:

<!-- table experiment=sr2x_native methods=wanvae-roundtrip,steppe-20M-1step,steppe-200M-1step metrics=bp_psnr_y,bp_ssim_y,bp_delta_e00,hff,warp_error,niqe,musiq,clipiqa runs=cpu,cuda -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. SSIM-Y ↑ | back-proj. ΔE00 ↓ | hff | warp error ↓ | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Wan VAE round-trip + Lanczos · CPU | 44.14 | 0.9906 | 0.78 | 0.034 | 1.04 | 7.81 | 32.6 | 0.195 |
| Wan VAE round-trip + Lanczos · GPU | 44.11 | 0.9906 | 0.79 | 0.036 | 1.05 | 7.79 | 32.6 | 0.193 |
| Steppe 20M 1-step (lite) · CPU | 40.06 | 0.9816 | 1.05 | 0.190 | 1.53 | 7.19 | 35.0 | 0.195 |
| Steppe 20M 1-step (lite) · GPU | 40.06 | 0.9816 | 1.05 | 0.191 | 1.53 | 7.17 | 35.2 | 0.196 |
| Steppe 200M 1-step (default) · CPU | 40.88 | 0.9851 | 0.94 | 0.186 | 1.38 | 7.18 | 37.9 | 0.191 |
| Steppe 200M 1-step (default) · GPU | 40.88 | 0.9851 | 0.94 | 0.187 | 1.37 | 7.18 | 38.0 | 0.192 |
<!-- /table -->

Against the original frames (320x240 → 640x480):

<!-- table experiment=sr2x_ref methods=wanvae-roundtrip,steppe-20M-1step,steppe-200M-1step,steppe-200M-base,wanvae-floor metrics=psnr_y,ssim_y,lpips,dists,delta_e00,hff,warp_error,musiq runs=cpu,cuda -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | hff | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Wan VAE round-trip + Lanczos · CPU | 39.05 | 0.9769 | 0.0521 | 0.0698 | 1.10 | 0.043 | 1.12 | 40.1 |
| Wan VAE round-trip + Lanczos · GPU | 39.03 | 0.9768 | 0.0522 | 0.0716 | 1.12 | 0.046 | 1.17 | 40.1 |
| Steppe 20M 1-step (lite) · CPU | 35.36 | 0.9567 | 0.0567 | 0.0869 | 1.53 | 0.269 | 1.70 | 45.5 |
| Steppe 20M 1-step (lite) · GPU | 35.36 | 0.9567 | 0.0567 | 0.0874 | 1.53 | 0.279 | 1.71 | 45.5 |
| Steppe 200M 1-step (default) · CPU | 36.08 | 0.9629 | 0.0441 | 0.0660 | 1.39 | 0.259 | 1.52 | 48.1 |
| Steppe 200M 1-step (default) · GPU | 36.08 | 0.9629 | 0.0441 | 0.0663 | 1.39 | 0.269 | 1.52 | 48.1 |
| Steppe 200M base, 20 steps · CPU | 36.04 | 0.9634 | 0.0429 | 0.0630 | 1.40 | 0.249 | 1.50 | 48.0 |
| Steppe 200M base, 20 steps · GPU | 36.05 | 0.9634 | 0.0429 | 0.0634 | 1.40 | 0.259 | 1.50 | 48.0 |
| Wan VAE floor (GT enc→dec) · CPU | 43.95 | 0.9901 | 0.0106 | 0.0188 | 0.78 | 0.200 | 1.00 | 47.4 |
| Wan VAE floor (GT enc→dec) · GPU | 43.93 | 0.9900 | 0.0106 | 0.0191 | 0.79 | 0.212 | 1.01 | 47.4 |
<!-- /table -->

Frame interpolation (new frames):

<!-- table experiment=vfi2x_ref methods=steppe-20M-1step,steppe-200M-1step,wanvae-floor metrics=psnr_y_interp,ssim_y_interp,lpips_interp,dists,warp_error runs=cpu,cuda -->
| method | PSNR-Y dB ↑ (new frames) | SSIM-Y ↑ (new frames) | LPIPS ↓ (new frames) | DISTS ↓ | warp error ↓ |
|---|---:|---:|---:|---:|---:|
| Steppe 20M 1-step (lite) · CPU | 36.75 | 0.9769 | 0.0294 | 0.0463 | 1.23 |
| Steppe 20M 1-step (lite) · GPU | 36.75 | 0.9769 | 0.0295 | 0.0462 | 1.24 |
| Steppe 200M 1-step (default) · CPU | 36.98 | 0.9785 | 0.0259 | 0.0393 | 1.20 |
| Steppe 200M 1-step (default) · GPU | 36.98 | 0.9785 | 0.0260 | 0.0394 | 1.20 |
| Wan VAE floor (GT enc→dec) · CPU | 44.60 | 0.9909 | 0.0096 | 0.0194 | 0.91 |
| Wan VAE floor (GT enc→dec) · GPU | 44.58 | 0.9909 | 0.0096 | 0.0195 | 0.91 |
<!-- /table -->

* **The GPU reproduces the CPU run.** On every clip of every method, PSNR-Y agrees to within 0.04 dB, SSIM-Y to
  0.0002 and LPIPS to 0.0003. NIQE, MUSIQ (≤ 0.2), CLIP-IQA and warp error (≤ 0.06) move much less than they differ
  between clips. The crops and faces are indistinguishable from the CPU figures in §3–§7. The classical
  baselines, scored by the same harness on a different machine, agree with the CPU run's to within 3e-5, so the
  scoring is not the source of any difference.
* **One small, systematic difference: bf16 grain.** hff, the most noise-sensitive measure, is 0.004–0.012 higher
  on average on the GPU for every 640x480 output, the Wan VAE floor included, which involves no Steppe at all
  (0.001–0.002 at 1280x960). DISTS moves by up to 0.002. With the float32 VAE, CPU and GPU agree on every metric
  (last table of this section). So the source is the bf16 VAE decoder: its GPU kernels round differently from the
  CPU's AMX kernels and leave a faint grain that PSNR and LPIPS do not see.

### Decode tiles, VAE precision and VRAM

`sr2x_native` / `closeup`, Steppe 200M 1-step on the GPU, 3x3 tiles (the GPU default) vs the CPU's 2x2 tiles:

<!-- table experiment=sr2x_native methods=steppe-200M-1step,steppe-200M-1step@tiles2x2 metrics=bp_psnr_y,bp_delta_e00,hff,warp_error,musiq,decode_seconds,decode_peak_vram_gb clips=closeup runs=cuda -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | hff | warp error ↓ | MUSIQ ↑ | decode s | decode peak VRAM GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Steppe 200M 1-step (default) | **41.17** | 0.90 | 0.183 | **1.32** | **39.0** | 36.8 | 7.1 |
| 200M 1-step, 2x2 decode tiles | 41.17 | **0.90** | 0.186 | 1.32 | 39.0 | 129.3 | 12.7 |
<!-- /table -->

bfloat16 vs float32 VAE (`sr2x_ref` / `closeup`, Steppe 200M 1-step), CPU and GPU:

<!-- table experiment=sr2x_ref methods=steppe-200M-1step,steppe-200M-1step@fp32vae metrics=psnr_y,ssim_y,lpips,dists,delta_e00,hff,warp_error clips=closeup runs=cpu,cuda -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | hff | warp error ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Steppe 200M 1-step (default) · CPU | 37.12 | 0.9667 | 0.0346 | 0.0623 | 1.28 | 0.262 | 1.38 |
| Steppe 200M 1-step (default) · GPU | 37.12 | 0.9667 | 0.0346 | 0.0627 | 1.29 | 0.272 | 1.39 |
| 200M 1-step, fp32 VAE · CPU | 37.15 | 0.9669 | 0.0345 | 0.0615 | 1.28 | 0.258 | 1.37 |
| 200M 1-step, fp32 VAE · GPU | 37.15 | 0.9669 | 0.0345 | 0.0615 | 1.28 | 0.258 | 1.37 |
<!-- /table -->

* **The decode tiles do not change the result.** On the same GPU, 3x3 and 2x2 tiles give the same
  back-projection (41.17 dB), warp error (1.32) and MUSIQ (39.0). The CPU's 2x2 output of this clip scores 41.18 dB
  and hff 0.182, against 0.183 for the GPU's 3x3 tiles and 0.186 for its 2x2 tiles. The 64 px blended overlap hides
  the seams either way.
* **On a 16 GB card they matter a lot for speed.** The 2x2 tiles allocate 12.7 GB during the decode, and PyTorch's
  cache reserves several GB more. Under Windows (WDDM), a CUDA program that runs out of VRAM does not fail: the
  driver moves memory to system RAM over PCIe, and the decode takes 129 s instead of 37 s (3.5x). Only the time
  shows it. The runner therefore uses 3x3 tiles on CUDA (`--tile-grid auto`) and empties the CUDA cache before every
  timed phase. On the CPU it keeps the 2x2 tiles, and CPU outputs are unchanged.
* **bf16 vs float32 VAE:** the same quality on both devices, as in §8. Unlike on the CPU, float32 is about as fast
  as bf16 on this GPU, because PyTorch runs float32 convolutions as TF32 on the tensor cores by default
  (`torch.backends.cudnn.allow_tf32`). On `closeup` the encode took 1.1 s instead of 1.6 s, the decode 7.4 s
  instead of 6.8 s, and the decode peaked at 7.1 GB of VRAM instead of 9.4 GB (one clip measured). The runner
  keeps bf16 on CUDA (`--vae-dtype auto`) so the GPU run matches the CPU run's precision; `--vae-dtype float32` is
  the choice for a GPU result without the bf16 grain.

---

## Reproduce

```bash
# from the repository root (bash or PowerShell)
cd bench
uv sync
uv run python prepare.py
uv run python baselines.py
cd ../models/steppe-wan2.1
uv sync
uv run python run_all.py      # downloads ~1.4 GB of weights on first use; ~6 h on 4 CPU cores
cd ../../bench
uv run python evaluate.py     # ~40 min on 4 CPU cores
uv run python figures.py --group steppe-wan2.1 --default steppe-200M-1step
uv run python tables.py ../models/steppe-wan2.1/README.md      # refreshes the tables in this file
```

The GPU run of §9 (NVIDIA, Linux or Windows; see the [repository README](../../README.md#running)):

```bash
cd models/steppe-wan2.1
uv sync --no-group cpu --group cu128
uv run --no-sync python run_all.py                     # ~19 min on an RTX 4090 Laptop GPU
uv run --no-sync python run.py --experiment sr2x_native --clips closeup --configs steppe-200M-1step     --tile-grid 2 --suffix @tiles2x2                   # the decode-tiling control of §9
cd ../../bench
uv run python evaluate.py --run cuda                   # -> results/cuda/
uv run python figures.py --group steppe-wan2.1 --default steppe-200M-1step --compare-runs "cpu=CPU: 4-core Xeon (AMX)" "cuda=GPU: RTX 4090 Laptop"
uv run python tables.py ../models/steppe-wan2.1/README.md
```

Apart from §9, the numbers in this report come from the CPU run described in the header.

Results are in [`results/`](results/) (`<experiment>.csv` / `.json`: mean over clips plus per-clip values; every
output's settings, timings and peak RAM are in the JSON). Lossless output frames are written to `work/` (git-ignored).
