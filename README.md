# upscale-bench

A small, reproducible benchmark for **video upscaling models**: what each model does to one real-world video.

* **One benchmark video:** [`video/`](video/), a low-bitrate 640x480 stage recording of a ballet variation
  (soft, compressed, small faces, fast motion, saturated reds). See [`video/README.md`](video/README.md).
* **One folder per model:** `models/<model>/` has its own isolated environment (`pyproject.toml` + `uv.lock`),
  runner, run script and a **report card** (`README.md`) with metrics, crops, videos and a verdict.
* **One shared, model-agnostic harness:** [`bench/`](bench/) (its own environment) cuts the clips, builds the
  inputs and ground truth, runs the classical baselines, scores every output with the same metrics and draws the
  figures. Models only exchange plain `uint8` RGB frame arrays with it, so environments never mix.

## Results so far

24 models in 23 folders (November 2026): what the Hugging Face Hub offered for video upscaling, plus the classic
video super-resolution networks from the papers' own releases. Short verdicts below; the numbers are in the
[leaderboards](#leaderboards) and the report cards, and [Improving the results](#improving-the-results) shows how to
get output that is both sharper and faithful.

| model | task | verdict on the benchmark video | report card |
|---|---|---|---|
| [TensorForger/Steppe-Wan2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1) | generative 2x latent upscaler (space and time) for Wan 2.1 VAE latents | **not recommended**: adds texture, but ruins the small faces, flickers ~2x, is less faithful than Lanczos (36.1 vs 44.3 dB) and costs 14 s per 1280x960 frame on a 4-core CPU (0.9 s on a laptop RTX 4090); frame interpolation ≈ ffmpeg `minterpolate` | [models/steppe-wan2.1](models/steppe-wan2.1/README.md) |
| [Real-ESRGAN](https://huggingface.co/Comfy-Org/Real-ESRGAN) x2plus / x4plus | frame-wise GAN image super-resolution | **cheap clean-up**: removes the compression blocks and draws crisp edges at 0.13 s / frame; faces smoothed but intact; not faithful (back-projection 42.6 vs 57.3 dB) and flickers ~1.5x | [models/realesrgan](models/realesrgan/README.md) |
| [Swin2SR](https://huggingface.co/caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr) (3 checkpoints) | frame-wise transformer image super-resolution (PSNR-trained) | **faithful, little visible gain**: classical-x2 is more consistent with its input than Lanczos (63.8 dB) and has the best PSNR on the bicubic-downscaled test (48.3 dB; LPIPS 0.013, behind only the classic video models), but barely sharpens and keeps the compression blocks; real-world-x4 cleans up softly; ~2 s / frame | [models/swin2sr](models/swin2sr/README.md) |
| [spacepxl/Wan2.1-VAE-upscale2x](https://huggingface.co/spacepxl/Wan2.1-VAE-upscale2x) | Wan 2.1 VAE with a 2x decoder | **better than Steppe, per frame only**: decoding each frame as an image adds detail (hff 0.28) with LPIPS 0.035 vs 0.038 for Lanczos, steadier and 2.6x faster than Steppe; on Wan *video* latents it is broken (image-only decoder) | [models/wan-vae-upscale2x](models/wan-vae-upscale2x/README.md) |
| [Lightricks/ltxv-spatial-upscaler-0.9.7](https://huggingface.co/Lightricks/ltxv-spatial-upscaler-0.9.7) | 2x latent upsampler for LTX-Video latents | **not usable alone**: without the 13B refinement pass it was made for, the output is soft and checkered; the LTX VAE (32x compression) already erases the faces | [models/ltxv-spatial-upscaler](models/ltxv-spatial-upscaler/README.md) |
| [stabilityai/sd-x2-latent-upscaler](https://huggingface.co/stabilityai/sd-x2-latent-upscaler) | 2x diffusion upscaler in Stable Diffusion latent space, per frame | **not recommended**: heavily hallucinated texture (hff 0.37), heavy flicker (warp error 1.77) and destroyed faces | [models/sd-x2-latent-upscaler](models/sd-x2-latent-upscaler/README.md) |
| [ByteDance-Seed/SeedVR2](https://huggingface.co/ByteDance-Seed/SeedVR2-3B) 3B / 7B | one-step diffusion video restoration (DiT) | **looks great, invents people**: clean, convincing faces on the real video (MUSIQ 47 vs 33), but from smaller inputs it draws different faces (LPIPS 0.10-0.13 vs 0.038); flickers (1.7); 1.4-1.6 s / frame with BlockSwap on 16 GB | [models/seedvr2](models/seedvr2/README.md) |
| [ruchangyao/FlashVSR_plus](https://huggingface.co/ruchangyao/FlashVSR_plus) Turbo / Base | one-step streaming diffusion VSR (Wan2.1-1.3B) | **high no-reference scores, low fidelity**: natural, convincing faces at 640x480 (MUSIQ 58, NIQE 4.9), but the output disagrees with its input (32.6-34.8 dB), shifts colour and flickers (warp error 1.9-2.1); breaks on 320x240 | [models/flashvsr-plus](models/flashvsr-plus/README.md) |
| [H-oliday/SwiftVR](https://huggingface.co/H-oliday/SwiftVR) | real-time one-step generative restoration (Wan2.2-5B) | **fastest generative model, mangles faces**: 0.10 s per 1280x960 frame (with 8-frame chunks on 16 GB), high no-reference scores, but swirled and smeared faces, flicker (1.9) and low fidelity (34.6 dB) | [models/swiftvr](models/swiftvr/README.md) |
| [zzqingz/InfVSR](https://huggingface.co/zzqingz/InfVSR) | one-step causal streaming VSR (Wan2.1-1.3B) | **pretty and unfaithful**: near-best NIQE / MUSIQ and natural faces, but they change expression; lowest back-projection (31.0 dB), strong colour shift, most flicker on the real video (2.13); 2 s / frame | [models/infvsr](models/infvsr/README.md) |
| [kandinskylab/Kandinsky-6.0-VSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) | tiled 2-step diffusion VSR (Kandinsky 6.0 family, diffusers) | **steadiest generative model, one of the slowest**: clean re-drawn faces with less flicker than the other diffusion models (warp error 1.10 vs 1.20-2.13), but low fidelity (33.5 dB) and 6.8 s / frame on 16 GB | [models/kandinsky6-vsr](models/kandinsky6-vsr/README.md) |
| [BasicVSR++](https://github.com/open-mmlab/mmagic/tree/main/configs/basicvsr_pp) (REDS / Vimeo BD) | recurrent video super-resolution (flow-guided deformable alignment, pixel loss) | **best in the bench**: the only kind of model that is both more faithful and sharper than Lanczos. Against ground truth the best LPIPS in the bench, 0.008 vs 0.038 (PSNR-Y 47.9 vs 44.3 dB), with eyes, mouths and tiara recovered from neighbouring frames; on the real video more self-consistent than Lanczos (64.4 vs 57.3 dB) with the same faces; sharpens the compression blocks a little | [models/basicvsrpp](models/basicvsrpp/README.md) |
| [BasicVSR](https://github.com/open-mmlab/mmagic/tree/main/configs/basicvsr) | bidirectional recurrent VSR (flow warping, pixel loss), BasicVSR++'s predecessor | **best value**: nearly BasicVSR++'s quality (LPIPS 0.011, back-projection 64.8 dB, same faces) at 0.37 s / frame, 3x faster | [models/basicvsr](models/basicvsr/README.md) |
| [EDVR-L](https://github.com/open-mmlab/mmagic/tree/main/configs/edvr) | sliding-window video super-resolution (5 frames, PCD alignment + TSA) | **nearly as good as BasicVSR++**: LPIPS 0.010, back-projection 64.0 dB, same faces; 1.5 s / frame | [models/edvr](models/edvr/README.md) |
| [VRT](https://github.com/JingyunLiang/VRT) (REDS / Vimeo BD) | video restoration transformer | **as faithful as BasicVSR++, much slower**: the most self-consistent output of all (65.2 dB), LPIPS 0.009; 7.7 s / frame in 128 px patches | [models/vrt](models/vrt/README.md) |
| [RealBasicVSR](https://github.com/open-mmlab/mmagic/tree/main/configs/real_basicvsr) | real-world recurrent VSR with a pre-cleaning module (GAN) | **an oil painting**: the best MUSIQ on the real video (61.0) by flattening everything into smooth patches; distorted faces, flicker (1.74); the no-GAN variant is very stable but blurred | [models/realbasicvsr](models/realbasicvsr/README.md) |
| [SPAN 2xNomosUni](https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl) | fast frame-wise 2x image model (community, JPEG-trained) | **a sharpener**: outlines every edge (hff 0.55, the highest on the real video) at 0.02 s / frame; same faces; not more faithful or better than Lanczos | [models/span](models/span/README.md) |
| [ATD 4xRealWebPhoto](https://huggingface.co/Phips/4xRealWebPhoto_v3_atd) | frame-wise transformer for degraded web photos (community) | **a slow clean-up GAN**: like Real-ESRGAN x4plus (painterly faces, a speckle on one) at 5.8 s / frame | [models/atd](models/atd/README.md) |
| [DOVE](https://huggingface.co/ZhengChen1999/DOVE) | one-step diffusion VSR (CogVideoX1.5-5B) | **re-draws the dancers, breaks on small inputs**: clean frames and moderate flicker for a diffusion model (1.20), but different faces on the real video and distorted ones from 320x240 | [models/dove](models/dove/README.md) |
| [SparkVSR](https://huggingface.co/JiongzeYu/SparkVSR) | one-step keyframe-propagating diffusion VSR (CogVideoX1.5-5B) | **DOVE's sibling**: the same look and faults without a keyframe; a faithful keyframe (BasicVSR++'s first frame) makes it sharper but flickerier and less faithful, not better | [models/sparkvsr](models/sparkvsr/README.md) |
| [Stream-DiffVSR](https://huggingface.co/Jamichsu/Stream-DiffVSR) | 4-step auto-regressive diffusion VSR (SD x4 upscaler + ControlNet), `sr2x_ref` only | **the most faithful diffusion model**: from 320x240 it keeps the faces and beats Lanczos on LPIPS (0.027 vs 0.038; PSNR-Y 43.9 vs 44.3 dB), but flickers (1.34); the real 640x480 video (2560x1920 inside the pipeline) does not fit 16 GB; the card calls the checkpoint a proof of concept | [models/stream-diffvsr](models/stream-diffvsr/README.md) |
| [STAR](https://huggingface.co/SherryX/STAR) (I2VGen-XL, light degradation) | 15-step diffusion VSR with a video ControlNet UNet, `sr2x_ref` only | **the most generative model, unusable here**: redraws the scene (pleated tutu, lace tights, painted mask-like faces); the worst LPIPS (0.36) and flicker (warp error 4.3) in the bench, the highest MUSIQ on the 320x240 test (67.6); 21 s per 640x480 frame | [models/star](models/star/README.md) |
| RIFE 4.26 · FILM ([Comfy-Org/Frame-Interpolation](https://huggingface.co/Comfy-Org/Frame-Interpolation)) | frame interpolation | **use these for 2x frame rate**: +1.6 dB over `minterpolate` and Steppe on the new frames, half the LPIPS, no ghosting; RIFE does a 97-frame clip in 0.4 s | [models/frame-interpolation](models/frame-interpolation/README.md) |

## What the bench shows

- **The best upscaler for this video is a pixel-loss video model from 2022: BasicVSR++.** It aligns neighbouring frames
  and recovers detail from them instead of inventing it. Against ground truth it has the best perceptual scores in
  the bench (LPIPS 0.008 vs 0.038 for Lanczos; the faces come back close to the originals), its output agrees with the
  real video's own frames better than Lanczos, and it is still visibly sharper. EDVR and VRT, the other two classic
  video super-resolution networks, come close; VRT is the most self-consistent of all but 7x slower. Caveat: all
  three are trained on bicubic downsampling, which the synthetic test also uses; on the real video their gain is
  smaller, and they sharpen the source's compression blocks a little.
- **Generative models make a new video that resembles this one.** The diffusion video upscalers (SeedVR2, FlashVSR+,
  InfVSR, SwiftVR, Kandinsky, DOVE, SparkVSR, STAR) and the GAN models (Real-ESRGAN, ATD, RealBasicVSR) top the
  no-reference metrics and lose to Lanczos on every full-reference one. With 10-20 px faces they redraw identity,
  expression, jewellery and make-up, and most flicker 1.5-3x the input's level (STAR 6x). From a 320x240 input DOVE, SparkVSR
  and STAR break down entirely.
- **A simple post-process makes generative output faithful: the wavelet low-band swap.** Keeping only the finest
  octave of a model's output and taking everything coarser from the input brings SeedVR2 5x closer to ground truth
  (LPIPS 0.134 → 0.026), halves the flicker of most diffusion models and keeps their sharpness; several then beat
  Lanczos. It cannot remove invented fine detail (eye-liner, jewellery outlines), and it brings back the compression
  blocks that live in the input's coarse bands. See [Improving the results](#improving-the-results).
- **For 2x frame rate, use RIFE or FILM**: +1.6 dB over ffmpeg `minterpolate` and Steppe on the new frames, at a
  fraction of the cost.
- **Latent upscalers built for generation pipelines do not transfer to real footage.** Steppe, the LTX-Video
  upsampler and the SD x2 upscaler lose to Lanczos on fidelity without adding usable detail.
- **16 GB is tight for 2026 video models.** On Windows, running out of VRAM does not fail: the driver silently
  spills into system memory and runs get 5-25x slower. Most models needed memory work beyond their defaults, listed in
  each report card: BlockSwap, VAE tiling, query-chunked or 4-D attention, freeing duplicated weights, height-sliced
  convolutions, batched optical flow, CPU-cached features, smaller temporal tiles or chunks, an explicit transformer
  swap, repacked weights. Most leave the output unchanged; the cards name the exceptions. Two models, STAR and
  Stream-DiffVSR, still did not fit at 1280x960 output and were run on the 320x240 test only.

## Improving the results

The first 13 models left a gap: nothing was both faithful to the video and visibly sharper than Lanczos. Two things
close it.

**1. Use a video model that takes detail from neighbouring frames, not one that invents it.** The classic pixel-loss
video super-resolution networks (BasicVSR++, EDVR, VRT) align several frames and recover detail that the single frame
does not contain. BasicVSR++ has the best perceptual scores against ground truth (LPIPS 0.008 vs 0.038 for Lanczos and 0.013
for the previous best) and, like EDVR and VRT, agrees with the real video's own frames better than Lanczos does, while
still sharpening it. They are trained on synthetic bicubic downsampling, so they do not remove the source's
compression blocks. Cleaning the frames first with a 1x H.264 artefact remover (Phips' RealPLKSR model) does not help:
it changes every frame on its own, and BasicVSR++ sharpens what it leaves into a visible mesh (row "after 1xDeH264
clean-up").

**2. Give generative models back the input's structure: the wavelet low-band swap.**
[`models/postprocess`](models/postprocess/run.py) keeps only the finest octave of a model's output (the detail the
input cannot contain) and takes everything coarser from the Lanczos-upscaled input, or from BasicVSR++'s output. It is
the "wavelet colour fix" of StableSR and SeedVR, applied at one level instead of five, so that it also corrects
shapes, not only colour. It costs 0.01-0.02 s per frame on the CPU. Against ground truth it makes SeedVR2 5x closer
(LPIPS 0.134 → 0.026) and halves the flicker of SeedVR2, SwiftVR, InfVSR and FlashVSR+, while keeping their sharpness
(hff unchanged). Several then beat Lanczos on LPIPS; Real-ESRGAN x2plus on BasicVSR++'s low band is the sharpest
faithful output (hff 0.25 vs 0.07 for BasicVSR++, LPIPS 0.017). What it cannot undo is invented fine detail:
eye-liner, jewellery outlines and skin texture that the diffusion model drew stay, now on the right face. The
no-reference scores drop back towards Lanczos's, because they reward exactly the invented texture the swap removes at
coarse scales.

On the 320x240 test alone (their 1280x960 runs do not fit 16 GB), the swap lifts the most faithful diffusion model,
Stream-DiffVSR, past Lanczos on PSNR-Y, LPIPS and DISTS (45.6 vs 44.3 dB, 0.015 vs 0.038, 0.022 vs 0.049), while the
most generative one, STAR, only improves from LPIPS 0.36 to 0.22.

Steering a generative model with a faithful keyframe does not work: SparkVSR given BasicVSR++'s first frame as its
keyframe becomes sharper, but flickers more and is less faithful than without it (LPIPS 0.14 vs 0.10).

On the real video, back-projection is not an independent test of the swap: it takes the coarse bands from the input,
and the metric checks agreement with the input (with a different filter, PIL bicubic). The ground-truth columns are
the independent test.

<!-- improvements -->
| method | LPIPS ↓ (GT) | DISTS ↓ (GT) | PSNR-Y dB ↑ (GT) | back-proj. PSNR-Y dB ↑ (real) | warp error ↓ (real) | hff (real) | MUSIQ ↑ (real) | s / 1280x960 frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ***Reference points*** | | | | | | | | |
| Lanczos | 0.0383 | 0.0486 | 44.25 | 57.29 | 0.73 | 0.024 | 32.7 | 0.013 |
| Swin2SR classical x2 | 0.0128 | 0.0251 | **48.30** | 63.80 | **0.76** | 0.038 | 36.6 | 1.85 |
| Wan2.1 VAE upscale2x (per frame) | 0.0354 | 0.0500 | 39.11 | 45.17 | 1.15 | 0.283 | 35.8 | 0.34 |
| ***Video models that use neighbouring frames*** | | | | | | | | |
| BasicVSR++ REDS (4x→Lanczos) | **0.0082** | **0.0175** | 47.93 | 64.35 | 0.78 | 0.066 | 36.3 | 1.08 |
| BasicVSR REDS (4x→Lanczos) | 0.0111 | 0.0197 | 47.52 | 64.82 | 0.80 | 0.067 | 36.6 | 0.37 |
| BasicVSR++ REDS (4x→Lanczos) after 1xDeH264 clean-up | 0.1686 | 0.1415 | 38.31 | 42.37 | 1.38 | 0.277 | 45.4 | 1.36 |
| EDVR-L (4x→Lanczos) | 0.0104 | 0.0203 | 47.40 | 64.03 | 0.82 | 0.059 | 36.7 | 1.51 |
| VRT REDS (4x→Lanczos) | 0.0091 | 0.0184 | 48.11 | **65.15** | 0.79 | 0.060 | 36.5 | 7.67 |
| ***Generative models, then the low-band swap*** | | | | | | | | |
| SeedVR2 3B | 0.1335 | 0.1379 | 34.88 | 38.44 | 1.70 | 0.206 | 47.0 | 1.39 |
| SeedVR2 3B → low band from Lanczos (wl1) | 0.0256 | 0.0415 | 41.87 | 51.70 | 1.03 | 0.218 | 37.7 | 1.41 |
| SeedVR2 3B → low band from BasicVSR++ REDS (4x→Lanczos) (wl1) | 0.0240 | 0.0422 | 42.61 | 52.76 | 1.04 | 0.219 | 38.8 | 2.48 |
| Real-ESRGAN x2plus | 0.0763 | 0.0980 | 38.63 | 42.56 | 1.06 | 0.243 | 41.6 | 0.13 |
| Real-ESRGAN x2plus → low band from Lanczos (wl1) | 0.0231 | 0.0329 | 43.56 | 53.41 | 0.95 | 0.248 | 34.6 | 0.14 |
| Real-ESRGAN x2plus → low band from BasicVSR++ REDS (4x→Lanczos) (wl1) | 0.0174 | 0.0296 | 44.60 | 54.69 | 0.96 | 0.250 | 36.2 | 1.22 |
| Kandinsky 6.0 VSR 2.0 | 0.1295 | 0.1259 | 31.25 | 33.55 | 1.09 | 0.287 | 49.7 | 6.79 |
| Kandinsky 6.0 VSR 2.0 → low band from Lanczos (wl1) | 0.0358 | 0.0463 | 41.75 | 52.04 | 0.90 | 0.295 | 36.0 | 6.80 |
| SwiftVR (8-frame chunks) | 0.1038 | 0.1141 | 32.05 | 34.64 | 1.95 | 0.268 | 54.4 | 0.10 |
| SwiftVR (8-frame chunks) → low band from Lanczos (wl1) | 0.0321 | 0.0535 | 40.93 | 51.18 | 0.96 | 0.273 | 43.3 | 0.11 |
| InfVSR | 0.1624 | 0.1415 | 29.90 | 30.96 | 2.13 | 0.250 | **59.3** | 1.97 |
| InfVSR → low band from Lanczos (wl1) | 0.0490 | 0.0623 | 41.20 | 50.75 | 1.16 | 0.253 | 46.0 | 1.98 |
| FlashVSR+ Base | 0.2097 | 0.1757 | 29.20 | 32.59 | 2.06 | 0.315 | 58.1 | 0.97 |
| FlashVSR+ Base → low band from Lanczos (wl1) | 0.0792 | 0.1046 | 39.56 | 49.07 | 1.11 | 0.312 | 44.3 | 0.98 |
| DOVE | 0.0927 | 0.0986 | 34.63 | 36.10 | 1.20 | 0.172 | 48.4 | 4.00 |
| DOVE → low band from Lanczos (wl1) | 0.0279 | 0.0403 | 43.01 | 52.48 | 0.88 | 0.178 | 39.2 | 4.01 |
| SparkVSR (no keyframe) | 0.1015 | 0.1139 | 34.61 | 36.65 | 1.26 | 0.236 | 48.2 | 3.90 |
| SparkVSR (no keyframe) → low band from Lanczos (wl1) | 0.0266 | 0.0549 | 42.21 | 52.40 | 0.95 | 0.229 | 39.0 | 3.91 |
<!-- /improvements -->

Faces of the same steps, against ground truth: [improvements_faces_sr2x_ref.jpg](results/figures/improvements_faces_sr2x_ref.jpg)
· on the real video: [improvements_faces_sr2x_native.jpg](results/figures/improvements_faces_sr2x_native.jpg)

![faces, faithful models and the low-band swap](results/figures/improvements_faces_sr2x_ref.jpg)

## Leaderboards

Generated by [`bench/compare.py`](bench/compare.py) from the per-output metrics (mean over the four clips; every
model's default method; best value per column in bold). All methods, including each model's variants and controls,
are in [`results/`](results/). Speed is GPU wall time per output frame on an RTX 4090 Laptop GPU (16 GB), all phases
included (the classical baselines run on the CPU).

**640x480 → 1280x960, the real video** (no ground truth; sorted by back-projection consistency, how well the output
agrees with its own input once downscaled again):

<!-- leaderboard experiment=sr2x_native methods=defaults -->
| model | method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | s / frame | peak VRAM GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VRT | VRT REDS (4x→Lanczos) | **65.15** | **0.06** | 0.79 | 0.060 | 6.75 | 36.5 | 0.196 | 7.67 | 8.5 |
| BasicVSR | BasicVSR REDS (4x→Lanczos) | 64.82 | 0.06 | 0.80 | 0.067 | 6.61 | 36.6 | 0.203 | 0.37 | 8.3 |
| BasicVSR++ | BasicVSR++ REDS (4x→Lanczos) | 64.35 | 0.07 | 0.78 | 0.066 | 6.62 | 36.3 | 0.199 | 1.08 | 4.5 |
| EDVR | EDVR-L (4x→Lanczos) | 64.03 | 0.07 | 0.82 | 0.059 | 6.72 | 36.7 | 0.199 | 1.51 | 5.5 |
| Classical | Lanczos | 57.29 | 0.11 | 0.73 | 0.024 | 7.76 | 32.7 | 0.208 | 0.013 | – |
| Swin2SR | Swin2SR real-world x4 (→Lanczos) | 45.93 | 0.88 | **0.67** | 0.041 | 8.16 | 44.7 | 0.254 | 2.01 | 3.5 |
| Wan2.1 VAE upscale2x | Wan2.1 VAE upscale2x (per frame) | 45.17 | 0.81 | 1.15 | 0.283 | 6.41 | 35.8 | 0.176 | 0.34 | 8.7 |
| ATD (4xRealWebPhoto) | ATD 4x RealWebPhoto (→Lanczos) | 44.16 | 1.13 | 0.96 | 0.220 | 6.85 | 43.9 | 0.323 | 5.77 | 7.9 |
| Real-ESRGAN | Real-ESRGAN x2plus | 42.56 | 1.13 | 1.06 | 0.243 | 6.71 | 41.6 | 0.204 | 0.13 | 0.6 |
| Steppe-Wan2.1 | Steppe 200M 1-step | 40.88 | 0.94 | 1.37 | 0.187 | 7.18 | 38.0 | 0.192 | 0.88 | – |
| SPAN (2xNomosUni) | SPAN 2x NomosUni (multi-JPEG) | 40.74 | 1.23 | 1.00 | 0.555 | 8.35 | 36.9 | 0.227 | 0.023 | 0.6 |
| SD x2 latent upscaler | SD x2 latent upscaler | 38.93 | 1.45 | 1.77 | 0.371 | 7.02 | 34.1 | 0.209 | 1.64 | 4.1 |
| SeedVR2 | SeedVR2 3B | 38.44 | 1.40 | 1.70 | 0.206 | 6.39 | 47.0 | 0.201 | 1.39 | 9.6 |
| RealBasicVSR | RealBasicVSR (4x→Lanczos) | 38.40 | 1.61 | 1.74 | 0.359 | **4.59** | **61.0** | **0.409** | 0.41 | 8.3 |
| LTX-Video spatial upscaler | LTX-Video spatial upscaler | 37.62 | 1.24 | 1.01 | 0.062 | 8.48 | 29.4 | 0.244 | 0.18 | 8.9 |
| SparkVSR | SparkVSR (no keyframe) | 36.65 | 1.58 | 1.26 | 0.236 | 7.15 | 48.2 | 0.237 | 3.90 | 13.7 |
| DOVE | DOVE | 36.10 | 1.74 | 1.20 | 0.172 | 6.94 | 48.4 | 0.255 | 4.00 | 13.7 |
| SwiftVR | SwiftVR (8-frame chunks) | 34.64 | 2.01 | 1.95 | 0.268 | 6.05 | 54.4 | 0.306 | 0.10 | 12.8 |
| Kandinsky 6.0 VSR 2.0 | Kandinsky 6.0 VSR 2.0 | 33.55 | 2.01 | 1.09 | 0.287 | 6.74 | 49.7 | 0.252 | 6.79 | 11.0 |
| FlashVSR+ | FlashVSR+ Base | 32.59 | 3.28 | 2.06 | 0.315 | 4.92 | 58.1 | 0.402 | 0.97 | 7.7 |
| InfVSR | InfVSR | 30.96 | 3.03 | 2.13 | 0.250 | 4.64 | 59.3 | 0.355 | 1.97 | 9.8 |
<!-- /leaderboard -->

**320x240 → 640x480 against the original frames** (sorted by LPIPS). This input is a bicubic downscale, so models
trained on bicubic pairs (Swin2SR classical) are favoured here:

<!-- leaderboard experiment=sr2x_ref methods=defaults -->
| model | method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ | CLIP-IQA ↑ | s / frame |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BasicVSR++ | BasicVSR++ REDS (4x→Lanczos) | 47.93 | 0.9956 | **0.0082** | **0.0175** | 0.39 | 0.76 | 47.9 | 0.252 | 0.10 |
| VRT | VRT REDS (4x→Lanczos) | **48.11** | **0.9956** | 0.0091 | 0.0184 | **0.38** | 0.76 | 48.1 | 0.256 | 2.19 |
| EDVR | EDVR-L (4x→Lanczos) | 47.40 | 0.9943 | 0.0104 | 0.0203 | 0.40 | 0.81 | 48.0 | 0.257 | 0.33 |
| BasicVSR | BasicVSR REDS (4x→Lanczos) | 47.52 | 0.9947 | 0.0111 | 0.0197 | 0.40 | 0.77 | 47.8 | 0.255 | 0.075 |
| Stream-DiffVSR | Stream-DiffVSR (4x→Lanczos) | 43.87 | 0.9884 | 0.0271 | 0.0560 | 1.13 | 1.34 | 47.4 | 0.198 | 1.86 |
| Wan2.1 VAE upscale2x | Wan2.1 VAE upscale2x (per frame) | 39.11 | 0.9744 | 0.0354 | 0.0500 | 1.25 | 1.25 | 46.1 | 0.238 | 0.20 |
| Classical | Lanczos | 44.25 | 0.9918 | 0.0383 | 0.0486 | 0.44 | **0.71** | 40.6 | 0.262 | 0.003 |
| Steppe-Wan2.1 | Steppe 200M 1-step | 36.08 | 0.9629 | 0.0441 | 0.0663 | 1.39 | 1.52 | 48.1 | 0.260 | 0.18 |
| SPAN (2xNomosUni) | SPAN 2x NomosUni (multi-JPEG) | 38.81 | 0.9827 | 0.0483 | 0.0882 | 1.56 | 1.04 | 48.3 | 0.290 | 0.011 |
| Swin2SR | Swin2SR real-world x4 (→Lanczos) | 42.39 | 0.9872 | 0.0691 | 0.0979 | 1.07 | 0.73 | 56.9 | 0.268 | 0.47 |
| ATD (4xRealWebPhoto) | ATD 4x RealWebPhoto (→Lanczos) | 39.47 | 0.9808 | 0.0750 | 0.1118 | 1.49 | 1.01 | 58.5 | 0.451 | 1.35 |
| Real-ESRGAN | Real-ESRGAN x2plus | 38.63 | 0.9737 | 0.0763 | 0.0980 | 1.39 | 1.18 | 53.8 | 0.228 | 0.031 |
| SD x2 latent upscaler | SD x2 latent upscaler | 33.72 | 0.9338 | 0.0878 | 0.1046 | 1.98 | 2.06 | 44.7 | 0.257 | 0.92 |
| DOVE | DOVE | 34.63 | 0.9571 | 0.0927 | 0.0986 | 1.83 | 1.24 | 57.5 | 0.344 | 0.80 |
| SparkVSR | SparkVSR (no keyframe) | 34.61 | 0.9492 | 0.1015 | 0.1139 | 1.84 | 1.37 | 57.2 | 0.330 | 0.73 |
| LTX-Video spatial upscaler | LTX-Video spatial upscaler | 34.54 | 0.9547 | 0.1034 | 0.1365 | 1.54 | 0.95 | 37.4 | 0.247 | 0.065 |
| SwiftVR | SwiftVR (8-frame chunks) | 32.05 | 0.9286 | 0.1038 | 0.1141 | 2.33 | 2.43 | 61.5 | 0.372 | 0.021 |
| Kandinsky 6.0 VSR 2.0 | Kandinsky 6.0 VSR 2.0 | 31.25 | 0.9234 | 0.1295 | 0.1259 | 2.45 | 1.22 | 55.0 | 0.289 | 0.76 |
| SeedVR2 | SeedVR2 3B | 34.88 | 0.9444 | 0.1335 | 0.1379 | 2.00 | 1.80 | 56.3 | 0.317 | 0.37 |
| InfVSR | InfVSR | 29.90 | 0.9164 | 0.1624 | 0.1415 | 3.24 | 1.97 | 63.5 | 0.421 | 1.63 |
| RealBasicVSR | RealBasicVSR (4x→Lanczos) | 36.26 | 0.9438 | 0.1725 | 0.1643 | 1.97 | 1.56 | 66.7 | **0.557** | 0.082 |
| FlashVSR+ | FlashVSR+ Base | 29.20 | 0.8582 | 0.2097 | 0.1757 | 4.02 | 2.57 | 65.0 | 0.429 | 0.13 |
| STAR | STAR (light degradation) | 25.56 | 0.7385 | 0.3627 | 0.2332 | 4.20 | 4.32 | **67.6** | 0.506 | 20.83 |
<!-- /leaderboard -->

**12.5 → 25 fps against the dropped frames** (frame interpolation; metrics on the new frames):

<!-- leaderboard experiment=vfi2x_ref -->
| model | method | PSNR-Y dB ↑ (new frames) | SSIM-Y ↑ (new frames) | LPIPS ↓ (new frames) | warp error ↓ | s / frame |
|---|---|---:|---:|---:|---:|---:|
| Frame interpolation | FILM | 38.64 | **0.9868** | **0.0135** | 0.78 | 0.039 |
| Frame interpolation | RIFE 4.26 | **38.70** | 0.9866 | 0.0140 | **0.78** | 0.004 |
| Steppe-Wan2.1 | Steppe 200M 1-step | 36.98 | 0.9785 | 0.0260 | 1.20 | 0.19 |
| Classical | ffmpeg minterpolate (MCI) | 37.14 | 0.9817 | 0.0265 | 1.01 | 0.048 |
| Steppe-Wan2.1 | Steppe 20M 1-step | 36.75 | 0.9769 | 0.0295 | 1.24 | 0.18 |
| Classical | Frame repeat | 29.75 | 0.9274 | 0.0466 | 3.19 | 0.000 |
| Classical | Linear blend | 32.57 | 0.9417 | 0.0560 | 2.37 | 0.001 |
<!-- /leaderboard -->

![faces of every model](results/figures/faces_sr2x_native.jpg)

More overview figures: [faces vs ground truth](results/figures/faces_sr2x_ref.jpg) ·
[fidelity vs perception](results/figures/chart_fidelity_vs_perception.png) ·
[temporal stability](results/figures/chart_warp_error.png) · [speed](results/figures/chart_speed.png) · crops
[wide](results/figures/crops_sr2x_native_wide.jpg) · [spin](results/figures/crops_sr2x_native_spin.jpg) ·
[pan](results/figures/crops_sr2x_native_pan.jpg) · [closeup](results/figures/crops_sr2x_native_closeup.jpg)

## Protocol

Every model is run on four 49-frame clips (`wide`, `spin`, `pan`, `closeup`; see [`bench/clips.json`](bench/clips.json)):

| experiment | input → output | reference | what it answers |
|---|---|---|---|
| `sr2x_native` | 640x480 → 1280x960 | none | the real use case: what does the model do to this video? Scored with back-projection consistency, sharpness (hff), temporal stability and no-reference IQA (NIQE, MUSIQ, CLIP-IQA). |
| `sr2x_ref` | 320x240 (bicubic-downscaled) → 640x480 | original frames | fidelity: PSNR-Y, SSIM-Y, LPIPS, DISTS, ΔE00 against the frames the input came from |
| `vfi2x_ref` | 12.5 fps (every 2nd frame) → 25 fps | dropped frames | frame interpolation, for models that do it |
| `st2x_native` | 640x480 @ 25 fps → 1280x960 @ 50 fps | none | combined space + time demo (one clip) |

Classical baselines (bicubic, Lanczos, frame repeat, linear blend, ffmpeg `minterpolate`) are produced by the
harness and appear in every model's tables.

## Running

Works on Linux, Windows and macOS. Requires [`uv`](https://docs.astral.sh/uv/) and FFmpeg (`ffmpeg` and `ffprobe`
on `PATH`). Bulky intermediate frames go to `work/` (git-ignored: ~10 GB for every Steppe run, ~25 GB for all
models), and each model's downloads to its own git-ignored `models/<model>/.cache/` (up to ~19 GB, ~80 GB in all; each `.venv` adds 4-6 GB).

| | install |
|---|---|
| Windows (PowerShell) | `winget install astral-sh.uv` and `winget install Gyan.FFmpeg`, then open a new terminal |
| macOS | `brew install uv ffmpeg` |
| Debian / Ubuntu | `curl -LsSf https://astral.sh/uv/install.sh \| sh` and `sudo apt install ffmpeg` |

The same commands work in bash and PowerShell, run from the repository root:

```bash
cd bench
uv sync
uv run python prepare.py          # cut the clips, build inputs + ground truth into work/inputs
uv run python baselines.py        # bicubic / Lanczos / repeat / blend / minterpolate
cd ../models/steppe-wan2.1
uv sync                           # CPU build of torch (the one the report card was made with)
uv run python run_all.py          # all Steppe runs; `uv run python run_all.py native ref` runs single stages
cd ../../bench
uv run python evaluate.py         # metrics -> models/*/results/
uv run python figures.py --group steppe-wan2.1 --default steppe-200M-1step   # crops, charts, videos
uv run python tables.py ../models/steppe-wan2.1/README.md                    # refresh the report card tables
```

**NVIDIA GPU (Linux or Windows):** the Steppe environment also has a CUDA 12.8 build of torch. Sync it once, then
use `--no-sync` so `uv run` does not switch back to the CPU build:

```bash
cd models/steppe-wan2.1
uv sync --no-group cpu --group cu128
uv run --no-sync python run_all.py            # --device auto picks CUDA; ~19 min on an RTX 4090 Laptop GPU
cd ../../bench
uv run python evaluate.py --run cuda          # tables -> models/*/results/cuda/, next to the report's CPU run
```

On CUDA the 1280x960 decodes use 3x3 tiles (~7 GB of VRAM) instead of the CPU's 2x2 (`--tile-grid`), and the
640x480 decodes, untiled, peak at ~9.4 GB allocated (~12 GB reserved by PyTorch), so a 16 GB card is comfortable.
On Windows, running out of VRAM does not fail: the driver silently spills into system memory and the run gets
several times slower, which shows up as outliers in the `*_seconds` and `*_peak_vram_gb` fields of the sidecars.

The runner picks the VAE precision itself (`--vae-dtype auto`): bfloat16 on CUDA, and on the CPU only when it has
native bf16 kernels (AVX-512 BF16 / AMX). Otherwise it uses float32, which is faster there than emulated bf16. The
report card shows the two give the same quality. Runs that already have an output are skipped, so an interrupted
`run_all.py` resumes where it stopped. Every output's JSON sidecar records the OS, device, GPU and precision.
Re-running `evaluate.py` and `tables.py` on your own outputs rewrites the numbers in `models/*/results/` and in the
report card tables; `evaluate.py --run <name>` writes to `models/*/results/<name>/` instead and leaves the report's
numbers alone. The report's prose was written for the CPU run described in its header; §9 of the Steppe report card
compares it with a GPU run.

### The other models (GPU)

Every other model folder runs the same way. Their environments install the CUDA 12.8 build of torch on Linux and
Windows (the PyPI build on macOS); they were run on an NVIDIA RTX 4090 Laptop GPU (16 GB) under Windows 11. Each
runner downloads its pinned weights (and, where the model has no pip package, clones its code at a pinned commit)
into the model folder's git-ignored `.cache/`:

```bash
cd models/<model>
uv sync
uv run python run.py              # sr2x_native + sr2x_ref (frame-interpolation: vfi2x_ref), all clips
cd ../../bench
uv run python evaluate.py --groups <model>
uv run python figures.py --group <model> --default <method>
uv run python tables.py ../models/<model>/README.md
uv run python compare.py          # cross-model leaderboards + overview figures -> results/, tables in this README
```

`models/shared/benchio.py` is the small I/O and timing helper the runners share, and `models/shared/mmagic_shim.py`
loads the BasicVSR / BasicVSR++ / RealBasicVSR / EDVR networks from mmagic's own source files without mmcv (neither is
a model). [`models/postprocess`](models/postprocess/run.py) is the low-band swap experiment: it rewrites other models'
outputs (`--sources group/method`, optional `--base group/method`), so run those models first. Sizes of the downloads
and per-model specifics (padding, tiling, offloading) are in each report card. STAR and Stream-DiffVSR run only on
`sr2x_ref`: at 1280x960 output they do not fit 16 GB (see their cards).

## Adding a model

1. `models/<name>/` with its own `pyproject.toml` (pin versions and model revisions) and a runner that reads
   `work/inputs/<experiment>/<clip>/input.npy` + `meta.json` and writes
   `work/outputs/<name>/<experiment>/<clip>/<method>.npy` (same `[T, H, W, 3] uint8` layout, `target_size` /
   `target_frames` from `meta.json`) plus a `<method>.json` sidecar with `seconds_total` and phase timings.
2. `bench/evaluate.py` picks the outputs up automatically and writes `models/<name>/results/<experiment>.csv|json`.
3. Write `models/<name>/README.md` as the report card, add a row to the table above and the model to `MODELS` in
   `bench/compare.py` (its default method first).
