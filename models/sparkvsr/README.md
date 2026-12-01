# Report card: SparkVSR (Yu et al., ECCV 2026)

> "Interactive Video Super-Resolution via Sparse Keyframe Propagation" (Texas A&M and YouTube): the image-to-video
> variant of CogVideoX1.5-5B, trained like DOVE in two stages to restore a bilinearly upscaled video in one
> transformer step, optionally conditioned on a few high-resolution keyframes whose detail it propagates through the
> clip. Without keyframes (`no_ref`) it is a blind one-step video upscaler; the authors recommend a keyframe made by a
> strong image upscaler (PiSA-SR or nano-banana-pro).

| | |
|---|---|
| model | [JiongzeYu/SparkVSR](https://huggingface.co/JiongzeYu/SparkVSR) @ `ec23be7` (stage-2; transformer 5B, T5, stock CogVideoX1.5 VAE; 42 GB) · Apache-2.0 · [paper](https://arxiv.org/abs/2603.16864) |
| code | the authors' `process_video_ref_i2v` from `sparkvsr_inference_script.py` at commit `a082284`, downloaded at run time (unused imports `decord` and `pyiqa` stubbed); empty-prompt T5 embedding computed once as the script does |
| methods | `sparkvsr`: no keyframe (`no_ref`) · `sparkvsr-ref-basicvsrpp-reds4`: frame 0 of BasicVSR++'s output as the one keyframe (index 0, as the authors advise for ~48-frame clips) - a faithful keyframe instead of a generative one. Both bf16, upscale 2, sr_noise_step 399, ref guidance 1.0, seed 42 per clip, VAE slicing and tiling (`--is_vae_st`), all 49 frames in one pass |
| fitting a 16 GB card | as for DOVE: the VAE stays on the GPU and the transformer moves there only for its forward pass; the pipeline is made to report the GPU as its device (the script sends the video to `pipe.device`, which diffusers takes from an unordered set of modules) |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128, diffusers 0.35.2 |
| date | 2026-12-01 |

## Verdict

**DOVE's sibling, with the same strengths and faults.** Without a keyframe SparkVSR gives clean frames (MUSIQ 48.2 vs
32.7 for Lanczos) and moderate flicker for a diffusion model (warp error 1.26), but redraws the faces: in `closeup`
the soloist's eyes close, earrings appear and the tiara sparkles. It disagrees with its input (back-projection 36.7 dB
vs 57.3), brightens the image (ΔE00 1.6) and loses clearly against ground truth (LPIPS 0.10 vs 0.038), where, like
DOVE, the faces from the 320x240 input come out distorted. A faithful keyframe does not pull it towards the input:
given BasicVSR++'s first frame, the output turns grainy and over-sharpened (hff 0.34), flickers more (warp error 1.64)
and is less faithful against ground truth (LPIPS 0.14 vs 0.10), with a more mask-like face in `closeup`. About 3.9 s
per 1280x960 frame on this card (4.6 s with the keyframe).

| question | answer on this video |
|---|---|
| Sharper / nicer than Lanczos at 1280x960? | **Cleaner**: MUSIQ 48.2 vs 32.7, hff 0.24 vs 0.02 (NIQE 7.1 vs 7.8) |
| Faithful to the input? | **No**: back-projection 36.7 dB vs 57.3 dB, colour shift ΔE00 1.6 |
| Against ground truth (320x240 → 640x480)? | **Loses clearly**: PSNR-Y 34.6 vs 44.3 dB, LPIPS 0.10 vs 0.038 |
| Faces | Re-drawn: closed eyes, invented earrings |
| Temporal stability | Warp error 1.26 vs 0.70 for the input |
| Cost | 3.9 s / 1280x960 frame, 13.7 GB VRAM peak |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,sparkvsr,sparkvsr-ref-basicvsrpp-reds4 metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | **57.29** | **0.11** | **0.73** | 0.024 | 7.76 | 32.7 | 0.208 | 0.01 (CPU) |
| SparkVSR (no keyframe) | 36.65 | 1.58 | 1.26 | 0.236 | 7.15 | **48.2** | 0.237 | 3.90 |
| SparkVSR, BasicVSR++ keyframe | 36.28 | 1.67 | 1.64 | 0.340 | **5.74** | 45.2 | **0.254** | 4.62 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,sparkvsr,sparkvsr-ref-basicvsrpp-reds4 metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0486** | **0.44** | 0.71 | 40.6 |
| SparkVSR (no keyframe) | 34.61 | 0.9492 | 0.1015 | 0.1139 | 1.84 | 1.37 | 57.2 |
| SparkVSR, BasicVSR++ keyframe | 33.36 | 0.9265 | 0.1418 | 0.1287 | 2.02 | 1.54 | **57.6** |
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
cd models/sparkvsr
uv sync
uv run python run.py                                      # no keyframe, sr2x_native + sr2x_ref (~20 min + 42 GB)
uv run python run.py --ref-from basicvsrpp/basicvsrpp-reds4   # keyframe 0 from BasicVSR++ (run that model first)
cd ../../bench
uv run python evaluate.py --groups sparkvsr
uv run python figures.py --group sparkvsr --default sparkvsr
uv run python tables.py ../models/sparkvsr/README.md
```
