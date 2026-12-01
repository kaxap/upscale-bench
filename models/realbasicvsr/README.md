# Report card: RealBasicVSR (Chan et al., CVPR 2022)

> "Investigating Tradeoffs in Real-World Video Super-Resolution": a BasicVSR recurrent network (bidirectional
> propagation, SPyNet flow) behind an image pre-cleaning module that runs up to three times until its correction is
> small. Trained on REDS with real-world degradations (blur, noise, JPEG and video compression) and perceptual + GAN
> losses. The video counterpart of Real-ESRGAN.

| | |
|---|---|
| model | official mmediting checkpoints (download.openmmlab.com): `realbasicvsr_c64b20_1x30x8_lr5e-5_150k_reds_20211104-52f77c2c.pth` (the released GAN model), `realbasicvsr_wogan_c64b20_2x30x8_lr1e-4_300k_reds_20211027-0e2ff207.pth` (same network, pixel loss only) · Apache-2.0 · [paper](https://arxiv.org/abs/2111.12704) |
| code | mmagic's own `real_basicvsr_net.py` / `basicvsr_net.py` at commit `0a560bb`, loaded without mmagic/mmcv through [`models/shared/mmagic_shim.py`](../shared/mmagic_shim.py); `weights_only=True`, `strict=True` |
| methods | `realbasicvsr` (default) · `realbasicvsr-wogan`. Test setting as in mmagic (`dynamic_refine_thres` 5); 4x, then Lanczos down to the 2x target; float32; all 49 frames of a clip are one sequence. Cleaning frame by frame and SPyNet 8 pairs at a time (both same results, less memory) |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128 |
| date | 2026-12-01 |

## Verdict

**The no-reference metrics' favourite and an oil painting.** The GAN model removes every trace of compression and
earns the best MUSIQ on the real video of the whole bench (61.0 vs 32.7 for Lanczos) and a NIQE of 4.6, but it gets there by
flattening skin, costumes and backdrop into smooth patches with hard outlines. The faces are distorted: in `spin` the
soloist's face becomes a mask with a dark blot for an eye, in `closeup` the mouth stretches into a grin. It flickers
(warp error 1.74 vs 0.70 for the input), shifts colour (ΔE00 1.6) and loses badly against ground truth (LPIPS 0.17
vs 0.038). The pixel-loss model is the opposite trade: very stable (warp error 0.67, lower than the input) but blurred
and still painterly. Both are fast: 0.41 s per 1280x960 frame.

| question | answer on this video |
|---|---|
| Sharper / nicer than Lanczos at 1280x960? | **Cleaner, not more detailed**: MUSIQ 61.0 (the best on the real video), NIQE 4.6; hff 0.36 |
| Faithful to the input? | **No**: back-projection 38.4 dB vs 57.3 dB, colour shift ΔE00 1.6 |
| Against ground truth (320x240 → 640x480)? | **Loses badly**: PSNR-Y 36.3 vs 44.3 dB, LPIPS 0.17 vs 0.038 |
| Faces | Distorted: mask-like in `spin`, a stretched mouth in `closeup` |
| Temporal stability | GAN: warp error 1.74 vs 0.70 for the input; without GAN: 0.67 |
| Cost | 0.41 s / 1280x960 frame (2560x1920 computed), 8.3 GB VRAM |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,realbasicvsr,realbasicvsr-wogan metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | **57.29** | **0.11** | 0.73 | 0.024 | 7.76 | 32.7 | 0.208 | 0.01 (CPU) |
| RealBasicVSR (4x→Lanczos) | 38.40 | 1.61 | 1.74 | 0.359 | **4.59** | **61.0** | **0.409** | 0.41 |
| RealBasicVSR w/o GAN (4x→Lanczos) | 38.36 | 1.68 | **0.67** | 0.053 | 7.53 | 52.2 | 0.285 | 0.42 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,realbasicvsr,realbasicvsr-wogan metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0486** | **0.44** | 0.71 | 40.6 |
| RealBasicVSR (4x→Lanczos) | 36.26 | 0.9438 | 0.1725 | 0.1643 | 1.97 | 1.56 | **66.7** |
| RealBasicVSR w/o GAN (4x→Lanczos) | 36.96 | 0.9745 | 0.1083 | 0.1110 | 1.92 | 0.70 | 61.7 |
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
cd models/realbasicvsr
uv sync
uv run python run.py              # both models, sr2x_native + sr2x_ref, all clips (~3 min)
cd ../../bench
uv run python evaluate.py --groups realbasicvsr
uv run python figures.py --group realbasicvsr --default realbasicvsr
uv run python tables.py ../models/realbasicvsr/README.md
```
