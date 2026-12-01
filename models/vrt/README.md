# Report card: VRT (Liang et al., IEEE TIP 2024)

> "VRT: A Video Restoration Transformer": a multi-scale video transformer with temporal mutual self-attention between
> neighbouring frame clips and parallel warping (optical-flow-guided deformable alignment). Trained per task; here the
> two 4x video super-resolution models: bicubic downsampling of REDS (`reds`) and Gaussian blur + downsampling of
> Vimeo-90K (`vimeo-bd`). Pixel loss, no GAN.

| | |
|---|---|
| model | the authors' release [v0.0](https://github.com/JingyunLiang/VRT/releases/tag/v0.0): `001_VRT_videosr_bi_REDS_6frames.pth`, `004_VRT_videosr_bd_Vimeo_7frames.pth` (sha256 pinned in `run.py`) · CC BY-NC 4.0 · [paper](https://arxiv.org/abs/2201.12288) |
| code | the authors' `network_vrt.py` at commit `ed9498a`, downloaded at run time (its deformable convolution already uses `torchvision.ops.deform_conv2d`; on Python 3.12 its `distutils.LooseVersion` import is replaced by `packaging.version`); constructor arguments from `main_test_vrt.py`; `weights_only=True`, `strict=True` |
| methods | `vrt-reds` (default) · `vrt-vimeo-bd`. Inference as in `main_test_vrt.py`: clips of frames cut into 128x128 px patches (20 px overlap), stitched as the script does; 4x, then Lanczos down to the 2x target; float32 |
| fitting a 16 GB card | clips of 16 frames (2 overlapping, averaged) instead of the script's default 40: with 40-frame clips one patch needs more than the card has, and on Windows 7 GB spilled into shared system memory and the GPU stalled |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128 |
| date | 2026-12-01 |

## Verdict

**As faithful as BasicVSR++ and 7x slower.** VRT recovers detail from neighbouring frames like BasicVSR++ and EDVR.
Its REDS model is the most consistent with the real video's own frames of any method in the bench (back-projection
65.2 dB vs 57.3 for Lanczos) and, against ground truth, second only to BasicVSR++ on the perceptual metrics (LPIPS
0.009 vs 0.008; Lanczos 0.038) with a slightly higher PSNR-Y (48.1 vs 47.9 dB). It sharpens moderately (hff 0.060 vs
0.024) and is as stable as BasicVSR++ (warp error 0.79). The faces stay the same people, and, as with the other
bicubic-trained video models, the source's compression blocks get a little sharper too. The blur-trained Vimeo BD
model sharpens harder and amplifies those blocks more. At 7.7 s per 1280x960 frame, in 128x128 patches, VRT costs far
more than BasicVSR++ for no visible gain.

| question | answer on this video |
|---|---|
| Sharper than Lanczos at 1280x960? | **Yes, moderately**: hff 0.060 vs 0.024; NIQE 6.8 vs 7.8, MUSIQ 36.5 vs 32.7 |
| Faithful to the input? | **Yes, the most of all methods**: back-projection 65.2 dB vs 57.3 dB, ΔE00 0.06 |
| Against ground truth (320x240 → 640x480)? | **Wins clearly**: PSNR-Y 48.1 vs 44.3 dB, LPIPS 0.009 vs 0.038 |
| Faces | The same faces, sharper, with slightly emphasised compression blocks |
| Temporal stability | Warp error 0.79 vs 0.70 for the input |
| Cost | 7.7 s / 1280x960 frame (2560x1920 computed in 128x128 patches), 8.5 GB VRAM |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,vrt-reds,vrt-vimeo-bd metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | 57.29 | 0.11 | **0.73** | 0.024 | 7.76 | 32.7 | **0.208** | 0.01 (CPU) |
| VRT REDS (4x→Lanczos) | **65.15** | **0.06** | 0.79 | 0.060 | 6.75 | 36.5 | 0.196 | 7.67 |
| VRT Vimeo BD (4x→Lanczos) | 56.04 | 0.14 | 0.81 | 0.064 | **6.39** | **38.7** | 0.204 | 8.18 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,vrt-reds,vrt-vimeo-bd metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | 44.25 | 0.9918 | 0.0383 | 0.0486 | 0.44 | 0.71 | 40.6 |
| VRT REDS (4x→Lanczos) | **48.11** | **0.9956** | **0.0091** | **0.0184** | **0.38** | 0.76 | 48.1 |
| VRT Vimeo BD (4x→Lanczos) | 45.64 | 0.9943 | 0.0153 | 0.0221 | 0.43 | 0.78 | **51.0** |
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
cd models/vrt
uv sync
uv run python run.py              # both models, sr2x_native + sr2x_ref, all clips (~65 min)
cd ../../bench
uv run python evaluate.py --groups vrt
uv run python figures.py --group vrt --default vrt-reds
uv run python tables.py ../models/vrt/README.md
```
