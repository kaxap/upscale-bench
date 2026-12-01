# Report card: EDVR (Wang et al., CVPR-W 2019)

> A sliding-window video super-resolution network, winner of the NTIRE 2019 video restoration challenges. Every output
> frame is made from five input frames: their features are aligned to the centre frame at three scales by pyramid,
> cascading and deformable convolutions (PCD) and fused with temporal and spatial attention (TSA). Trained for 4x on
> REDS with bicubic downsampling and a pixel (Charbonnier) loss.

| | |
|---|---|
| model | official mmediting checkpoint (download.openmmlab.com): `edvrl_c128b40_8x8_lr2e-4_600k_reds4_20220104-4509865f.pth`, EDVR-L with TSA (20.6M parameters; sha256 prefix checked against the file name) · Apache-2.0 · [paper](https://arxiv.org/abs/1905.02716) |
| code | mmagic's own `edvr_net.py` at commit `0a560bb`, loaded without mmagic/mmcv through [`models/shared/mmagic_shim.py`](../shared/mmagic_shim.py) (deformable convolution: `torchvision.ops.deform_conv2d`); `weights_only=True`, `strict=True` |
| method | `edvr-l`: 5-frame window; at the clip's first and last two frames the missing neighbours are mirrored as mmagic's REDS4 test pipeline does (`reflection_circle`); 4x, then Lanczos down to the 2x target; float32 |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128 |
| date | 2026-12-01 |

## Verdict

**Almost as good as BasicVSR++, from 2019.** Like BasicVSR++, EDVR recovers detail from neighbouring frames instead of
inventing it, and it beats Lanczos on every full-reference metric against ground truth (PSNR-Y 47.4 vs 44.3 dB, LPIPS
0.010 vs 0.038; behind only BasicVSR++, 0.008, and VRT, 0.009). On the real video its output agrees with its input better than
Lanczos (back-projection 64.0 dB vs 57.3), it is sharper (hff 0.059 vs 0.024) and nearly as stable (warp error 0.82
vs 0.73). The faces stay the same people; like BasicVSR++ it also sharpens the source's compression blocks a little.
It sees only five frames at a time and is 1.4x slower than BasicVSR++ at this size (1.5 s vs 1.1 s per 1280x960
frame) for a slightly worse result. The same caveat applies: it is trained on bicubic downsampling, which
the synthetic test also uses.

| question | answer on this video |
|---|---|
| Sharper than Lanczos at 1280x960? | **Yes, moderately**: hff 0.059 vs 0.024; NIQE 6.7 vs 7.8, MUSIQ 36.7 vs 32.7 |
| Faithful to the input? | **Yes, more than Lanczos**: back-projection 64.0 dB vs 57.3 dB |
| Against ground truth (320x240 → 640x480)? | **Wins clearly** (behind BasicVSR++ and VRT): PSNR-Y 47.4 vs 44.3 dB, LPIPS 0.010 vs 0.038 |
| Faces | The same faces, sharper, with slightly emphasised compression blocks |
| Temporal stability | Warp error 0.82 vs 0.70 for the input |
| Cost | 1.5 s / 1280x960 frame (2560x1920 computed), < 6 GB VRAM |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,edvr-l metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | 57.29 | 0.11 | **0.73** | 0.024 | 7.76 | 32.7 | **0.208** | 0.01 (CPU) |
| EDVR-L (4x→Lanczos) | **64.03** | **0.07** | 0.82 | 0.059 | **6.72** | **36.7** | 0.199 | 1.51 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,edvr-l metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | 44.25 | 0.9918 | 0.0383 | 0.0486 | 0.44 | 0.71 | 40.6 |
| EDVR-L (4x→Lanczos) | **47.40** | **0.9943** | **0.0104** | **0.0203** | **0.40** | 0.81 | **48.0** |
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
cd models/edvr
uv sync
uv run python run.py              # sr2x_native + sr2x_ref, all clips (~6 min)
cd ../../bench
uv run python evaluate.py --groups edvr
uv run python figures.py --group edvr --default edvr-l
uv run python tables.py ../models/edvr/README.md
```
