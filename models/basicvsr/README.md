# Report card: BasicVSR (Chan et al., CVPR 2021)

> "BasicVSR: The Search for Essential Components in Video Super-Resolution and Beyond": a deliberately simple
> bidirectional recurrent network. Features are propagated backward and forward through the whole clip, aligned by
> warping with SPyNet optical flow, and upsampled. Trained for 4x on REDS with bicubic downsampling and a pixel loss.
> BasicVSR++ ([report card](../basicvsrpp/README.md)) is its successor.

| | |
|---|---|
| model | official mmediting checkpoint (download.openmmlab.com): `basicvsr_reds4_20120409-0e599677.pth` (6.3M parameters; sha256 prefix checked against the file name) · Apache-2.0 · [paper](https://arxiv.org/abs/2012.02181) |
| code | mmagic's own `basicvsr_net.py` at commit `0a560bb`, loaded without mmagic/mmcv through [`models/shared/mmagic_shim.py`](../shared/mmagic_shim.py); `weights_only=True`, `strict=True` |
| method | `basicvsr-reds4`: 4x, then Lanczos down to the 2x target; float32; all 49 frames of a clip are one sequence; SPyNet computes the 48 flows 8 pairs at a time (same flows, less memory) |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128 |
| date | 2026-12-01 |

## Verdict

**Nearly BasicVSR++'s quality at a third of the cost: the best value in the bench.** Like its successor, BasicVSR
recovers detail from neighbouring frames instead of inventing it. Against ground truth it beats Lanczos clearly
(PSNR-Y 47.5 vs 44.3 dB, LPIPS 0.011 vs 0.038; BasicVSR++ 0.008), its output agrees with the real video's own frames
better than Lanczos (back-projection 64.8 dB vs 57.3, on a par with BasicVSR++ and VRT), and it sharpens moderately
(hff 0.067 vs 0.024) with little flicker (warp error 0.80). The faces stay the same people; like the other
bicubic-trained video models it sharpens the source's compression blocks a little. 0.37 s per 1280x960 frame, 3x
faster than BasicVSR++.

| question | answer on this video |
|---|---|
| Sharper than Lanczos at 1280x960? | **Yes, moderately**: hff 0.067 vs 0.024; NIQE 6.6 vs 7.8, MUSIQ 36.6 vs 32.7 |
| Faithful to the input? | **Yes, more than Lanczos**: back-projection 64.8 dB vs 57.3 dB, ΔE00 0.06 |
| Against ground truth (320x240 → 640x480)? | **Wins clearly**: PSNR-Y 47.5 vs 44.3 dB, LPIPS 0.011 vs 0.038 |
| Faces | The same faces, sharper, with slightly emphasised compression blocks |
| Temporal stability | Warp error 0.80 vs 0.70 for the input |
| Cost | 0.37 s / 1280x960 frame (2560x1920 computed), 8.3 GB VRAM; 0.08 s / 640x480 frame |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,basicvsr-reds4 metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | 57.29 | 0.11 | **0.73** | 0.024 | 7.76 | 32.7 | **0.208** | 0.01 (CPU) |
| BasicVSR REDS (4x→Lanczos) | **64.82** | **0.06** | 0.80 | 0.067 | **6.61** | **36.6** | 0.203 | 0.37 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,basicvsr-reds4 metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | 44.25 | 0.9918 | 0.0383 | 0.0486 | 0.44 | 0.71 | 40.6 |
| BasicVSR REDS (4x→Lanczos) | **47.52** | **0.9947** | **0.0111** | **0.0197** | **0.40** | 0.77 | **47.8** |
| *Ground truth (original frames)* | – | – | – | – | – | 0.70 | – |
<!-- /table -->

Figures (frame 24): [faces, real video](results/figures/faces_sr2x_native.jpg) ·
[faces vs ground truth](results/figures/faces_sr2x_ref.jpg) · crops
[wide](results/figures/crops_sr2x_native_wide.jpg) · [spin](results/figures/crops_sr2x_native_spin.jpg) ·
[pan](results/figures/crops_sr2x_native_pan.jpg) · [closeup](results/figures/crops_sr2x_native_closeup.jpg) ·
[side-by-side video](results/figures/compare_sr2x_native.mp4)

![faces vs ground truth](results/figures/faces_sr2x_ref.jpg)

## How it was run

```bash
cd models/basicvsr
uv sync
uv run python run.py              # sr2x_native + sr2x_ref, all clips (~2 min)
cd ../../bench
uv run python evaluate.py --groups basicvsr
uv run python figures.py --group basicvsr --default basicvsr-reds4
uv run python tables.py ../models/basicvsr/README.md
```
