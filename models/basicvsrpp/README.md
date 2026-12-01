# Report card: BasicVSR++ (Chan et al., CVPR 2022)

> A recurrent video super-resolution network: features are propagated forward and backward through the whole clip
> twice (second-order grid propagation), and every step aligns the neighbouring frames' features with flow-guided
> deformable convolutions. Trained for 4x on synthetic degradations: bicubic downsampling of REDS (`reds4`) or
> Gaussian blur + downsampling of Vimeo-90K (`vimeo-bd`). No diffusion, no GAN: a pixel-loss model that recovers
> detail from neighbouring frames rather than inventing it.

| | |
|---|---|
| model | official mmediting checkpoints (download.openmmlab.com): `basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth`, `basicvsr_plusplus_c64n7_8x1_300k_vimeo90k_bd_20210305-ab315ab1.pth` (7.3M parameters; sha256 prefix checked against the file name) · Apache-2.0 · [paper](https://arxiv.org/abs/2104.13371) |
| code | mmagic's own `basicvsr_plusplus_net.py` at commit `0a560bb`, loaded without mmagic/mmcv through [`models/shared/mmagic_shim.py`](../shared/mmagic_shim.py): mmcv's modulated deformable convolution is replaced by `torchvision.ops.deform_conv2d` (same DCNv2 offset layout); checkpoints load with `weights_only=True` and `strict=True` |
| methods | `basicvsrpp-reds4` (default) · `basicvsrpp-vimeo-bd` · `basicvsrpp-reds4+deh264` (input frames first cleaned by [Phips/1xDeH264_realplksr](https://huggingface.co/Phips/1xDeH264_realplksr), a 1x H.264-artefact remover). All 4x, then Lanczos down to the 2x target; float32; all 49 frames of a clip are one sequence |
| fitting a 16 GB card | at 640x480 the propagation features of a clip (~19 GB) are kept in CPU memory (mmagic's own `cpu_cache`), and SPyNet computes the 48 optical flows 8 pairs at a time instead of all at once. Neither changes the output |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128 |
| date | 2026-12-01 |

## Verdict

**The best upscaler in the bench for this video, and the only one that is both more faithful and sharper than
Lanczos.** BasicVSR++ takes detail from neighbouring frames instead of inventing it. Against ground truth
(320x240 → 640x480) the REDS model has the best perceptual scores of every method in the bench: LPIPS 0.008 vs 0.038
for Lanczos (VRT 0.009, EDVR 0.010, BasicVSR 0.011, Swin2SR classical x2 0.013), DISTS 0.018 vs 0.049; its PSNR-Y of
47.9 dB (Lanczos 44.3) is within 0.4 dB of the best (Swin2SR classical x2, 48.3). The faces in that
test come back close to the originals: eyes, mouth and the tiara are recovered, not redrawn. On the real 640x480
video its output agrees with its input better than Lanczos (back-projection 64.4 dB vs 57.3), stays as stable over
time (warp error 0.78 vs 0.73), and is sharper (hff 0.066 vs 0.024). The faces stay the same people. What it does
not do is clean the source: on the real video it sharpens the 170 kb/s compression blocks a little (visible on the
soloist's face in `wide`). The blur-trained Vimeo BD model sharpens harder and shows those artefacts more.

Cleaning the compression first does not help: Phips' 1x H.264-artefact remover (RealPLKSR) changes every frame
on its own (39.8 dB against the input) and leaves a fine hatching that BasicVSR++ then sharpens into a visible mesh
over faces and backdrop; every fidelity metric collapses (LPIPS 0.17, back-projection 42.4 dB, warp error 1.38).

Caveat: the REDS model is trained on bicubic downsampling, and both the 320x240 test input and the back-projection
metric use bicubic downsampling, which favours it (as it favours Swin2SR classical x2). The real-video crops and the
no-reference scores (NIQE 6.6 vs 7.8, MUSIQ 36.3 vs 32.7 for Lanczos) say the gain is real, but smaller than on the
synthetic test.

| question | answer on this video |
|---|---|
| Sharper than Lanczos at 1280x960? | **Yes, moderately**: hff 0.066 vs 0.024; NIQE 6.6 vs 7.8, MUSIQ 36.3 vs 32.7 |
| Faithful to the input? | **Yes, more than Lanczos**: back-projection 64.4 dB vs 57.3 dB, ΔE00 0.07 vs 0.11 |
| Against ground truth (320x240 → 640x480)? | **Wins clearly**: the best LPIPS and DISTS in the bench (0.008, 0.018 vs 0.038, 0.049); PSNR-Y 47.9 vs 44.3 dB |
| Faces | The same faces, sharper; on the real video with slightly emphasised compression blocks |
| Temporal stability | Warp error 0.78 vs 0.70 for the input and 0.73 for Lanczos |
| Cost | 1.1 s / 1280x960 frame (2560x1920 computed), 4.5 GB VRAM; 0.10 s / 640x480 frame |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,basicvsrpp-reds4,basicvsrpp-vimeo-bd,basicvsrpp-reds4+deh264 metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | 57.29 | 0.11 | **0.73** | 0.024 | 7.76 | 32.7 | 0.208 | 0.01 (CPU) |
| BasicVSR++ REDS (4x→Lanczos) | **64.35** | **0.07** | 0.78 | 0.066 | 6.62 | 36.3 | 0.199 | 1.08 |
| BasicVSR++ Vimeo BD (4x→Lanczos) | 56.14 | 0.13 | 0.81 | 0.064 | 6.42 | 39.0 | 0.202 | 1.01 |
| BasicVSR++ REDS after 1xDeH264 | 42.37 | 1.47 | 1.38 | 0.277 | **5.33** | **45.4** | **0.467** | 1.36 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,basicvsrpp-reds4,basicvsrpp-vimeo-bd,basicvsrpp-reds4+deh264 metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | 44.25 | 0.9918 | 0.0383 | 0.0486 | 0.44 | 0.71 | 40.6 |
| BasicVSR++ REDS (4x→Lanczos) | **47.93** | **0.9956** | **0.0082** | **0.0175** | **0.39** | 0.76 | 47.9 |
| BasicVSR++ Vimeo BD (4x→Lanczos) | 46.23 | 0.9944 | 0.0144 | 0.0227 | 0.43 | 0.79 | 51.0 |
| BasicVSR++ REDS after 1xDeH264 | 38.31 | 0.9499 | 0.1686 | 0.1415 | 1.94 | 1.38 | **53.8** |
| *Ground truth (original frames)* | – | – | – | – | – | 0.70 | – |
<!-- /table -->

Per-clip LPIPS against the original frames:

<!-- table experiment=sr2x_ref methods=lanczos,basicvsrpp-reds4,basicvsrpp-vimeo-bd per_clip=lpips -->
| method | wide | spin | pan | closeup | mean |
|---|---:|---:|---:|---:|---:|
| Lanczos | 0.0451 | 0.0351 | 0.0363 | 0.0365 | 0.0383 |
| BasicVSR++ REDS (4x→Lanczos) | **0.0082** | **0.0060** | **0.0127** | **0.0057** | **0.0082** |
| BasicVSR++ Vimeo BD (4x→Lanczos) | 0.0178 | 0.0138 | 0.0133 | 0.0128 | 0.0144 |
<!-- /table -->

Figures (frame 24): [faces, real video](results/figures/faces_sr2x_native.jpg) ·
[faces vs ground truth](results/figures/faces_sr2x_ref.jpg) · crops
[wide](results/figures/crops_sr2x_native_wide.jpg) · [spin](results/figures/crops_sr2x_native_spin.jpg) ·
[pan](results/figures/crops_sr2x_native_pan.jpg) · [closeup](results/figures/crops_sr2x_native_closeup.jpg) ·
[side-by-side video](results/figures/compare_sr2x_native.mp4)

![faces vs ground truth](results/figures/faces_sr2x_ref.jpg)

![faces](results/figures/faces_sr2x_native.jpg)

## How it was run

```bash
cd models/basicvsrpp
uv sync
uv run python run.py                                              # both models, sr2x_native + sr2x_ref
uv run python run.py --prefilter deh264 --methods basicvsrpp-reds4   # with the H.264 clean-up first
cd ../../bench
uv run python evaluate.py --groups basicvsrpp
uv run python figures.py --group basicvsrpp --default basicvsrpp-reds4
uv run python tables.py ../models/basicvsrpp/README.md
```
