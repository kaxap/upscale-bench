# Report card: Swin2SR (Conde et al. 2022)

> SwinV2 transformer for image super-resolution and compressed-image restoration, run frame by frame (no temporal
> model). All three released checkpoints use an L1 (PSNR) loss, so they reconstruct rather than invent texture.

| | |
|---|---|
| models | [caidas/swin2SR-classical-sr-x2-64](https://huggingface.co/caidas/swin2SR-classical-sr-x2-64) @ `cee1c92` · [caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr](https://huggingface.co/caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr) @ `bb13f02` · [caidas/swin2SR-compressed-sr-x4-48](https://huggingface.co/caidas/swin2SR-compressed-sr-x4-48) @ `1079c3c` · Apache-2.0 |
| code | 🤗 transformers `Swin2SRForImageSuperResolution` (pads to the window size and crops back itself) |
| methods | `swin2sr-classical-x2` (bicubic-downscaled training pairs, 2x native) · `swin2sr-realworld-x4` (BSRGAN real-world degradations, 4x → Lanczos) · `swin2sr-compressed-x4` (JPEG-compressed low-resolution input, 4x → Lanczos) |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128, float32 with TF32 matmuls |
| date | 2026-11-30 |

## Verdict

**The most faithful image upscaler in the bench, and the least visible improvement.** `classical-x2` is one of
four models whose 1280x960 output agrees *better* with its own input than Lanczos does (back-projection 63.8 vs
57.3 dB; the others are the video models BasicVSR++, EDVR and VRT, 64.0-65.2 dB). On the 320x240 → 640x480 test it
has the best PSNR-Y in the bench (48.3 dB) and an LPIPS of 0.013 vs 0.038 for Lanczos, beaten only by those three
video models (0.008-0.010). That test favours it, though: its training pairs were made with exactly the bicubic downscaling the test
uses. On the real video it sharpens only a little (hff 0.04 vs 0.02) and reproduces the source's compression blocks.
`realworld-x4` cleans the blocks and gives the steadiest output of the frame-wise models, but turns faces soft.
`compressed-x4` over-smooths into wax and shifts colour (ΔE00 2.5). At ~2 s per 1280x960 frame it is also slow for
a 12M-parameter model, because the window attention runs at 640x480 in float32.

| question | answer on this video |
|---|---|
| Sharper than Lanczos at 1280x960? | Barely: hff 0.038 (classical-x2), 0.041 (realworld-x4) vs 0.024 |
| Faithful to the input? | **Yes** (classical-x2): back-projection 63.8 dB vs 57.3 dB for Lanczos. realworld-x4 45.9 dB, compressed-x4 39.1 dB |
| Against ground truth (320x240 → 640x480)? | **Wins clearly** (classical-x2): the best PSNR-Y in the bench (48.3 dB); LPIPS 0.013, behind only BasicVSR++, VRT and EDVR (matched bicubic degradation, see above) |
| Faces | classical-x2 keeps the input's blocks; realworld-x4 smooth but plausible; compressed-x4 waxy |
| Temporal stability | warp error 0.76 / 0.67 / 0.63 vs 0.70 for the input: no added flicker |
| Cost | ~1.9-2.0 s / 1280x960 frame, ~3.5 GB VRAM |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,swin2sr-classical-x2,swin2sr-realworld-x4,swin2sr-compressed-x4 metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | 57.29 | 0.11 | 0.73 | 0.024 | 7.76 | 32.7 | 0.208 | 0.01 (CPU) |
| Swin2SR classical x2 | **63.80** | **0.08** | 0.76 | 0.038 | **7.11** | 36.6 | 0.210 | 1.85 |
| Swin2SR real-world x4 (→Lanczos) | 45.93 | 0.88 | 0.67 | 0.041 | 8.16 | **44.7** | 0.254 | 2.01 |
| Swin2SR compressed x4 (→Lanczos) | 39.13 | 2.52 | **0.63** | 0.029 | 9.42 | 44.0 | **0.322** | 2.00 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,swin2sr-classical-x2,swin2sr-realworld-x4,swin2sr-compressed-x4 metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | 0.69 | 38.8 |
| Lanczos | 44.25 | 0.9918 | 0.0383 | 0.0486 | 0.44 | 0.71 | 40.6 |
| Swin2SR classical x2 | **48.30** | **0.9955** | **0.0128** | **0.0251** | **0.34** | 0.73 | 47.6 |
| Swin2SR real-world x4 (→Lanczos) | 42.39 | 0.9872 | 0.0691 | 0.0979 | 1.07 | 0.73 | **56.9** |
| Swin2SR compressed x4 (→Lanczos) | 36.52 | 0.9615 | 0.1799 | 0.2168 | 2.68 | **0.68** | 56.6 |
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
cd models/swin2sr
uv sync
uv run python run.py              # sr2x_native + sr2x_ref, three checkpoints, all clips (~25 min)
cd ../../bench
uv run python evaluate.py --groups swin2sr
uv run python figures.py --group swin2sr --default swin2sr-realworld-x4
uv run python tables.py ../models/swin2sr/README.md
```
