# Report card: ATD 4x RealWebPhoto (Phips)

> ATD ("Adaptive Token Dictionary", Zhang et al., CVPR 2024), a transformer that adds attention to a learned token
> dictionary, as fine-tuned by Philip Hofmann for photos downloaded from the web: `4xRealWebPhoto_v3_atd`, trained on
> photos degraded like web uploads (noise, JPEG and WebP re-compression down to quality 40, re-scaling, a little lens
> blur). The author recommends it over his later DRCT-L model. Frame-wise, no temporal model.

| | |
|---|---|
| model | [Phips/4xRealWebPhoto_v3_atd](https://huggingface.co/Phips/4xRealWebPhoto_v3_atd) @ `f472be3` (safetensors, 82 MB) · CC BY 4.0 |
| loader | [spandrel](https://github.com/chaiNNer-org/spandrel) 0.4.1 |
| method | `atd-4x-realwebphoto`: 4x, then Lanczos down to the 2x target; float32 with TF32 matmuls (spandrel's ATD fails in bfloat16, and fp16 is not supported) |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128 |
| date | 2026-11-30 |

## Verdict

**Another clean-up GAN, and a slow one.** ATD removes the compression blocks and draws firm edges, much like
Real-ESRGAN x4plus, and its no-reference scores rise (MUSIQ 43.9 vs 32.7 for Lanczos, NIQE 6.8 vs 7.8). The faces
come out smoothed and painterly; in `wide` the soloist's face gets a glittery speckle that is not in the input. It is
not faithful (back-projection 44.2 dB vs 57.3), flickers more than the input (warp error 0.96 vs 0.70) and loses to
Lanczos against ground truth (LPIPS 0.075 vs 0.038). At 5.8 s per 1280x960 frame (4x output, float32) it is ~45x
slower than Real-ESRGAN x2plus for a similar picture.

| question | answer on this video |
|---|---|
| Sharper / nicer than Lanczos at 1280x960? | **Yes**: hff 0.22 vs 0.02, MUSIQ 43.9 vs 32.7, NIQE 6.8 vs 7.8 |
| Faithful to the input? | **No**: back-projection 44.2 dB vs 57.3 dB |
| Against ground truth (320x240 → 640x480)? | **Loses**: PSNR-Y 39.5 vs 44.3 dB, LPIPS 0.075 vs 0.038 |
| Faces | Smoothed and painterly; a glittery speckle on the face in `wide` |
| Temporal stability | Warp error 0.96 vs 0.70 for the input |
| Cost | 5.8 s / 1280x960 frame (2560x1920 computed), 7.9 GB VRAM |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,atd-4x-realwebphoto metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | **57.29** | **0.11** | **0.73** | 0.024 | 7.76 | 32.7 | 0.208 | 0.01 (CPU) |
| ATD 4x RealWebPhoto (→Lanczos) | 44.16 | 1.13 | 0.96 | 0.220 | **6.85** | **43.9** | **0.323** | 5.77 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,atd-4x-realwebphoto metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0486** | **0.44** | 0.71 | 40.6 |
| ATD 4x RealWebPhoto (→Lanczos) | 39.47 | 0.9808 | 0.0750 | 0.1118 | 1.49 | 1.01 | **58.5** |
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
cd models/atd
uv sync
uv run python run.py              # sr2x_native + sr2x_ref, all clips (~25 min)
cd ../../bench
uv run python evaluate.py --groups atd
uv run python figures.py --group atd --default atd-4x-realwebphoto
uv run python tables.py ../models/atd/README.md
```
