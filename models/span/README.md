# Report card: SPAN 2x NomosUni (Phips)

> SPAN ("Swift Parameter-free Attention Network", Wan et al., winner of the NTIRE 2024 efficient super-resolution
> challenge) as trained by Philip Hofmann for real photos: `2xNomosUni_span_multijpg_ldl`, a 2x model paired with
> JPEG degradation (quality down to 40) and six different downscaling kernels. Frame-wise, no temporal model. Chosen
> as the fast, compression-aware 2x image model from the community model zoo (OpenModelDB).

| | |
|---|---|
| model | [Phips/2xNomosUni_span_multijpg_ldl](https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl) @ `ae0e059` (safetensors, 9 MB) · CC BY 4.0 |
| loader | [spandrel](https://github.com/chaiNNer-org/spandrel) 0.4.1 |
| method | `span-2x-nomosuni`: native 2x, fp16 |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128 |
| date | 2026-11-30 |

## Verdict

**A sharpener, not an upscaler, and the fastest learned model in the bench.** SPAN outlines every edge (high-frequency
energy 0.55, the highest in the bench, vs 0.02 for Lanczos) at 0.02 s per 1280x960 frame. The faces keep their shape:
it adds contrast, not new features. It still contradicts its input more than Lanczos does (back-projection 40.7 dB vs
57.3), flickers more (warp error 1.00 vs 0.70 for the input), and loses to Lanczos against ground truth (LPIPS 0.048
vs 0.038). Its no-reference scores rise only a little (MUSIQ 36.9 vs 32.7, NIQE worse).

| question | answer on this video |
|---|---|
| Sharper than Lanczos at 1280x960? | **Yes, crisper edges**: hff 0.55 vs 0.02; MUSIQ 36.9 vs 32.7 (NIQE worse: 8.3 vs 7.8) |
| Faithful to the input? | **No**: back-projection 40.7 dB vs 57.3 dB |
| Against ground truth (320x240 → 640x480)? | **Loses**: PSNR-Y 38.8 vs 44.3 dB, LPIPS 0.048 vs 0.038 |
| Faces | Same faces as the input, with harder outlines |
| Temporal stability | Warp error 1.00 vs 0.70 for the input |
| Cost | 0.02 s / 1280x960 frame, 0.6 GB VRAM |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,span-2x-nomosuni metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | **57.29** | **0.11** | **0.73** | 0.024 | **7.76** | 32.7 | 0.208 | 0.01 (CPU) |
| SPAN 2x NomosUni (multi-JPEG) | 40.74 | 1.23 | 1.00 | 0.555 | 8.35 | **36.9** | **0.227** | 0.02 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,span-2x-nomosuni metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0486** | **0.44** | 0.71 | 40.6 |
| SPAN 2x NomosUni (multi-JPEG) | 38.81 | 0.9827 | 0.0483 | 0.0882 | 1.56 | 1.04 | **48.3** |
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
cd models/span
uv sync
uv run python run.py              # sr2x_native + sr2x_ref, all clips (seconds)
cd ../../bench
uv run python evaluate.py --groups span
uv run python figures.py --group span --default span-2x-nomosuni
uv run python tables.py ../models/span/README.md
```
