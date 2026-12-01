# Report card: InfVSR (Liu et al., ICML 2026)

> A one-step, causal, streaming generative video super-resolution model. A Wan2.1-1.3B DiT, turned into an
> autoregressive one-step restorer with a KV cache of the previous chunk, refines the Wan 2.1 VAE latents of the
> bicubic-upscaled input chunk by chunk (9 frames, then 12). Semantic conditioning comes from RAM and DAPE (SeeSR)
> features of the first frame.

| | |
|---|---|
| model | [zzqingz/InfVSR](https://huggingface.co/zzqingz/InfVSR) @ `e1efd9d` (`InfVSR.ckpt`, bf16), with the pinned dependencies of its `external_weights.json`: `Wan2.1_VAE.pth` ([Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)), `ram_swin_large_14m.pth` (Space [xinyu1205/recognize-anything](https://huggingface.co/spaces/xinyu1205/recognize-anything), 5.6 GB), `DAPE.pth` ([alexnasa/SEESR](https://huggingface.co/alexnasa/SEESR)) · [paper](https://arxiv.org/abs/2510.00948) |
| code | [Kai-Liu001/InfVSR](https://github.com/Kai-Liu001/InfVSR) @ `a5b9342`, cloned at run time; the runner calls its `InfVSR` pipeline in the chunks of its `inference.py` (scene detection off: each clip is one shot); all checkpoints load with `weights_only=True` |
| method | `infvsr`: scale 2, bf16 |
| fitting a 16 GB card | the VAE tiles only above 1024 rows (its 4K target); untiled 1280x960 asks for 24 GB. The runner tiles above 640x480 in 384 px tiles (48 px blended overlap): peak 9.8 GB, ~95 s per clip. 512 px tiles still peaked at 12.9 GB and spilled into system memory (~7.5 min per clip) |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128 |
| date | 2026-11-30 |

## Verdict

**Among the most "beautiful" outputs, and the least faithful in the bench.** InfVSR scores near the top of the
no-reference metrics (NIQE 4.6, MUSIQ 59.3 vs 32.7 for Lanczos; only RealBasicVSR's oil-painting look scores
higher). It turns the dancers' 10-20 px faces into natural,
detailed faces, but not the same ones: in `closeup` the soloist's smile becomes a neutral expression. Its output
agrees least with its own input of all models tested (back-projection 31.0 dB vs 57.3 for Lanczos). It shifts colour
strongly (ΔE00 3.0, second only to FlashVSR+) and flickers the most on the real video (warp error 2.13 vs 0.70 for the input). Against ground truth it loses
clearly (LPIPS 0.162 vs 0.038). Close to FlashVSR+ (same Wan2.1-1.3B backbone) in look and in faults, and ~2x
slower on this card.

| question | answer on this video |
|---|---|
| Sharper / nicer than Lanczos at 1280x960? | **Much**: hff 0.25 vs 0.02; NIQE 4.6 and MUSIQ 59.3, second only to RealBasicVSR |
| Faithful to the input? | **Least of all**: back-projection 31.0 dB vs 57.3 dB; colour shift ΔE00 3.0 |
| Against ground truth (320x240 → 640x480)? | **Loses clearly**: PSNR-Y 29.9 vs 44.3 dB, LPIPS 0.162 vs 0.038 |
| Faces | Natural and detailed, but re-drawn: expressions change |
| Temporal stability | Warp error 2.13 vs 0.70 for the input (highest of the spatial models) |
| Cost | 1.97 s / 1280x960 frame (9.8 GB VRAM, VAE tiled); 1.6 s / 640x480 frame (untiled as upstream, 13.1 GB peak) |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,infvsr metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | **57.29** | **0.11** | **0.73** | 0.024 | 7.76 | 32.7 | 0.208 | 0.01 (CPU) |
| InfVSR | 30.96 | 3.03 | 2.13 | 0.250 | **4.64** | **59.3** | **0.355** | 1.97 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,infvsr metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0486** | **0.44** | 0.71 | 40.6 |
| InfVSR | 29.90 | 0.9164 | 0.1624 | 0.1415 | 3.24 | 1.97 | **63.5** |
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
cd models/infvsr
uv sync
uv run python run.py              # sr2x_native + sr2x_ref, all clips (~20 min + ~9 GB of downloads)
cd ../../bench
uv run python evaluate.py --groups infvsr
uv run python figures.py --group infvsr --default infvsr
uv run python tables.py ../models/infvsr/README.md
```
