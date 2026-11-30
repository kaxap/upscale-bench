# Report card: Real-ESRGAN (xinntao)

> Frame-wise GAN super-resolution (RRDBNet) trained on synthetic real-world degradations: blur, noise, resizing and
> JPEG. No temporal model. Tested here as the classic "learned baseline" on the benchmark video, a soft, low-bitrate
> 640x480 ballet recording.

| | |
|---|---|
| model | `RealESRGAN_x2plus.pth` from [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) release v0.2.1 (sha256 pinned in `run.py`) · `RealESRGAN_x4plus.safetensors` from [Comfy-Org/Real-ESRGAN](https://huggingface.co/Comfy-Org/Real-ESRGAN) @ `5fd49b7` · BSD-3-Clause |
| loader | [spandrel](https://github.com/chaiNNer-org/spandrel) 0.4.1 (restricted unpickler for `.pth`) |
| methods | `realesrgan-x2plus` (native 2x) · `realesrgan-x4plus` (4x, then Lanczos down to the 2x target) |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128, fp16 |
| date | 2026-11-30 |

## Verdict

**A cheap, stable clean-up, not a detail generator.** Real-ESRGAN removes the macroblocking and ringing of the
170 kb/s source and draws crisp edges, at 0.13 s per 1280x960 frame (x2plus). Faces come out smooth and
painterly rather than mangled, with x4plus distorting them more than x2plus. It is the opposite of faithful: the
output contradicts its own input (back-projection 42.6 dB vs 57.3 dB for Lanczos) and loses to Lanczos on every
full-reference metric. Texture flickers ~1.5x more than the input. The no-reference scores (MUSIQ, NIQE) like it.

| question | answer on this video |
|---|---|
| Sharper than Lanczos at 1280x960? | **Yes**: hff 0.24 vs 0.02, MUSIQ 41.6 vs 32.7 (x2plus) |
| Faithful to the input? | **No**: back-projection 42.6 dB vs 57.3 dB |
| Against ground truth (320x240 → 640x480)? | **Loses**: PSNR-Y 38.6 vs 44.3 dB, LPIPS 0.076 vs 0.038 |
| Faces | Cleaned and smoothed, readable; x4plus smears mouths and eyes more |
| Temporal stability | Warp error 1.06 vs 0.70 for the input |
| Cost | 0.13 s / frame (x2plus), 0.65 s / frame (x4plus + Lanczos), < 2.5 GB VRAM |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,realesrgan-x2plus,realesrgan-x4plus metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | **57.29** | **0.11** | **0.73** | 0.024 | 7.76 | 32.7 | 0.208 | 0.01 (CPU) |
| Real-ESRGAN x2plus | 42.56 | 1.13 | 1.06 | 0.243 | 6.71 | 41.6 | 0.204 | 0.13 |
| Real-ESRGAN x4plus (4x→Lanczos) | 43.22 | 1.21 | 1.06 | 0.186 | **6.60** | **46.1** | **0.287** | 0.65 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,realesrgan-x2plus,realesrgan-x4plus metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0486** | **0.44** | 0.71 | 40.6 |
| Real-ESRGAN x2plus | 38.63 | 0.9737 | 0.0763 | 0.0980 | 1.39 | 1.18 | 53.8 |
| Real-ESRGAN x4plus (4x→Lanczos) | 38.70 | 0.9748 | 0.0951 | 0.1222 | 1.60 | 1.17 | **59.7** |
| *Ground truth (original frames)* | – | – | – | – | – | 0.70 | – |
<!-- /table -->

Per-clip LPIPS (full-reference):

<!-- table experiment=sr2x_ref methods=lanczos,realesrgan-x2plus,realesrgan-x4plus per_clip=lpips -->
| method | wide | spin | pan | closeup | mean |
|---|---:|---:|---:|---:|---:|
| Lanczos | **0.0451** | **0.0351** | **0.0363** | **0.0365** | **0.0383** |
| Real-ESRGAN x2plus | 0.0813 | 0.0696 | 0.0825 | 0.0719 | 0.0763 |
| Real-ESRGAN x4plus (4x→Lanczos) | 0.0975 | 0.0831 | 0.1076 | 0.0923 | 0.0951 |
<!-- /table -->

Figures (frame 24): [faces, real video](results/figures/faces_sr2x_native.jpg) ·
[faces vs ground truth](results/figures/faces_sr2x_ref.jpg) · crops
[wide](results/figures/crops_sr2x_native_wide.jpg) · [spin](results/figures/crops_sr2x_native_spin.jpg) ·
[pan](results/figures/crops_sr2x_native_pan.jpg) · [closeup](results/figures/crops_sr2x_native_closeup.jpg) ·
[side-by-side video](results/figures/compare_sr2x_native.mp4)

![faces](results/figures/faces_sr2x_native.jpg)

## How it was run

```bash
cd models/realesrgan
uv sync
uv run python run.py              # sr2x_native + sr2x_ref, both methods, all clips (~3 min)
cd ../../bench
uv run python evaluate.py --groups realesrgan
uv run python figures.py --group realesrgan --default realesrgan-x2plus
uv run python tables.py ../models/realesrgan/README.md
```

Each frame is upscaled on its own in fp16; the first frames of every input size are run once untimed (cuDNN
autotuning). Timings are GPU-synchronized wall time; the per-output sidecars hold the environment.
