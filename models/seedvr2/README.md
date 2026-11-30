# Report card: SeedVR2 (ByteDance Seed)

> One-step video restoration: a diffusion transformer (NaDiT, 3B or 7B), distilled with adversarial post-training,
> refines the latents of its own causal video VAE in a single step at any output size. It deblurs, denoises and
> removes compression artefacts while it upscales. The most downloaded video upscaler on the Hugging Face Hub
> (millions of downloads of its ComfyUI repacks).

| | |
|---|---|
| model | [ByteDance-Seed/SeedVR2-3B](https://huggingface.co/ByteDance-Seed/SeedVR2-3B) / [-7B](https://huggingface.co/ByteDance-Seed/SeedVR2-7B) (Apache-2.0), as the ComfyUI node's repacks: `seedvr2_ema_3b_fp16.safetensors` + `ema_vae_fp16.safetensors` from [numz/SeedVR2_comfyUI](https://huggingface.co/numz/SeedVR2_comfyUI) @ `09ced71`, `seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors` from [AInVFX/SeedVR2_comfyUI](https://huggingface.co/AInVFX/SeedVR2_comfyUI) @ `d815ba1` |
| code | [numz/ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) @ `f736211` (Apache-2.0, last release 2.5.24; ComfyUI has had native SeedVR2 nodes since v0.28), cloned at run time; the runner calls the node CLI's own pipeline (`_process_frames_core`) on frame arrays |
| methods | `seedvr2-3b` (fp16 weights) · `seedvr2-7b` (fp8 weights with the last block in fp16, bf16 compute) |
| settings | the node's defaults: seed 42, LAB colour correction to the input, no added noise, PyTorch SDPA attention; all 49 frames in one temporal batch; output short side 960 (or 480) |
| fitting a 16 GB card | the DiT is parked in CPU RAM while the VAE runs, the VAE works in 512 px tiles (64 px overlap), and every DiT block is streamed from CPU RAM for its turn (BlockSwap). Only the VAE tiling can change the output
(slightly, at tile seams); without them the card fills up and Windows spills into system memory (a clip took > 9 min instead of 70 s) |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), 64 GB RAM, Windows 11, torch 2.9.1+cu128 |
| date | 2026-11-30 |

## Verdict

**Among the most impressive-looking outputs in the bench, and not faithful.** With FlashVSR+ and InfVSR, SeedVR2 is
one of three models that turn the 10-20 px faces into clean, coherent, well-lit faces, here with sharp eyes, teeth and a
jewelled tiara. The no-reference quality models like it (MUSIQ 47.0 vs 32.7 for Lanczos). **But those faces are
invented.** Given the 320x240 version, it draws different people from the ones in the original frames: new
hairstyles, darker eyes, other expressions (LPIPS against ground truth 0.134 for 3B, 0.103 for 7B, vs 0.038 for
Lanczos). On the real video its output disagrees with its own input (back-projection 38.4 dB vs 57.3) and the
invented detail flickers (warp error 1.71 vs 0.70 for the input). For footage where the people must stay the people,
it is not safe. For "make it look good" it is one of the strongest options tested, with a more made-up look than
FlashVSR+ and InfVSR but better fidelity than both. **7B vs 3B:** the 7B is a little more faithful (36.5 vs 34.9 dB against ground truth, back-projection
39.3 vs 38.4 dB) and a little less sharp (MUSIQ 41.9 vs 47.0), for 12% more time (1.56 vs 1.39 s per 1280x960
frame).

| question | answer on this video |
|---|---|
| Sharper / nicer than Lanczos at 1280x960? | **Much**: hff 0.21 vs 0.02, MUSIQ 47.0 vs 32.7, NIQE 6.4 vs 7.8 |
| Faithful to the input? | **No**: back-projection 38.4 dB vs 57.3 dB, colour shift ΔE00 1.40 |
| Against ground truth (320x240 → 640x480)? | **Loses clearly**: LPIPS 0.134 (3B) / 0.103 (7B) vs 0.038; PSNR-Y 34.9 / 36.5 vs 44.3 dB |
| Faces | Clean and convincing, but re-imagined: identity, hair and make-up change, most from the 320x240 input |
| Temporal stability | Warp error 1.71 (3B) / 1.73 (7B) vs 0.70 for the input |
| Cost | 1.39 s (3B) / 1.56 s (7B) per 1280x960 frame, ~9.6 GB VRAM peak (with BlockSwap), ~13-15 GB CPU RAM |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,seedvr2-3b,seedvr2-7b metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | **57.29** | **0.11** | **0.73** | 0.024 | 7.76 | 32.7 | **0.208** | 0.01 (CPU) |
| SeedVR2 3B | 38.44 | 1.40 | 1.70 | 0.206 | **6.39** | **47.0** | 0.201 | 1.39 |
| SeedVR2 7B (fp8) | 39.34 | 1.37 | 1.73 | 0.198 | 6.68 | 41.9 | 0.182 | 1.56 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,seedvr2-3b,seedvr2-7b metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0486** | **0.44** | 0.71 | 40.6 |
| SeedVR2 3B | 34.88 | 0.9444 | 0.1335 | 0.1379 | 2.00 | 1.80 | **56.3** |
| SeedVR2 7B (fp8) | 36.51 | 0.9554 | 0.1029 | 0.1188 | 1.86 | 1.91 | 50.8 |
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
cd models/seedvr2
uv sync
uv run python run.py              # sr2x_native + sr2x_ref, 3B and 7B, all clips (~20 min + ~20 GB of downloads)
cd ../../bench
uv run python evaluate.py --groups seedvr2
uv run python figures.py --group seedvr2 --default seedvr2-3b
uv run python tables.py ../models/seedvr2/README.md
```

The first run per model and input size is an untimed 5-frame pass (model loading, kernel selection). Timings are the
whole node pipeline (encode, DiT, decode, colour correction, block swapping) per output frame.
