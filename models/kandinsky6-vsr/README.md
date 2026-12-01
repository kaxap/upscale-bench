# Report card: Kandinsky 6.0 VSR 2.0 (kandinskylab)

> The video super-resolution stage of the Kandinsky 6.0 video family, released on the Hub on 2026-11-23 as a
> diffusers pipeline (`Kandinsky6SRPipeline`). The low-resolution video is encoded once by the K-VAE (16x spatial,
> 4x temporal). A 2x latent upscaler lifts overlapping tiles to the trained tile size (512x768 or 512x512 px at the
> output), a 1.41B SR DiT distilled with π-Flow refines every tile in 2 model evaluations, and the decoded tiles are
> blended with Hann windows. Attention is flex attention with a sparse block mask, compiled with `torch.compile`.

| | |
|---|---|
| model | [kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) @ `97dec7e` (16 GB: SR DiT 1.41B, K-VAE 1.74B, latent upscalers 2x 1.83B) · MIT · [paper](https://arxiv.org/abs/2610.05608) |
| code | 🧨 diffusers 0.43.0 `Kandinsky6SRPipeline`; `torch.compile` with Triton (`triton-windows` 3.5 on Windows), `max_autotune` as the card requires |
| method | `kandinsky6-vsr`: bf16, resolution_scale 2, num_inference_steps 2 (the card's required value), lq_noise_scale 0.7 (default), seed 1137 (the card's example), model CPU offload (the card's setting) |
| padding | a 2x tile covers at least 256x256 input px, so the 320x240 inputs are reflect-padded to 256 rows and the output cropped back |
| fitting a 16 GB card | three changes, none of which alter the output: (1) the x4 model of the latent-upscaler bank, unused at 2x, is dropped (3.7 GB); (2) the K-VAE decodes in 4-frame segments instead of 16 (it carries the causal padding across segments); (3) its large 3D convolutions run in height slices, each with exactly the input rows (halo included) its output rows need: bit-identical in float32. Before: decoding one 512x768 tile peaked at 19.5 GB and spilled into system memory (diffusers' defaults asked for 76 GB); after: 11 GB |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128 |
| date | 2026-11-30 |

## Verdict

**The steadiest of the generative video models, and one of the slowest models in the bench.** Like SeedVR2,
FlashVSR+ and InfVSR, Kandinsky redraws the dancers' 10-20 px faces into clean, plausible faces, and it invents
details: in `closeup` the silver tiara becomes an orange floral crown. Unlike the others, its invented texture holds
still: warp error 1.10 vs 0.70 for the input, where SeedVR2, SwiftVR, FlashVSR+ and InfVSR reach 1.70-2.13.
It is still far from faithful: back-projection
33.5 dB vs 57.3 for Lanczos, a colour shift of ΔE00 2.0 (the output is slightly brighter), and LPIPS 0.130 vs 0.038
against ground truth. On this 16 GB laptop GPU it needs 6.8 s per 1280x960 frame, with model CPU offloading and the
memory fixes above. Timings grew from 292 to 378 s per clip during the run, which looks like thermal throttling.

| question | answer on this video |
|---|---|
| Sharper / nicer than Lanczos at 1280x960? | **Yes**: hff 0.29 vs 0.02, MUSIQ 49.7 vs 32.7, NIQE 6.7 vs 7.8 |
| Faithful to the input? | **No**: back-projection 33.5 dB vs 57.3 dB, colour shift ΔE00 2.0 |
| Against ground truth (320x240 → 640x480)? | **Loses clearly**: PSNR-Y 31.3 vs 44.3 dB, LPIPS 0.130 vs 0.038 |
| Faces | Clean and plausible, re-drawn (jewellery and features invented) |
| Temporal stability | **Best of the generative video models**: warp error 1.10 (input 0.70; SeedVR2 1.70, InfVSR 2.13) |
| Cost | 6.8 s / 1280x960 frame (model CPU offload, 11 GB VRAM peak, ~14 GB CPU RAM); 0.76 s / 640x480 frame |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,kandinsky6-vsr metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | **57.29** | **0.11** | **0.73** | 0.024 | 7.76 | 32.7 | 0.208 | 0.01 (CPU) |
| Kandinsky 6.0 VSR 2.0 | 33.55 | 2.01 | 1.09 | 0.287 | **6.74** | **49.7** | **0.252** | 6.79 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,kandinsky6-vsr metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0486** | **0.44** | 0.71 | 40.6 |
| Kandinsky 6.0 VSR 2.0 | 31.25 | 0.9234 | 0.1295 | 0.1259 | 2.45 | 1.22 | **55.0** |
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
cd models/kandinsky6-vsr
uv sync
uv run python run.py              # sr2x_native + sr2x_ref, all clips (~30 min + 16 GB of downloads)
cd ../../bench
uv run python evaluate.py --groups kandinsky6-vsr
uv run python figures.py --group kandinsky6-vsr --default kandinsky6-vsr
uv run python tables.py ../models/kandinsky6-vsr/README.md
```

The first clip of each experiment is run once untimed (compilation and Triton autotuning for its exact shapes).
