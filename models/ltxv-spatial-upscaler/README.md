# Report card: LTX-Video spatial latent upscaler 0.9.7 (Lightricks)

> A convolutional 2x upsampler for the 128-channel latents of the LTX-Video 0.9.7 VAE (32x spatial, 8x temporal
> compression). In LTX's multi-scale pipeline it sits between a low-resolution generation pass and a short
> high-resolution refinement pass of the 13B video model. Tested here on real video on its own (encode → upsample →
> decode), without the refinement pass: the same latent path as Steppe, with LTX's latents instead of Wan's.

| | |
|---|---|
| model | [Lightricks/ltxv-spatial-upscaler-0.9.7](https://huggingface.co/Lightricks/ltxv-spatial-upscaler-0.9.7) @ `c96c168` (latent upsampler + LTX 0.9.7 VAE) · LTX-Video license (open weights, see the repo) |
| code | 🧨 diffusers 0.35.2 `AutoencoderKLLTXVideo` + `LTXLatentUpsamplerModel` |
| methods | `ltxv-upscaler` (encode → latent upsampler → decode at timestep 0, no decode noise) · `ltxv-vae-roundtrip` (control: encode → decode at the input size → Lanczos 2x) |
| hardware | NVIDIA RTX 4090 Laptop GPU (16 GB), Windows 11, torch 2.9.1+cu128, bfloat16 |
| date | 2026-11-30 |

## Verdict

**Not usable on real footage without the refinement pass it was built for.** The upsampler is fast (0.18 s per
1280x960 frame, almost all of it the VAE) and steady (warp error 1.01), but its output is soft, low in detail
(hff 0.06) and covered in a fine checkerboard texture that is most visible on skin. It is the least faithful
latent method in the bench (back-projection 37.6 dB). Most of the damage is the LTX VAE itself: with 32x spatial
compression, a plain encode → decode round trip already erases the faces' features (37.3 dB against ground truth,
vs 40.0 dB for the Wan VAE round trip). The upsampler then adds the grid pattern on top.

| question | answer on this video |
|---|---|
| Sharper than Lanczos at 1280x960? | Slightly: hff 0.062 vs 0.024; MUSIQ 29.4 vs 32.7 (lower) |
| Faithful to the input? | **No**: back-projection 37.6 dB vs 57.3 dB (VAE round trip alone: 39.3 dB) |
| Against ground truth (320x240 → 640x480)? | **Loses clearly**: PSNR-Y 34.5 vs 44.3 dB, LPIPS 0.103 vs 0.038 |
| Faces | Features flattened by the VAE; checkerboard texture added by the upsampler |
| Temporal stability | Warp error 1.01 vs 0.70 for the input (round trip alone 0.83) |
| Cost | 0.18 s / 1280x960 frame; ~8.9 GB VRAM (VAE encode/decode with 512 px tiles) |

## Results

640x480 → 1280x960 on the real video (no ground truth):

<!-- table experiment=sr2x_native methods=lanczos,ltxv-vae-roundtrip,ltxv-upscaler metrics=bp_psnr_y,bp_delta_e00,warp_error,hff,niqe,musiq,clipiqa,seconds_per_output_frame rows=+input -->
| method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | GPU s / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos | **57.29** | **0.11** | **0.73** | 0.024 | **7.76** | **32.7** | 0.208 | 0.01 (CPU) |
| LTX VAE round-trip + Lanczos | 39.32 | 1.04 | 0.83 | 0.022 | 8.60 | 31.3 | 0.213 | 0.12 |
| LTX-Video spatial upscaler | 37.62 | 1.24 | 1.01 | 0.062 | 8.48 | 29.4 | **0.244** | 0.18 |
| *Input frames (640x480)* | – | – | 0.70 | 0.165 | – | – | – | – |
<!-- /table -->

320x240 → 640x480 against the original frames:

<!-- table experiment=sr2x_ref methods=bicubic,lanczos,ltxv-vae-roundtrip,ltxv-upscaler metrics=psnr_y,ssim_y,lpips,dists,delta_e00,warp_error,musiq rows=+reference -->
| method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | **0.69** | 38.8 |
| Lanczos | **44.25** | **0.9918** | **0.0383** | **0.0486** | **0.44** | 0.71 | **40.6** |
| LTX VAE round-trip + Lanczos | 36.17 | 0.9632 | 0.0889 | 0.1183 | 1.33 | 0.97 | 37.6 |
| LTX-Video spatial upscaler | 34.54 | 0.9547 | 0.1034 | 0.1365 | 1.54 | 0.95 | 37.4 |
| *Ground truth (original frames)* | – | – | – | – | – | 0.70 | – |
<!-- /table -->

Figures (frame 24): [faces, real video](results/figures/faces_sr2x_native.jpg) ·
[faces vs ground truth](results/figures/faces_sr2x_ref.jpg) · crops
[wide](results/figures/crops_sr2x_native_wide.jpg) · [spin](results/figures/crops_sr2x_native_spin.jpg) ·
[pan](results/figures/crops_sr2x_native_pan.jpg) · [closeup](results/figures/crops_sr2x_native_closeup.jpg) ·
[side-by-side video](results/figures/compare_sr2x_native.mp4)

![faces](results/figures/faces_sr2x_native.jpg)

What was **not** tested: the upsampler's intended use inside an LTX-Video generation, followed by a few denoising
steps of the 13B model (which would not fit this 16 GB card unquantized). The LTX-2.x successors (22B,
IC-LoRA pixel upscaler, Restore, Decompression) are gated and were not tested either.

## How it was run

```bash
cd models/ltxv-spatial-upscaler
uv sync
uv run python run.py              # sr2x_native + sr2x_ref, both methods, all clips (~2 min)
cd ../../bench
uv run python evaluate.py --groups ltxv-spatial-upscaler
uv run python figures.py --group ltxv-spatial-upscaler --default ltxv-upscaler
uv run python tables.py ../models/ltxv-spatial-upscaler/README.md
```

The LTX VAE needs 8k + 1 frames (49 is fine) and sides divisible by 32: the 320x240 inputs are reflect-padded to
320x256 and the output cropped back. diffusers' VAE tiling (512 px tiles) is on; it only takes effect at 1280x960.
