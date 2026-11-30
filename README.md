# upscale-bench

A small, reproducible benchmark for **video upscaling models**: what each model does to one real-world video.

* **One benchmark video:** [`video/`](video/), a low-bitrate 640x480 stage recording of a ballet variation
  (soft, compressed, small faces, fast motion, saturated reds). See [`video/README.md`](video/README.md).
* **One folder per model:** `models/<model>/` has its own isolated environment (`pyproject.toml` + `uv.lock`),
  runner, run script and a **report card** (`README.md`) with metrics, crops, videos and a verdict.
* **One shared, model-agnostic harness:** [`bench/`](bench/) (its own environment) cuts the clips, builds the
  inputs and ground truth, runs the classical baselines, scores every output with the same metrics and draws the
  figures. Models only exchange plain `uint8` RGB frame arrays with it, so environments never mix.

## Results so far

13 models in 12 folders, found on the Hugging Face Hub (November 2026). Short verdicts below; the numbers are in the
[leaderboards](#leaderboards) and the report cards.

| model | task | verdict on the benchmark video | report card |
|---|---|---|---|
| [TensorForger/Steppe-Wan2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1) | generative 2x latent upscaler (space and time) for Wan 2.1 VAE latents | **not recommended**: adds texture, but ruins the small faces, flickers ~2x, is less faithful than Lanczos (36.1 vs 44.3 dB) and costs 14 s per 1280x960 frame on a 4-core CPU (0.9 s on a laptop RTX 4090); frame interpolation ≈ ffmpeg `minterpolate` | [models/steppe-wan2.1](models/steppe-wan2.1/README.md) |
| [Real-ESRGAN](https://huggingface.co/Comfy-Org/Real-ESRGAN) x2plus / x4plus | frame-wise GAN image super-resolution | **cheap clean-up**: removes the compression blocks and draws crisp edges at 0.13 s / frame; faces smoothed but intact; not faithful (back-projection 42.6 vs 57.3 dB) and flickers ~1.5x | [models/realesrgan](models/realesrgan/README.md) |
| [Swin2SR](https://huggingface.co/caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr) (3 checkpoints) | frame-wise transformer image super-resolution (PSNR-trained) | **most faithful, least visible gain**: classical-x2 is the only model more consistent with its input than Lanczos (63.8 dB) and wins the bicubic-downscaled test (48.3 dB, LPIPS 0.013), but barely sharpens and keeps the compression blocks; real-world-x4 cleans up softly; ~2 s / frame | [models/swin2sr](models/swin2sr/README.md) |
| [spacepxl/Wan2.1-VAE-upscale2x](https://huggingface.co/spacepxl/Wan2.1-VAE-upscale2x) | Wan 2.1 VAE with a 2x decoder | **better than Steppe, per frame only**: decoding each frame as an image adds detail (hff 0.28) with LPIPS 0.035 vs 0.038 for Lanczos, steadier and 2.6x faster than Steppe; on Wan *video* latents it is broken (image-only decoder) | [models/wan-vae-upscale2x](models/wan-vae-upscale2x/README.md) |
| [Lightricks/ltxv-spatial-upscaler-0.9.7](https://huggingface.co/Lightricks/ltxv-spatial-upscaler-0.9.7) | 2x latent upsampler for LTX-Video latents | **not usable alone**: without the 13B refinement pass it was made for, the output is soft and checkered; the LTX VAE (32x compression) already erases the faces | [models/ltxv-spatial-upscaler](models/ltxv-spatial-upscaler/README.md) |
| [stabilityai/sd-x2-latent-upscaler](https://huggingface.co/stabilityai/sd-x2-latent-upscaler) | 2x diffusion upscaler in Stable Diffusion latent space, per frame | **not recommended**: the most hallucinated texture (hff 0.37), heavy flicker (warp error 1.77) and destroyed faces | [models/sd-x2-latent-upscaler](models/sd-x2-latent-upscaler/README.md) |
| [ByteDance-Seed/SeedVR2](https://huggingface.co/ByteDance-Seed/SeedVR2-3B) 3B / 7B | one-step diffusion video restoration (DiT) | **looks great, invents people**: clean, convincing faces on the real video (MUSIQ 47 vs 33), but from smaller inputs it draws different faces (LPIPS 0.10-0.13 vs 0.038); flickers (1.7); 1.4-1.6 s / frame with BlockSwap on 16 GB | [models/seedvr2](models/seedvr2/README.md) |
| [ruchangyao/FlashVSR_plus](https://huggingface.co/ruchangyao/FlashVSR_plus) Turbo / Base | one-step streaming diffusion VSR (Wan2.1-1.3B) | **high no-reference scores, low fidelity**: natural, convincing faces at 640x480 (MUSIQ 58, NIQE 4.9), but the output disagrees with its input (32.6-34.8 dB), shifts colour and flickers (warp error 1.9-2.1); breaks on 320x240 | [models/flashvsr-plus](models/flashvsr-plus/README.md) |
| [H-oliday/SwiftVR](https://huggingface.co/H-oliday/SwiftVR) | real-time one-step generative restoration (Wan2.2-5B) | **fastest generative model, mangles faces**: 0.10 s per 1280x960 frame (with 8-frame chunks on 16 GB), high no-reference scores, but swirled and smeared faces, flicker (1.9) and low fidelity (34.6 dB) | [models/swiftvr](models/swiftvr/README.md) |
| [zzqingz/InfVSR](https://huggingface.co/zzqingz/InfVSR) | one-step causal streaming VSR (Wan2.1-1.3B) | **prettiest and least faithful**: the best NIQE / MUSIQ in the bench and natural faces, but they change expression; lowest back-projection (31.0 dB), strong colour shift, most flicker (2.13); 2 s / frame | [models/infvsr](models/infvsr/README.md) |
| [kandinskylab/Kandinsky-6.0-VSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) | tiled 2-step diffusion VSR (Kandinsky 6.0 family, diffusers) | **steadiest generative model, slowest overall**: clean re-drawn faces with far less flicker than the other diffusion models (warp error 1.10 vs 1.70-2.13), but low fidelity (33.5 dB) and 6.8 s / frame on 16 GB | [models/kandinsky6-vsr](models/kandinsky6-vsr/README.md) |
| RIFE 4.26 · FILM ([Comfy-Org/Frame-Interpolation](https://huggingface.co/Comfy-Org/Frame-Interpolation)) | frame interpolation | **use these for 2x frame rate**: +1.6 dB over `minterpolate` and Steppe on the new frames, half the LPIPS, no ghosting; RIFE does a 97-frame clip in 0.4 s | [models/frame-interpolation](models/frame-interpolation/README.md) |

## What the bench shows

- **On this footage nothing is both faithful and visibly better.** The 13 models line up on one axis. At one end is
  faithful and soft: Lanczos, Swin2SR classical. At the other is sharp and invented: InfVSR, FlashVSR+, SeedVR2,
  SwiftVR, Kandinsky. With 10-20 px faces, every model that adds visible detail redraws the faces.
- **The diffusion video upscalers top every no-reference metric and lose to Lanczos on every full-reference one.**
  SeedVR2, FlashVSR+, InfVSR, SwiftVR and Kandinsky produce the most convincing frames, but they invent identity,
  expression, jewellery and make-up, and shift colour. All but Kandinsky also flicker 2.4-3x the input's level.
  Their output is a new video that resembles this one, not a restoration of it.
- **Best compromise here: the Wan 2.1 2x VAE decoder, run per frame.** Apart from Swin2SR classical, which the
  bicubic test favours, it is the only model that beats Lanczos on LPIPS against ground truth. It sharpens
  moderately, keeps the faces and costs 0.34 s per 1280x960 frame. For a cheap clean-up of the compression blocks,
  Real-ESRGAN x2plus (0.13 s).
- **For 2x frame rate, use RIFE or FILM**: +1.6 dB over ffmpeg `minterpolate` and Steppe on the new frames, at a
  fraction of the cost.
- **Latent upscalers built for generation pipelines do not transfer to real footage.** Steppe, the LTX-Video
  upsampler and the SD x2 upscaler lose to Lanczos on fidelity without adding usable detail.
- **16 GB is tight for 2026 video models.** On Windows, running out of VRAM does not fail: the driver silently
  spills into system memory and runs get 5-25x slower. Five models needed memory work beyond their defaults to
  avoid it: SeedVR2, FlashVSR+, SwiftVR, InfVSR and Kandinsky. The fixes were BlockSwap, VAE tiling, query-chunked
  attention, freeing weights the code duplicates, and height-sliced convolutions. Most leave the output bit-identical.
  VAE tiling (SeedVR2, InfVSR) blends tile seams and SwiftVR's smaller streaming chunks change the output slightly
  (same scores). Each fix is documented in the report card.

## Leaderboards

Generated by [`bench/compare.py`](bench/compare.py) from the per-output metrics (mean over the four clips; every
model's default method; best value per column in bold). All methods, including each model's variants and controls,
are in [`results/`](results/). Speed is GPU wall time per output frame on an RTX 4090 Laptop GPU (16 GB), all phases
included (the classical baselines run on the CPU).

**640x480 → 1280x960, the real video** (no ground truth; sorted by back-projection consistency, how well the output
agrees with its own input once downscaled again):

<!-- leaderboard experiment=sr2x_native methods=defaults -->
| model | method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | s / frame | peak VRAM GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical | Lanczos | **57.29** | **0.11** | 0.73 | 0.024 | 7.76 | 32.7 | 0.208 | 0.013 | – |
| Swin2SR | Swin2SR real-world x4 (→Lanczos) | 45.93 | 0.88 | **0.67** | 0.041 | 8.16 | 44.7 | 0.254 | 2.01 | 3.5 |
| Wan2.1 VAE upscale2x | Wan2.1 VAE upscale2x (per frame) | 45.17 | 0.81 | 1.15 | 0.283 | 6.41 | 35.8 | 0.176 | 0.34 | 8.7 |
| Real-ESRGAN | Real-ESRGAN x2plus | 42.56 | 1.13 | 1.06 | 0.243 | 6.71 | 41.6 | 0.204 | 0.13 | 0.6 |
| Steppe-Wan2.1 | Steppe 200M 1-step | 40.88 | 0.94 | 1.37 | 0.187 | 7.18 | 38.0 | 0.192 | 0.88 | 8.2 |
| SD x2 latent upscaler | SD x2 latent upscaler | 38.93 | 1.45 | 1.77 | 0.371 | 7.02 | 34.1 | 0.209 | 1.64 | 4.1 |
| SeedVR2 | SeedVR2 3B | 38.44 | 1.40 | 1.70 | 0.206 | 6.39 | 47.0 | 0.201 | 1.39 | 9.6 |
| LTX-Video spatial upscaler | LTX-Video spatial upscaler | 37.62 | 1.24 | 1.01 | 0.062 | 8.48 | 29.4 | 0.244 | 0.18 | 8.9 |
| SwiftVR | SwiftVR (8-frame chunks) | 34.64 | 2.01 | 1.95 | 0.268 | 6.05 | 54.4 | 0.306 | 0.10 | 12.8 |
| Kandinsky 6.0 VSR 2.0 | Kandinsky 6.0 VSR 2.0 | 33.55 | 2.01 | 1.09 | 0.287 | 6.74 | 49.7 | 0.252 | 6.79 | 11.0 |
| FlashVSR+ | FlashVSR+ Base | 32.59 | 3.28 | 2.06 | 0.315 | 4.92 | 58.1 | **0.402** | 0.97 | 7.7 |
| InfVSR | InfVSR | 30.96 | 3.03 | 2.13 | 0.250 | **4.64** | **59.3** | 0.355 | 1.97 | 9.8 |
<!-- /leaderboard -->

**320x240 → 640x480 against the original frames** (sorted by LPIPS). This input is a bicubic downscale, so models
trained on bicubic pairs (Swin2SR classical) are favoured here:

<!-- leaderboard experiment=sr2x_ref methods=defaults -->
| model | method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ | CLIP-IQA ↑ | s / frame |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wan2.1 VAE upscale2x | Wan2.1 VAE upscale2x (per frame) | 39.11 | 0.9744 | **0.0354** | 0.0500 | 1.25 | 1.25 | 46.1 | 0.238 | 0.20 |
| Classical | Lanczos | **44.25** | **0.9918** | 0.0383 | **0.0486** | **0.44** | **0.71** | 40.6 | 0.262 | 0.003 |
| Steppe-Wan2.1 | Steppe 200M 1-step | 36.08 | 0.9629 | 0.0441 | 0.0663 | 1.39 | 1.52 | 48.1 | 0.260 | 0.18 |
| Swin2SR | Swin2SR real-world x4 (→Lanczos) | 42.39 | 0.9872 | 0.0691 | 0.0979 | 1.07 | 0.73 | 56.9 | 0.268 | 0.47 |
| Real-ESRGAN | Real-ESRGAN x2plus | 38.63 | 0.9737 | 0.0763 | 0.0980 | 1.39 | 1.18 | 53.8 | 0.228 | 0.031 |
| SD x2 latent upscaler | SD x2 latent upscaler | 33.72 | 0.9338 | 0.0878 | 0.1046 | 1.98 | 2.06 | 44.7 | 0.257 | 0.92 |
| LTX-Video spatial upscaler | LTX-Video spatial upscaler | 34.54 | 0.9547 | 0.1034 | 0.1365 | 1.54 | 0.95 | 37.4 | 0.247 | 0.065 |
| SwiftVR | SwiftVR (8-frame chunks) | 32.05 | 0.9286 | 0.1038 | 0.1141 | 2.33 | 2.43 | 61.5 | 0.372 | 0.021 |
| Kandinsky 6.0 VSR 2.0 | Kandinsky 6.0 VSR 2.0 | 31.25 | 0.9234 | 0.1295 | 0.1259 | 2.45 | 1.22 | 55.0 | 0.289 | 0.76 |
| SeedVR2 | SeedVR2 3B | 34.88 | 0.9444 | 0.1335 | 0.1379 | 2.00 | 1.80 | 56.3 | 0.317 | 0.37 |
| InfVSR | InfVSR | 29.90 | 0.9164 | 0.1624 | 0.1415 | 3.24 | 1.97 | 63.5 | 0.421 | 1.63 |
| FlashVSR+ | FlashVSR+ Base | 29.20 | 0.8582 | 0.2097 | 0.1757 | 4.02 | 2.57 | **65.0** | **0.429** | 0.13 |
<!-- /leaderboard -->

**12.5 → 25 fps against the dropped frames** (frame interpolation; metrics on the new frames):

<!-- leaderboard experiment=vfi2x_ref -->
| model | method | PSNR-Y dB ↑ (new frames) | SSIM-Y ↑ (new frames) | LPIPS ↓ (new frames) | warp error ↓ | s / frame |
|---|---|---:|---:|---:|---:|---:|
| Frame interpolation | FILM | 38.64 | **0.9868** | **0.0135** | 0.78 | 0.039 |
| Frame interpolation | RIFE 4.26 | **38.70** | 0.9866 | 0.0140 | **0.78** | 0.004 |
| Steppe-Wan2.1 | Steppe 200M 1-step | 36.98 | 0.9785 | 0.0260 | 1.20 | 0.19 |
| Classical | ffmpeg minterpolate (MCI) | 37.14 | 0.9817 | 0.0265 | 1.01 | 0.048 |
| Steppe-Wan2.1 | Steppe 20M 1-step | 36.75 | 0.9769 | 0.0295 | 1.24 | 0.18 |
| Classical | Frame repeat | 29.75 | 0.9274 | 0.0466 | 3.19 | 0.000 |
| Classical | Linear blend | 32.57 | 0.9417 | 0.0560 | 2.37 | 0.001 |
<!-- /leaderboard -->

![faces of every model](results/figures/faces_sr2x_native.jpg)

More overview figures: [faces vs ground truth](results/figures/faces_sr2x_ref.jpg) ·
[fidelity vs perception](results/figures/chart_fidelity_vs_perception.png) ·
[temporal stability](results/figures/chart_warp_error.png) · [speed](results/figures/chart_speed.png) · crops
[wide](results/figures/crops_sr2x_native_wide.jpg) · [spin](results/figures/crops_sr2x_native_spin.jpg) ·
[pan](results/figures/crops_sr2x_native_pan.jpg) · [closeup](results/figures/crops_sr2x_native_closeup.jpg)

## Protocol

Every model is run on four 49-frame clips (`wide`, `spin`, `pan`, `closeup`; see [`bench/clips.json`](bench/clips.json)):

| experiment | input → output | reference | what it answers |
|---|---|---|---|
| `sr2x_native` | 640x480 → 1280x960 | none | the real use case: what does the model do to this video? Scored with back-projection consistency, sharpness (hff), temporal stability and no-reference IQA (NIQE, MUSIQ, CLIP-IQA). |
| `sr2x_ref` | 320x240 (bicubic-downscaled) → 640x480 | original frames | fidelity: PSNR-Y, SSIM-Y, LPIPS, DISTS, ΔE00 against the frames the input came from |
| `vfi2x_ref` | 12.5 fps (every 2nd frame) → 25 fps | dropped frames | frame interpolation, for models that do it |
| `st2x_native` | 640x480 @ 25 fps → 1280x960 @ 50 fps | none | combined space + time demo (one clip) |

Classical baselines (bicubic, Lanczos, frame repeat, linear blend, ffmpeg `minterpolate`) are produced by the
harness and appear in every model's tables.

## Running

Works on Linux, Windows and macOS. Requires [`uv`](https://docs.astral.sh/uv/) and FFmpeg (`ffmpeg` and `ffprobe`
on `PATH`). Bulky intermediate frames go to `work/` (git-ignored: ~10 GB for every Steppe run, ~25 GB for all
models), and each model's downloads to its own git-ignored `models/<model>/.cache/` (up to ~19 GB, ~80 GB in all; each `.venv` adds 4-6 GB).

| | install |
|---|---|
| Windows (PowerShell) | `winget install astral-sh.uv` and `winget install Gyan.FFmpeg`, then open a new terminal |
| macOS | `brew install uv ffmpeg` |
| Debian / Ubuntu | `curl -LsSf https://astral.sh/uv/install.sh \| sh` and `sudo apt install ffmpeg` |

The same commands work in bash and PowerShell, run from the repository root:

```bash
cd bench
uv sync
uv run python prepare.py          # cut the clips, build inputs + ground truth into work/inputs
uv run python baselines.py        # bicubic / Lanczos / repeat / blend / minterpolate
cd ../models/steppe-wan2.1
uv sync                           # CPU build of torch (the one the report card was made with)
uv run python run_all.py          # all Steppe runs; `uv run python run_all.py native ref` runs single stages
cd ../../bench
uv run python evaluate.py         # metrics -> models/*/results/
uv run python figures.py --group steppe-wan2.1 --default steppe-200M-1step   # crops, charts, videos
uv run python tables.py ../models/steppe-wan2.1/README.md                    # refresh the report card tables
```

**NVIDIA GPU (Linux or Windows):** the Steppe environment also has a CUDA 12.8 build of torch. Sync it once, then
use `--no-sync` so `uv run` does not switch back to the CPU build:

```bash
cd models/steppe-wan2.1
uv sync --no-group cpu --group cu128
uv run --no-sync python run_all.py            # --device auto picks CUDA; ~19 min on an RTX 4090 Laptop GPU
cd ../../bench
uv run python evaluate.py --run cuda          # tables -> models/*/results/cuda/, next to the report's CPU run
```

On CUDA the 1280x960 decodes use 3x3 tiles (~7 GB of VRAM) instead of the CPU's 2x2 (`--tile-grid`), and the
640x480 decodes, untiled, peak at ~9.4 GB allocated (~12 GB reserved by PyTorch), so a 16 GB card is comfortable.
On Windows, running out of VRAM does not fail: the driver silently spills into system memory and the run gets
several times slower, which shows up as outliers in the `*_seconds` and `*_peak_vram_gb` fields of the sidecars.

The runner picks the VAE precision itself (`--vae-dtype auto`): bfloat16 on CUDA, and on the CPU only when it has
native bf16 kernels (AVX-512 BF16 / AMX). Otherwise it uses float32, which is faster there than emulated bf16. The
report card shows the two give the same quality. Runs that already have an output are skipped, so an interrupted
`run_all.py` resumes where it stopped. Every output's JSON sidecar records the OS, device, GPU and precision.
Re-running `evaluate.py` and `tables.py` on your own outputs rewrites the numbers in `models/*/results/` and in the
report card tables; `evaluate.py --run <name>` writes to `models/*/results/<name>/` instead and leaves the report's
numbers alone. The report's prose was written for the CPU run described in its header; §9 of the Steppe report card
compares it with a GPU run.

### The other models (GPU)

Every other model folder runs the same way. Their environments install the CUDA 12.8 build of torch on Linux and
Windows (the PyPI build on macOS); they were run on an NVIDIA RTX 4090 Laptop GPU (16 GB) under Windows 11. Each
runner downloads its pinned weights (and, where the model has no pip package, clones its code at a pinned commit)
into the model folder's git-ignored `.cache/`:

```bash
cd models/<model>
uv sync
uv run python run.py              # sr2x_native + sr2x_ref (frame-interpolation: vfi2x_ref), all clips
cd ../../bench
uv run python evaluate.py --groups <model>
uv run python figures.py --group <model> --default <method>
uv run python tables.py ../models/<model>/README.md
uv run python compare.py          # cross-model leaderboards + overview figures -> results/, tables in this README
```

`models/shared/benchio.py` is the small I/O and timing helper the runners share (not a model). Sizes of the
downloads and per-model specifics (padding, tiling, offloading) are in each report card.

## Adding a model

1. `models/<name>/` with its own `pyproject.toml` (pin versions and model revisions) and a runner that reads
   `work/inputs/<experiment>/<clip>/input.npy` + `meta.json` and writes
   `work/outputs/<name>/<experiment>/<clip>/<method>.npy` (same `[T, H, W, 3] uint8` layout, `target_size` /
   `target_frames` from `meta.json`) plus a `<method>.json` sidecar with `seconds_total` and phase timings.
2. `bench/evaluate.py` picks the outputs up automatically and writes `models/<name>/results/<experiment>.csv|json`.
3. Write `models/<name>/README.md` as the report card, add a row to the table above and the model to `MODELS` in
   `bench/compare.py` (its default method first).
