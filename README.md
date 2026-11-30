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

| model | task | verdict on the benchmark video | report card |
|---|---|---|---|
| [TensorForger/Steppe-Wan2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1) | generative 2x latent upscaler (space and time) for Wan 2.1 VAE latents | **not recommended**: adds texture, but ruins the small faces, flickers ~2x, is less faithful than Lanczos (36.1 vs 44.3 dB) and costs 14 CPU-s per 1280x960 frame; frame interpolation ≈ ffmpeg `minterpolate` | [models/steppe-wan2.1](models/steppe-wan2.1/README.md) |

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

Requires [`uv`](https://docs.astral.sh/uv/) and `ffmpeg`. Bulky intermediate frames go to `work/` (git-ignored).

```bash
cd bench && uv sync && uv run python prepare.py && uv run python baselines.py   # inputs + baselines
cd ../models/steppe-wan2.1 && uv sync && ./run_all.sh                           # model outputs
cd ../../bench && uv run python evaluate.py                                     # metrics -> models/*/results/
uv run python figures.py --group steppe-wan2.1 --default steppe-200M-1step      # figures + videos
```

## Adding a model

1. `models/<name>/` with its own `pyproject.toml` (pin versions and model revisions) and a runner that reads
   `work/inputs/<experiment>/<clip>/input.npy` + `meta.json` and writes
   `work/outputs/<name>/<experiment>/<clip>/<method>.npy` (same `[T, H, W, 3] uint8` layout, `target_size` /
   `target_frames` from `meta.json`) plus a `<method>.json` sidecar with `seconds_total` and phase timings.
2. `bench/evaluate.py` picks the outputs up automatically and writes `models/<name>/results/<experiment>.csv|json`.
3. Write `models/<name>/README.md` as the report card and add a row to the table above.
