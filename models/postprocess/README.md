# Post-processing: the wavelet low-band swap

Not a model: an experiment that rewrites other models' outputs. Generative upscalers add convincing detail but
redraw the content (faces, colours, shapes) and flicker. The swap keeps only the **finest wavelet octave** of a
model's output, the detail that the input cannot contain at its resolution, and takes **everything coarser** from a
faithful reference: the Lanczos-upscaled input, or the output of a faithful video model such as BasicVSR++.

```
output' = output - lowband_k(output) + lowband_k(reference)
lowband_k = k a-trous passes of a 3x3 binomial blur with dilation 1, 2, ..., 2^(k-1) (replicate padding)
```

It is the "wavelet colour fix" of StableSR, SeedVR and DOVE (there with k = 5, so only colour and large-scale shading
come from the input) applied at k = 1-3, so that shapes are corrected too. It costs 0.01-0.02 s per 1280x960 frame on
the CPU.

| method | low band from |
|---|---|
| `<source>+wl<k>` | the Lanczos-upscaled input |
| `<source>+wl<k>@<base>` | another model's output (`--base group/method`), e.g. `@basicvsrpp-reds4` |

## Results

The numbers, next to each source model, are in the main README's
[Improving the results](../../README.md#improving-the-results) table, and every post-processed output is in the full
leaderboards in [`results/`](../../results/). In short, at k = 1:

- Against ground truth every generative model gets 2.5-5x closer (LPIPS: SeedVR2 0.134 → 0.026, Kandinsky
  0.130 → 0.036, DOVE 0.093 → 0.028) and keeps its sharpness (hff unchanged).
- Flicker drops by about half for SeedVR2, SwiftVR, InfVSR and FlashVSR+ (warp error 1.70-2.13 → 0.96-1.16).
- Several outputs then beat Lanczos on LPIPS (0.038); Real-ESRGAN x2plus on BasicVSR++'s low band reaches 0.017 with
  10x Lanczos's high-frequency energy (4x BasicVSR++'s). Nothing beats BasicVSR++ itself (0.008).
- Larger k keeps more of the model's own structure and loses the gain quickly (SeedVR2: LPIPS 0.026 at k = 1, 0.075
  at k = 2, 0.115 at k = 3).
- What it cannot undo: invented fine detail (eye-liner, jewellery outlines, skin texture) stays, now on the input's
  face, and the input's compression blocks come back with its coarse bands. No-reference scores (MUSIQ, NIQE) fall back
  towards Lanczos's.
- On the real video the back-projection score improves largely by construction (the coarse bands are the input's);
  the ground-truth columns are the independent test.

Figures: [faces against ground truth](../../results/figures/improvements_faces_sr2x_ref.jpg) ·
[faces on the real video](../../results/figures/improvements_faces_sr2x_native.jpg)

## How it was run

Run the source models first; then (CPU is enough):

```bash
cd models/postprocess
uv sync
uv run python run.py --device cpu --levels 1 --sources seedvr2/seedvr2-3b kandinsky6-vsr/kandinsky6-vsr \
    infvsr/infvsr flashvsr-plus/flashvsr-plus-base swiftvr/swiftvr-clip8 realesrgan/realesrgan-x2plus dove/dove \
    sparkvsr/sparkvsr
uv run python run.py --device cpu --levels 2 3 --sources seedvr2/seedvr2-3b
uv run python run.py --device cpu --levels 1 --base basicvsrpp/basicvsrpp-reds4 --sources seedvr2/seedvr2-3b \
    realesrgan/realesrgan-x2plus swiftvr/swiftvr-clip8 kandinsky6-vsr/kandinsky6-vsr
cd ../../bench
uv run python evaluate.py --groups postprocess
```
