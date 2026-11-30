# Benchmark video

`yuka-fukuda-esmeralda-variation_480p.mp4` is the main benchmark video for every model in this repository: a single
continuous stage recording of a ballet variation (Esmeralda), supplied by the repository owner.

| property | value |
|---|---|
| sha256 | `c022f627e733433cd8fe271f6569c6d7108875a1ca14133a75ab43757d61237f` |
| container / size | MP4, 4.34 MB |
| video | H.264 Main, 640x480 (4:3), 25 fps progressive, yuv420p, BT.709 limited range, 2875 frames, 115.0 s |
| video bitrate | 170 kb/s (very low for 640x480: visible blocking and smearing) |
| audio | AAC-LC stereo 44.1 kHz, 128 kb/s (ignored by the benchmark) |
| cuts | none: one camera, slow zooms and pans |

## What the content looks like to an upscaler

* **Much softer than its pixel count.** Downscaling a frame by 2x and scaling it back up with bicubic gives
  42.7 dB PSNR-Y against the original (mean over 115 frames, one per second); real 480p footage usually
  gives 30–35 dB. Only 0.16 % of the luma energy is above 0.25 cycles/pixel. The frames hold roughly 320x240 worth
  of real detail; the rest is upsampling blur plus compression noise.
* **Mean hff 0.16** on Steppe's absolute sharpness scale (Immerkaer luma noise, quantile-mapped on ReLAION
  photos), against the 0.9 that Steppe targets by default.
* **Hard cases for generative upscalers:** small faces (the soloist's face is ~10–20 px tall, the seated
  corps de ballet ~8 px), saturated red tulle (chroma is 4:2:0 and starved by the bitrate), fast turns with motion
  blur, and a dark, low-contrast carved backdrop.

## Clips used by the harness

The full video is 2875 frames; the CPU-only runs score four 49-frame clips (1.96 s each; Wan VAE needs
1 + 4k frames) picked to cover the different kinds of content. Defined in [`bench/clips.json`](../bench/clips.json).

| clip | source frames | time | content |
|---|---|---|---|
| `wide` | 350–398 | 0:14.0 | widest framing: the full stage, soloist small in the centre (face ~10 px tall), seated corps de ballet at both edges, carved backdrop |
| `spin` | 1150–1198 | 0:46.0 | pirouette, medium-wide: strong motion blur on the tutu and arms; seated dancers and a male dancer behind |
| `pan` | 2250–2298 | 1:30.0 | highest-motion part of the video: travelling steps with the camera panning, whole background moving |
| `closeup` | 2525–2573 | 1:41.0 | frontal view, slow movement: the clearest look at the soloist's face (~15 px tall), bodice embroidery and tambourine. A medium shot, not a true close-up; the name is kept for brevity |

The frame-interpolation experiment uses 97 frames from the same start points.
