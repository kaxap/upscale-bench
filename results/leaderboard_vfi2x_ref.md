# 2x temporal (frame interpolation), full-reference: every 2nd frame (12.5 fps) -> 25 fps, scored against the dropped frames

Mean over the clips; best real method per column in bold; controls are not ranked.

| model | method | PSNR-Y dB ↑ (new frames) | SSIM-Y ↑ (new frames) | LPIPS ↓ (new frames) | warp error ↓ | s / frame |
|---|---|---:|---:|---:|---:|---:|
| Frame interpolation | FILM | 38.64 | **0.9868** | **0.0135** | 0.78 | 0.039 |
| Frame interpolation | RIFE 4.26 | **38.70** | 0.9866 | 0.0140 | **0.78** | 0.004 |
| Steppe-Wan2.1 | Steppe 200M 1-step | 36.98 | 0.9785 | 0.0260 | 1.20 | 0.19 |
| Classical | ffmpeg minterpolate (MCI) | 37.14 | 0.9817 | 0.0265 | 1.01 | 0.048 |
| Steppe-Wan2.1 | Steppe 20M 1-step | 36.75 | 0.9769 | 0.0295 | 1.24 | 0.18 |
| Classical | Frame repeat | 29.75 | 0.9274 | 0.0466 | 3.19 | 0.000 |
| Classical | Linear blend | 32.57 | 0.9417 | 0.0560 | 2.37 | 0.001 |
