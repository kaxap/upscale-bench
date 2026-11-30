# 2x spatial, full-reference: 320x240 (downscaled) -> 640x480, scored against the original 480p frames

Mean over the clips; best real method per column in bold; controls are not ranked.

| model | method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ | CLIP-IQA ↑ | s / frame |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Swin2SR | Swin2SR classical x2 | **48.30** | **0.9955** | **0.0128** | **0.0251** | **0.34** | 0.73 | 47.6 | 0.276 | 0.43 |
| Wan2.1 VAE upscale2x | Wan2.1 VAE upscale2x (per frame) | 39.11 | 0.9744 | 0.0354 | 0.0500 | 1.25 | 1.25 | 46.1 | 0.238 | 0.20 |
| Classical | Lanczos | 44.25 | 0.9918 | 0.0383 | 0.0486 | 0.44 | 0.71 | 40.6 | 0.262 | 0.003 |
| Classical | Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | 0.69 | 38.8 | 0.252 | 0.002 |
| Steppe-Wan2.1 | Steppe 200M 1-step | 36.08 | 0.9629 | 0.0441 | 0.0663 | 1.39 | 1.52 | 48.1 | 0.260 | 0.18 |
| Steppe-Wan2.1 | Wan VAE round-trip + Lanczos *(control)* | 39.03 | 0.9768 | 0.0522 | 0.0716 | 1.12 | 1.17 | 40.1 | 0.263 | 0.087 |
| Steppe-Wan2.1 | Steppe 20M 1-step | 35.36 | 0.9567 | 0.0567 | 0.0874 | 1.53 | 1.71 | 45.5 | 0.247 | 0.17 |
| Swin2SR | Swin2SR real-world x4 (→Lanczos) | 42.39 | 0.9872 | 0.0691 | 0.0979 | 1.07 | 0.73 | 56.9 | 0.268 | 0.47 |
| Real-ESRGAN | Real-ESRGAN x2plus | 38.63 | 0.9737 | 0.0763 | 0.0980 | 1.39 | 1.18 | 53.8 | 0.228 | 0.031 |
| SD x2 latent upscaler | SD x2 latent upscaler | 33.72 | 0.9338 | 0.0878 | 0.1046 | 1.98 | 2.06 | 44.7 | 0.257 | 0.92 |
| LTX-Video spatial upscaler | LTX VAE round-trip + Lanczos *(control)* | 36.17 | 0.9632 | 0.0889 | 0.1183 | 1.33 | 0.97 | 37.6 | 0.254 | 0.026 |
| Real-ESRGAN | Real-ESRGAN x4plus (4x→Lanczos) | 38.70 | 0.9748 | 0.0951 | 0.1222 | 1.60 | 1.17 | 59.7 | 0.395 | 0.14 |
| SeedVR2 | SeedVR2 7B (fp8) | 36.51 | 0.9554 | 0.1029 | 0.1188 | 1.86 | 1.91 | 50.8 | 0.261 | 0.42 |
| LTX-Video spatial upscaler | LTX-Video spatial upscaler | 34.54 | 0.9547 | 0.1034 | 0.1365 | 1.54 | 0.95 | 37.4 | 0.247 | 0.065 |
| SwiftVR | SwiftVR (8-frame chunks) | 32.05 | 0.9286 | 0.1038 | 0.1141 | 2.33 | 2.43 | 61.5 | 0.372 | 0.021 |
| SwiftVR | SwiftVR | 32.19 | 0.9302 | 0.1063 | 0.1153 | 2.31 | 2.38 | 60.9 | 0.364 | 0.029 |
| Kandinsky 6.0 VSR 2.0 | Kandinsky 6.0 VSR 2.0 | 31.25 | 0.9234 | 0.1295 | 0.1259 | 2.45 | 1.22 | 55.0 | 0.289 | 0.76 |
| SeedVR2 | SeedVR2 3B | 34.88 | 0.9444 | 0.1335 | 0.1379 | 2.00 | 1.80 | 56.3 | 0.317 | 0.37 |
| InfVSR | InfVSR | 29.90 | 0.9164 | 0.1624 | 0.1415 | 3.24 | 1.97 | 63.5 | 0.421 | 1.63 |
| Swin2SR | Swin2SR compressed x4 (→Lanczos) | 36.52 | 0.9615 | 0.1799 | 0.2168 | 2.68 | **0.68** | 56.6 | 0.308 | 0.50 |
| FlashVSR+ | FlashVSR+ Turbo | 31.68 | 0.8802 | 0.1843 | 0.1657 | 3.28 | 2.31 | 63.6 | 0.396 | 0.11 |
| FlashVSR+ | FlashVSR+ Base | 29.20 | 0.8582 | 0.2097 | 0.1757 | 4.02 | 2.57 | **65.0** | **0.429** | 0.13 |
| Wan2.1 VAE upscale2x | Wan2.1 VAE upscale2x (video latents) *(control)* | 26.17 | 0.6655 | 0.2409 | 0.3750 | 12.79 | 8.40 | 38.9 | 0.145 | 0.097 |
