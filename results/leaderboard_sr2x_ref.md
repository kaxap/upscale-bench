# 2x spatial, full-reference: 320x240 (downscaled) -> 640x480, scored against the original 480p frames

Mean over the clips; best real method per column in bold; controls are not ranked.

| model | method | PSNR-Y dB ↑ | SSIM-Y ↑ | LPIPS ↓ | DISTS ↓ | ΔE00 ↓ | warp error ↓ | MUSIQ ↑ | CLIP-IQA ↑ | s / frame |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BasicVSR++ | BasicVSR++ REDS (4x→Lanczos) | 47.93 | 0.9956 | **0.0082** | **0.0175** | 0.39 | 0.76 | 47.9 | 0.252 | 0.10 |
| VRT | VRT REDS (4x→Lanczos) | 48.11 | **0.9956** | 0.0091 | 0.0184 | 0.38 | 0.76 | 48.1 | 0.256 | 2.19 |
| EDVR | EDVR-L (4x→Lanczos) | 47.40 | 0.9943 | 0.0104 | 0.0203 | 0.40 | 0.81 | 48.0 | 0.257 | 0.33 |
| BasicVSR | BasicVSR REDS (4x→Lanczos) | 47.52 | 0.9947 | 0.0111 | 0.0197 | 0.40 | 0.77 | 47.8 | 0.255 | 0.075 |
| Swin2SR | Swin2SR classical x2 | **48.30** | 0.9955 | 0.0128 | 0.0251 | **0.34** | 0.73 | 47.6 | 0.276 | 0.43 |
| BasicVSR++ | BasicVSR++ Vimeo BD (4x→Lanczos) | 46.23 | 0.9944 | 0.0144 | 0.0227 | 0.43 | 0.79 | 51.0 | 0.275 | 0.11 |
| Low-band swap (post-processing) | Stream-DiffVSR (4x→Lanczos) → low band from Lanczos (wl1) | 45.56 | 0.9916 | 0.0145 | 0.0216 | 0.55 | 1.04 | 44.6 | 0.201 | 1.87 |
| VRT | VRT Vimeo BD (4x→Lanczos) | 45.64 | 0.9943 | 0.0153 | 0.0221 | 0.43 | 0.78 | 51.0 | 0.273 | 2.41 |
| Low-band swap (post-processing) | Real-ESRGAN x2plus → low band from BasicVSR++ REDS (4x→Lanczos) (wl1) | 44.60 | 0.9901 | 0.0174 | 0.0296 | 0.55 | 0.98 | 49.1 | 0.235 | 0.14 |
| Low-band swap (post-processing) | Real-ESRGAN x2plus → low band from Lanczos (wl1) | 43.56 | 0.9878 | 0.0231 | 0.0329 | 0.58 | 0.97 | 46.6 | 0.223 | 0.033 |
| Low-band swap (post-processing) | SeedVR2 3B → low band from BasicVSR++ REDS (4x→Lanczos) (wl1) | 42.61 | 0.9868 | 0.0240 | 0.0422 | 0.64 | 1.08 | 52.0 | 0.283 | 0.47 |
| Low-band swap (post-processing) | SeedVR2 3B → low band from Lanczos (wl1) | 41.87 | 0.9844 | 0.0256 | 0.0415 | 0.67 | 1.07 | 50.2 | 0.268 | 0.37 |
| Low-band swap (post-processing) | SparkVSR (no keyframe) → low band from Lanczos (wl1) | 42.21 | 0.9828 | 0.0266 | 0.0549 | 0.65 | 1.00 | 48.5 | 0.265 | 0.73 |
| Stream-DiffVSR | Stream-DiffVSR (4x→Lanczos) | 43.87 | 0.9884 | 0.0271 | 0.0560 | 1.13 | 1.34 | 47.4 | 0.198 | 1.86 |
| Low-band swap (post-processing) | DOVE → low band from Lanczos (wl1) | 43.01 | 0.9863 | 0.0279 | 0.0403 | 0.59 | 0.90 | 49.1 | 0.269 | 0.80 |
| Low-band swap (post-processing) | Kandinsky 6.0 VSR 2.0 → low band from BasicVSR++ REDS (4x→Lanczos) (wl1) | 42.66 | 0.9863 | 0.0299 | 0.0422 | 0.63 | 0.93 | 45.6 | 0.243 | 0.86 |
| Low-band swap (post-processing) | SwiftVR (8-frame chunks) → low band from BasicVSR++ REDS (4x→Lanczos) (wl1) | 41.48 | 0.9826 | 0.0304 | 0.0532 | 0.65 | 1.18 | 54.7 | 0.300 | 0.13 |
| Low-band swap (post-processing) | SwiftVR (8-frame chunks) → low band from Lanczos (wl1) | 40.93 | 0.9803 | 0.0321 | 0.0535 | 0.67 | 1.17 | 53.7 | 0.288 | 0.023 |
| Wan2.1 VAE upscale2x | Wan2.1 VAE upscale2x (per frame) | 39.11 | 0.9744 | 0.0354 | 0.0500 | 1.25 | 1.25 | 46.1 | 0.238 | 0.20 |
| Low-band swap (post-processing) | Kandinsky 6.0 VSR 2.0 → low band from Lanczos (wl1) | 41.75 | 0.9836 | 0.0358 | 0.0463 | 0.66 | 0.92 | 43.1 | 0.235 | 0.76 |
| Classical | Lanczos | 44.25 | 0.9918 | 0.0383 | 0.0486 | 0.44 | 0.71 | 40.6 | 0.262 | 0.003 |
| Classical | Bicubic | 43.52 | 0.9908 | 0.0397 | 0.0544 | 0.44 | 0.69 | 38.8 | 0.252 | 0.002 |
| Steppe-Wan2.1 | Steppe 200M 1-step | 36.08 | 0.9629 | 0.0441 | 0.0663 | 1.39 | 1.52 | 48.1 | 0.260 | 0.18 |
| SPAN (2xNomosUni) | SPAN 2x NomosUni (multi-JPEG) | 38.81 | 0.9827 | 0.0483 | 0.0882 | 1.56 | 1.04 | 48.3 | 0.290 | 0.011 |
| Low-band swap (post-processing) | InfVSR → low band from Lanczos (wl1) | 41.20 | 0.9788 | 0.0490 | 0.0623 | 0.69 | 1.20 | 53.5 | 0.308 | 1.63 |
| Steppe-Wan2.1 | Wan VAE round-trip + Lanczos *(control)* | 39.03 | 0.9768 | 0.0522 | 0.0716 | 1.12 | 1.17 | 40.1 | 0.263 | 0.087 |
| Steppe-Wan2.1 | Steppe 20M 1-step | 35.36 | 0.9567 | 0.0567 | 0.0874 | 1.53 | 1.71 | 45.5 | 0.247 | 0.17 |
| Swin2SR | Swin2SR real-world x4 (→Lanczos) | 42.39 | 0.9872 | 0.0691 | 0.0979 | 1.07 | 0.73 | 56.9 | 0.268 | 0.47 |
| Low-band swap (post-processing) | SeedVR2 3B → low band from Lanczos (wl2) | 38.02 | 0.9626 | 0.0746 | 0.1039 | 1.05 | 1.40 | 56.9 | 0.387 | 0.37 |
| ATD (4xRealWebPhoto) | ATD 4x RealWebPhoto (→Lanczos) | 39.47 | 0.9808 | 0.0750 | 0.1118 | 1.49 | 1.01 | 58.5 | 0.451 | 1.35 |
| Real-ESRGAN | Real-ESRGAN x2plus | 38.63 | 0.9737 | 0.0763 | 0.0980 | 1.39 | 1.18 | 53.8 | 0.228 | 0.031 |
| Low-band swap (post-processing) | FlashVSR+ Base → low band from Lanczos (wl1) | 39.56 | 0.9609 | 0.0792 | 0.1046 | 0.96 | 1.39 | 53.2 | 0.326 | 0.13 |
| SD x2 latent upscaler | SD x2 latent upscaler | 33.72 | 0.9338 | 0.0878 | 0.1046 | 1.98 | 2.06 | 44.7 | 0.257 | 0.92 |
| LTX-Video spatial upscaler | LTX VAE round-trip + Lanczos *(control)* | 36.17 | 0.9632 | 0.0889 | 0.1183 | 1.33 | 0.97 | 37.6 | 0.254 | 0.026 |
| Low-band swap (post-processing) | Real-ESRGAN x2plus → low band from BasicVSR++ REDS (4x→Lanczos) after 1xDeH264 clean-up (wl1) | 39.59 | 0.9744 | 0.0916 | 0.1071 | 1.79 | 1.18 | 53.3 | 0.321 | 0.20 |
| Low-band swap (post-processing) | SeedVR2 3B → low band from BasicVSR++ REDS (4x→Lanczos) after 1xDeH264 clean-up (wl1) | 38.84 | 0.9711 | 0.0923 | 0.1067 | 1.84 | 1.27 | 55.7 | 0.384 | 0.53 |
| DOVE | DOVE | 34.63 | 0.9571 | 0.0927 | 0.0986 | 1.83 | 1.24 | 57.5 | 0.344 | 0.80 |
| Real-ESRGAN | Real-ESRGAN x4plus (4x→Lanczos) | 38.70 | 0.9748 | 0.0951 | 0.1222 | 1.60 | 1.17 | 59.7 | 0.395 | 0.14 |
| SparkVSR | SparkVSR (no keyframe) | 34.61 | 0.9492 | 0.1015 | 0.1139 | 1.84 | 1.37 | 57.2 | 0.330 | 0.73 |
| SeedVR2 | SeedVR2 7B (fp8) | 36.51 | 0.9554 | 0.1029 | 0.1188 | 1.86 | 1.91 | 50.8 | 0.261 | 0.42 |
| LTX-Video spatial upscaler | LTX-Video spatial upscaler | 34.54 | 0.9547 | 0.1034 | 0.1365 | 1.54 | 0.95 | 37.4 | 0.247 | 0.065 |
| SwiftVR | SwiftVR (8-frame chunks) | 32.05 | 0.9286 | 0.1038 | 0.1141 | 2.33 | 2.43 | 61.5 | 0.372 | 0.021 |
| SwiftVR | SwiftVR | 32.19 | 0.9302 | 0.1063 | 0.1153 | 2.31 | 2.38 | 60.9 | 0.364 | 0.029 |
| RealBasicVSR | RealBasicVSR w/o GAN (4x→Lanczos) | 36.96 | 0.9745 | 0.1083 | 0.1110 | 1.92 | 0.70 | 61.7 | 0.312 | 0.083 |
| Low-band swap (post-processing) | SeedVR2 3B → low band from Lanczos (wl3) | 36.13 | 0.9485 | 0.1145 | 0.1316 | 1.47 | 1.64 | 56.7 | 0.354 | 0.37 |
| Kandinsky 6.0 VSR 2.0 | Kandinsky 6.0 VSR 2.0 | 31.25 | 0.9234 | 0.1295 | 0.1259 | 2.45 | 1.22 | 55.0 | 0.289 | 0.76 |
| SeedVR2 | SeedVR2 3B | 34.88 | 0.9444 | 0.1335 | 0.1379 | 2.00 | 1.80 | 56.3 | 0.317 | 0.37 |
| SparkVSR | SparkVSR, BasicVSR++ keyframe | 33.36 | 0.9265 | 0.1418 | 0.1287 | 2.02 | 1.54 | 57.6 | 0.345 | 0.75 |
| InfVSR | InfVSR | 29.90 | 0.9164 | 0.1624 | 0.1415 | 3.24 | 1.97 | 63.5 | 0.421 | 1.63 |
| BasicVSR++ | BasicVSR++ REDS (4x→Lanczos) after 1xDeH264 clean-up | 38.31 | 0.9499 | 0.1686 | 0.1415 | 1.94 | 1.38 | 53.8 | 0.453 | 0.17 |
| RealBasicVSR | RealBasicVSR (4x→Lanczos) | 36.26 | 0.9438 | 0.1725 | 0.1643 | 1.97 | 1.56 | 66.7 | **0.557** | 0.082 |
| Swin2SR | Swin2SR compressed x4 (→Lanczos) | 36.52 | 0.9615 | 0.1799 | 0.2168 | 2.68 | **0.68** | 56.6 | 0.308 | 0.50 |
| FlashVSR+ | FlashVSR+ Turbo | 31.68 | 0.8802 | 0.1843 | 0.1657 | 3.28 | 2.31 | 63.6 | 0.396 | 0.11 |
| FlashVSR+ | FlashVSR+ Base | 29.20 | 0.8582 | 0.2097 | 0.1757 | 4.02 | 2.57 | 65.0 | 0.429 | 0.13 |
| Low-band swap (post-processing) | STAR (light degradation) → low band from Lanczos (wl1) | 33.17 | 0.9076 | 0.2190 | 0.1648 | 1.25 | 2.22 | 60.4 | 0.394 | 20.84 |
| Wan2.1 VAE upscale2x | Wan2.1 VAE upscale2x (video latents) *(control)* | 26.17 | 0.6655 | 0.2409 | 0.3750 | 12.79 | 8.40 | 38.9 | 0.145 | 0.097 |
| STAR | STAR (light degradation) | 25.56 | 0.7385 | 0.3627 | 0.2332 | 4.20 | 4.32 | **67.6** | 0.506 | 20.83 |
