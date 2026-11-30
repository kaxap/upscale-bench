# 2x spatial on the real 480p video (640x480 -> 1280x960)

Mean over the clips; best real method per column in bold; controls are not ranked.

| model | method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | s / frame | peak VRAM GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Swin2SR | Swin2SR classical x2 | **63.80** | **0.08** | 0.76 | 0.038 | 7.11 | 36.6 | 0.210 | 1.85 | 3.5 |
| Classical | Lanczos | 57.29 | 0.11 | 0.73 | 0.024 | 7.76 | 32.7 | 0.208 | 0.013 | – |
| Classical | Bicubic | 55.49 | 0.12 | 0.71 | 0.022 | 7.77 | 31.7 | 0.207 | 0.010 | – |
| Swin2SR | Swin2SR real-world x4 (→Lanczos) | 45.93 | 0.88 | 0.67 | 0.041 | 8.16 | 44.7 | 0.254 | 2.01 | 3.5 |
| Wan2.1 VAE upscale2x | Wan2.1 VAE upscale2x (per frame) | 45.17 | 0.81 | 1.15 | 0.283 | 6.41 | 35.8 | 0.176 | 0.34 | 8.7 |
| Steppe-Wan2.1 | Wan VAE round-trip + Lanczos *(control)* | 44.11 | 0.79 | 1.05 | 0.036 | 7.79 | 32.6 | 0.193 | 0.23 | 9.0 |
| Real-ESRGAN | Real-ESRGAN x4plus (4x→Lanczos) | 43.22 | 1.21 | 1.06 | 0.186 | 6.60 | 46.1 | 0.287 | 0.65 | 2.4 |
| Real-ESRGAN | Real-ESRGAN x2plus | 42.56 | 1.13 | 1.06 | 0.243 | 6.71 | 41.6 | 0.204 | 0.13 | 0.6 |
| Steppe-Wan2.1 | Steppe 200M 1-step | 40.88 | 0.94 | 1.37 | 0.187 | 7.18 | 38.0 | 0.192 | 0.88 | 8.2 |
| Steppe-Wan2.1 | Steppe 20M 1-step | 40.06 | 1.05 | 1.53 | 0.191 | 7.17 | 35.2 | 0.196 | 0.84 | 8.2 |
| SeedVR2 | SeedVR2 7B (fp8) | 39.34 | 1.37 | 1.73 | 0.198 | 6.68 | 41.9 | 0.182 | 1.56 | 9.1 |
| LTX-Video spatial upscaler | LTX VAE round-trip + Lanczos *(control)* | 39.32 | 1.04 | 0.83 | 0.022 | 8.60 | 31.3 | 0.213 | 0.12 | 8.4 |
| Swin2SR | Swin2SR compressed x4 (→Lanczos) | 39.13 | 2.52 | **0.63** | 0.029 | 9.42 | 44.0 | 0.322 | 2.00 | 4.0 |
| SD x2 latent upscaler | SD x2 latent upscaler | 38.93 | 1.45 | 1.77 | 0.371 | 7.02 | 34.1 | 0.209 | 1.64 | 4.1 |
| SeedVR2 | SeedVR2 3B | 38.44 | 1.40 | 1.70 | 0.206 | 6.39 | 47.0 | 0.201 | 1.39 | 9.6 |
| LTX-Video spatial upscaler | LTX-Video spatial upscaler | 37.62 | 1.24 | 1.01 | 0.062 | 8.48 | 29.4 | 0.244 | 0.18 | 8.9 |
| SwiftVR | SwiftVR | 34.82 | 1.99 | 1.89 | 0.266 | 6.09 | 53.7 | 0.305 | 2.38 | 15.4 |
| FlashVSR+ | FlashVSR+ Turbo | 34.77 | 2.97 | 1.89 | 0.293 | 4.89 | 57.5 | 0.377 | 0.75 | 9.0 |
| SwiftVR | SwiftVR (8-frame chunks) | 34.64 | 2.01 | 1.95 | 0.268 | 6.05 | 54.4 | 0.306 | 0.10 | 12.8 |
| Kandinsky 6.0 VSR 2.0 | Kandinsky 6.0 VSR 2.0 | 33.55 | 2.01 | 1.09 | 0.287 | 6.74 | 49.7 | 0.252 | 6.79 | 11.0 |
| FlashVSR+ | FlashVSR+ Base | 32.59 | 3.28 | 2.06 | 0.315 | 4.92 | 58.1 | **0.402** | 0.97 | 7.7 |
| InfVSR | InfVSR | 30.96 | 3.03 | 2.13 | 0.250 | **4.64** | **59.3** | 0.355 | 1.97 | 9.8 |
| Wan2.1 VAE upscale2x | Wan2.1 VAE upscale2x (video latents) *(control)* | 29.20 | 9.33 | 8.31 | 0.936 | 13.12 | 27.7 | 0.180 | 0.23 | 9.2 |
