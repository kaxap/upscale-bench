# 2x spatial on the real 480p video (640x480 -> 1280x960)

Mean over the clips; best real method per column in bold; controls are not ranked.

| model | method | back-proj. PSNR-Y dB ↑ | back-proj. ΔE00 ↓ | warp error ↓ | hff | NIQE ↓ | MUSIQ ↑ | CLIP-IQA ↑ | s / frame | peak VRAM GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VRT | VRT REDS (4x→Lanczos) | **65.15** | **0.06** | 0.79 | 0.060 | 6.75 | 36.5 | 0.196 | 7.67 | 8.5 |
| BasicVSR | BasicVSR REDS (4x→Lanczos) | 64.82 | 0.06 | 0.80 | 0.067 | 6.61 | 36.6 | 0.203 | 0.37 | 8.3 |
| BasicVSR++ | BasicVSR++ REDS (4x→Lanczos) | 64.35 | 0.07 | 0.78 | 0.066 | 6.62 | 36.3 | 0.199 | 1.08 | 4.5 |
| EDVR | EDVR-L (4x→Lanczos) | 64.03 | 0.07 | 0.82 | 0.059 | 6.72 | 36.7 | 0.199 | 1.51 | 5.5 |
| Swin2SR | Swin2SR classical x2 | 63.80 | 0.08 | 0.76 | 0.038 | 7.11 | 36.6 | 0.210 | 1.85 | 3.5 |
| Classical | Lanczos | 57.29 | 0.11 | 0.73 | 0.024 | 7.76 | 32.7 | 0.208 | 0.013 | – |
| BasicVSR++ | BasicVSR++ Vimeo BD (4x→Lanczos) | 56.14 | 0.13 | 0.81 | 0.064 | 6.42 | 39.0 | 0.202 | 1.01 | 4.5 |
| VRT | VRT Vimeo BD (4x→Lanczos) | 56.04 | 0.14 | 0.81 | 0.064 | 6.39 | 38.7 | 0.204 | 8.18 | 10.4 |
| Classical | Bicubic | 55.49 | 0.12 | 0.71 | 0.022 | 7.77 | 31.7 | 0.207 | 0.010 | – |
| Low-band swap (post-processing) | Real-ESRGAN x2plus → low band from BasicVSR++ REDS (4x→Lanczos) (wl1) | 54.69 | 0.21 | 0.96 | 0.250 | 7.37 | 36.2 | 0.172 | 1.22 | – |
| Low-band swap (post-processing) | Real-ESRGAN x2plus → low band from Lanczos (wl1) | 53.41 | 0.23 | 0.95 | 0.248 | 7.68 | 34.6 | 0.175 | 0.14 | – |
| Low-band swap (post-processing) | Kandinsky 6.0 VSR 2.0 → low band from BasicVSR++ REDS (4x→Lanczos) (wl1) | 53.09 | 0.22 | 0.91 | 0.296 | 7.41 | 37.3 | 0.196 | 7.88 | – |
| Low-band swap (post-processing) | SeedVR2 3B → low band from BasicVSR++ REDS (4x→Lanczos) (wl1) | 52.76 | 0.24 | 1.04 | 0.219 | 6.92 | 38.8 | 0.189 | 2.48 | – |
| Low-band swap (post-processing) | DOVE → low band from Lanczos (wl1) | 52.48 | 0.23 | 0.88 | 0.178 | 7.30 | 39.2 | 0.185 | 4.01 | – |
| Low-band swap (post-processing) | SparkVSR (no keyframe) → low band from Lanczos (wl1) | 52.40 | 0.23 | 0.95 | 0.229 | 7.59 | 39.0 | 0.180 | 3.91 | – |
| Low-band swap (post-processing) | SwiftVR (8-frame chunks) → low band from BasicVSR++ REDS (4x→Lanczos) (wl1) | 52.06 | 0.22 | 0.97 | 0.274 | 6.77 | 43.8 | 0.202 | 1.19 | – |
| Low-band swap (post-processing) | Kandinsky 6.0 VSR 2.0 → low band from Lanczos (wl1) | 52.04 | 0.24 | 0.90 | 0.295 | 7.64 | 36.0 | 0.200 | 6.80 | – |
| Low-band swap (post-processing) | SeedVR2 3B → low band from Lanczos (wl1) | 51.70 | 0.26 | 1.03 | 0.218 | 7.12 | 37.7 | 0.192 | 1.41 | – |
| Low-band swap (post-processing) | SwiftVR (8-frame chunks) → low band from Lanczos (wl1) | 51.18 | 0.24 | 0.96 | 0.273 | 6.93 | 43.3 | 0.207 | 0.11 | – |
| Low-band swap (post-processing) | InfVSR → low band from Lanczos (wl1) | 50.75 | 0.28 | 1.16 | 0.253 | 6.19 | 46.0 | 0.238 | 1.98 | – |
| Low-band swap (post-processing) | FlashVSR+ Base → low band from Lanczos (wl1) | 49.07 | 0.30 | 1.11 | 0.312 | 6.31 | 44.3 | 0.278 | 0.98 | – |
| Swin2SR | Swin2SR real-world x4 (→Lanczos) | 45.93 | 0.88 | 0.67 | 0.041 | 8.16 | 44.7 | 0.254 | 2.01 | 3.5 |
| Wan2.1 VAE upscale2x | Wan2.1 VAE upscale2x (per frame) | 45.17 | 0.81 | 1.15 | 0.283 | 6.41 | 35.8 | 0.176 | 0.34 | 8.7 |
| Low-band swap (post-processing) | SeedVR2 3B → low band from Lanczos (wl2) | 44.48 | 0.55 | 1.25 | 0.222 | 6.66 | 44.9 | 0.247 | 1.41 | – |
| ATD (4xRealWebPhoto) | ATD 4x RealWebPhoto (→Lanczos) | 44.16 | 1.13 | 0.96 | 0.220 | 6.85 | 43.9 | 0.323 | 5.77 | 7.9 |
| Steppe-Wan2.1 | Wan VAE round-trip + Lanczos *(control)* | 44.11 | 0.79 | 1.05 | 0.036 | 7.79 | 32.6 | 0.193 | 0.23 | – |
| Real-ESRGAN | Real-ESRGAN x4plus (4x→Lanczos) | 43.22 | 1.21 | 1.06 | 0.186 | 6.60 | 46.1 | 0.287 | 0.65 | 2.4 |
| Low-band swap (post-processing) | Real-ESRGAN x2plus → low band from BasicVSR++ REDS (4x→Lanczos) after 1xDeH264 clean-up (wl1) | 42.88 | 1.41 | 1.16 | 0.263 | 5.68 | 41.8 | 0.343 | 1.50 | – |
| Low-band swap (post-processing) | SeedVR2 3B → low band from BasicVSR++ REDS (4x→Lanczos) after 1xDeH264 clean-up (wl1) | 42.65 | 1.42 | 1.23 | 0.236 | 5.27 | 44.5 | 0.412 | 2.77 | – |
| Real-ESRGAN | Real-ESRGAN x2plus | 42.56 | 1.13 | 1.06 | 0.243 | 6.71 | 41.6 | 0.204 | 0.13 | 0.6 |
| BasicVSR++ | BasicVSR++ REDS (4x→Lanczos) after 1xDeH264 clean-up | 42.37 | 1.47 | 1.38 | 0.277 | 5.33 | 45.4 | **0.467** | 1.36 | 4.5 |
| Low-band swap (post-processing) | SeedVR2 3B → low band from Lanczos (wl3) | 40.96 | 0.86 | 1.45 | 0.215 | 6.44 | 47.3 | 0.233 | 1.41 | – |
| Steppe-Wan2.1 | Steppe 200M 1-step | 40.88 | 0.94 | 1.37 | 0.187 | 7.18 | 38.0 | 0.192 | 0.88 | – |
| SPAN (2xNomosUni) | SPAN 2x NomosUni (multi-JPEG) | 40.74 | 1.23 | 1.00 | 0.555 | 8.35 | 36.9 | 0.227 | 0.023 | 0.6 |
| Steppe-Wan2.1 | Steppe 20M 1-step | 40.06 | 1.05 | 1.53 | 0.191 | 7.17 | 35.2 | 0.196 | 0.84 | – |
| SeedVR2 | SeedVR2 7B (fp8) | 39.34 | 1.37 | 1.73 | 0.198 | 6.68 | 41.9 | 0.182 | 1.56 | 9.1 |
| LTX-Video spatial upscaler | LTX VAE round-trip + Lanczos *(control)* | 39.32 | 1.04 | 0.83 | 0.022 | 8.60 | 31.3 | 0.213 | 0.12 | 8.4 |
| Swin2SR | Swin2SR compressed x4 (→Lanczos) | 39.13 | 2.52 | **0.63** | 0.029 | 9.42 | 44.0 | 0.322 | 2.00 | 4.0 |
| SD x2 latent upscaler | SD x2 latent upscaler | 38.93 | 1.45 | 1.77 | 0.371 | 7.02 | 34.1 | 0.209 | 1.64 | 4.1 |
| SeedVR2 | SeedVR2 3B | 38.44 | 1.40 | 1.70 | 0.206 | 6.39 | 47.0 | 0.201 | 1.39 | 9.6 |
| RealBasicVSR | RealBasicVSR (4x→Lanczos) | 38.40 | 1.61 | 1.74 | 0.359 | **4.59** | **61.0** | 0.409 | 0.41 | 8.3 |
| RealBasicVSR | RealBasicVSR w/o GAN (4x→Lanczos) | 38.36 | 1.68 | 0.67 | 0.053 | 7.53 | 52.2 | 0.285 | 0.42 | 8.3 |
| LTX-Video spatial upscaler | LTX-Video spatial upscaler | 37.62 | 1.24 | 1.01 | 0.062 | 8.48 | 29.4 | 0.244 | 0.18 | 8.9 |
| SparkVSR | SparkVSR (no keyframe) | 36.65 | 1.58 | 1.26 | 0.236 | 7.15 | 48.2 | 0.237 | 3.90 | 13.7 |
| SparkVSR | SparkVSR, BasicVSR++ keyframe | 36.28 | 1.67 | 1.64 | 0.340 | 5.74 | 45.2 | 0.254 | 4.62 | 13.8 |
| DOVE | DOVE | 36.10 | 1.74 | 1.20 | 0.172 | 6.94 | 48.4 | 0.255 | 4.00 | 13.7 |
| SwiftVR | SwiftVR | 34.82 | 1.99 | 1.89 | 0.266 | 6.09 | 53.7 | 0.305 | 2.38 | 15.4 |
| FlashVSR+ | FlashVSR+ Turbo | 34.77 | 2.97 | 1.89 | 0.293 | 4.89 | 57.5 | 0.377 | 0.75 | 9.0 |
| SwiftVR | SwiftVR (8-frame chunks) | 34.64 | 2.01 | 1.95 | 0.268 | 6.05 | 54.4 | 0.306 | 0.10 | 12.8 |
| Kandinsky 6.0 VSR 2.0 | Kandinsky 6.0 VSR 2.0 | 33.55 | 2.01 | 1.09 | 0.287 | 6.74 | 49.7 | 0.252 | 6.79 | 11.0 |
| FlashVSR+ | FlashVSR+ Base | 32.59 | 3.28 | 2.06 | 0.315 | 4.92 | 58.1 | 0.402 | 0.97 | 7.7 |
| InfVSR | InfVSR | 30.96 | 3.03 | 2.13 | 0.250 | 4.64 | 59.3 | 0.355 | 1.97 | 9.8 |
| Wan2.1 VAE upscale2x | Wan2.1 VAE upscale2x (video latents) *(control)* | 29.20 | 9.33 | 8.31 | 0.936 | 13.12 | 27.7 | 0.180 | 0.23 | 9.2 |
