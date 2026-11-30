"""
upscale-bench runner for SeedVR2 (Wang et al. 2025, ByteDance Seed): one-step video restoration by a diffusion
transformer (NaDiT, 3B or 7B) distilled with adversarial post-training, on the latents of its own causal video VAE.
It takes any output size and restores (deblurs, denoises, removes compression artefacts) while it upscales.

Code: numz/ComfyUI-SeedVR2_VideoUpscaler (Apache-2.0), cloned at a pinned commit into .cache/src; this runner calls
the CLI's own frame pipeline (`_process_frames_core`: encode -> one-step DiT -> decode -> LAB colour correction) on the
bench's frame arrays. The node runs on PyTorch SDPA, so no flash-attention build is needed (Windows works).

    seedvr2-3b   seedvr2_ema_3b_fp16.safetensors             (numz/SeedVR2_comfyUI, fp16 weights)
    seedvr2-7b   seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors (AInVFX/SeedVR2_comfyUI; fp8 storage with the
                 last block in fp16, the node's recommended 7B build; bf16 compute)
    Settings: the node's defaults (seed 42, LAB colour correction, no added noise); all 49 frames in one temporal
    batch (batch_size 49 = 4n+1), output short side = the target's (960 or 480). For a 16 GB card: the DiT is parked
    on the CPU while the VAE runs (the node's default when caching), the VAE works in 512 px tiles (64 px overlap) and
    every DiT block is streamed from CPU RAM for its turn (BlockSwap). Only the tiling can change the result
    (slightly, at tile seams).

    uv run python run.py
    uv run python run.py --experiments sr2x_ref --methods seedvr2-3b --clips closeup
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import benchio  # noqa: E402

benchio.model_cache(HERE)
# the node logs with emoji; a redirected Windows console would otherwise be cp1252 and fail
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
# the node defaults to the cudaMallocAsync allocator, whose peak-memory statistics are incomplete
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

SOURCE_URL = "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler"
SOURCE_COMMIT = "f7362118d67db1045f4374428a0f5c814c7d0b7a"
SOURCE = HERE / ".cache" / "src"
WEIGHTS_REPO, WEIGHTS_REVISION = "numz/SeedVR2_comfyUI", "09ced71023636e9bc8cdf9cdecfb2625d1e691e8"
MODEL_DIR = HERE / ".cache" / "weights"
GROUP = "seedvr2"
# method -> (DiT file, transformer blocks kept in CPU RAM and streamed to the GPU by the node's BlockSwap)
METHODS = {
    "seedvr2-3b": ("seedvr2_ema_3b_fp16.safetensors", 32),      # all 32 blocks
    "seedvr2-7b": ("seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors", 36),  # all 36 blocks
}
# where each DiT file comes from (the node's registry pins their sha256 and checks it)
WEIGHT_SOURCES = {
    "seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors": ("AInVFX/SeedVR2_comfyUI", "d815ba1097e3bb6afb121f961545782ae0bbdaa8"),
}
VAE_FILE = "ema_vae_fp16.safetensors"
# A 49-frame batch is the most temporally coherent setting, but on a 16 GB card it needs memory savings, or Windows
# spills into system memory and a clip takes many minutes: the VAE runs in 512 px tiles (the node's default 1024 px
# fills the card at 640x480 x 49 frames), and at 1280x960 the DiT's activations alone leave no room for its weights,
# so every block is swapped in from CPU RAM for its turn (BlockSwap; one-step model, so each block moves once per clip).
TILE, TILE_OVERLAP = 512, 64


def ensure_source() -> None:
    if not (SOURCE / ".git").exists():
        subprocess.run(["git", "clone", "-q", SOURCE_URL, str(SOURCE)], check=True)
    head = subprocess.run(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if head != SOURCE_COMMIT:
        subprocess.run(["git", "-C", str(SOURCE), "checkout", "-q", SOURCE_COMMIT], check=True)


def ensure_weights(files: list[str]) -> None:
    from huggingface_hub import hf_hub_download

    for name in files:
        if not (MODEL_DIR / name).exists():
            repo, revision = WEIGHT_SOURCES.get(name, (WEIGHTS_REPO, WEIGHTS_REVISION))
            hf_hub_download(repo, name, revision=revision, local_dir=MODEL_DIR)


def cli_args(cli, method: str, resolution: int, frames: int):
    dit_file, blocks_to_swap = METHODS[method]
    argv = sys.argv
    sys.argv = ["inference_cli.py", "unused.mp4", "--dit_model", dit_file, "--model_dir", str(MODEL_DIR),
                "--resolution", str(resolution), "--batch_size", str(frames), "--blocks_to_swap", str(blocks_to_swap),
                "--cache_dit", "--cache_vae", "--dit_offload_device", "cpu", "--vae_offload_device", "cuda:0",
                "--vae_encode_tiled", "--vae_decode_tiled", "--vae_encode_tile_size", str(TILE),
                "--vae_encode_tile_overlap", str(TILE_OVERLAP), "--vae_decode_tile_size", str(TILE),
                "--vae_decode_tile_overlap", str(TILE_OVERLAP)]
    try:
        return cli.parse_arguments()
    finally:
        sys.argv = argv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["sr2x_native", "sr2x_ref"])
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ensure_source()
    ensure_weights([METHODS[m][0] for m in args.methods] + [VAE_FILE])
    sys.path.insert(0, str(SOURCE))
    import numpy as np
    import torch

    import inference_cli as cli

    device = torch.device("cuda")
    meter = benchio.Meter(device)
    for name in args.methods:
        cache: dict = {}
        environment = benchio.environment(device, source=SOURCE_URL, source_commit=SOURCE_COMMIT,
                                          weights_repo=WEIGHTS_REPO, weights_revision=WEIGHTS_REVISION,
                                          dit=METHODS[name][0], blocks_to_swap=METHODS[name][1], vae=VAE_FILE)
        for experiment in args.experiments:
            warmed = False
            for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
                path = benchio.output_path(GROUP, experiment, clip, name)
                if path.exists() and not args.force:
                    print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                    continue
                frames = benchio.load_input(clip_dir)
                target_w, target_h = meta["target_size"]
                settings = cli_args(cli, name, min(target_w, target_h), frames.shape[0])
                x = torch.from_numpy(frames).float() / 255.0  # [T, H, W, C] in [0, 1]
                if not warmed:  # untimed: loads the models (kept on the GPU) and tunes kernels for this shape
                    cli._process_frames_core(x[:5], cli_args(cli, name, min(target_w, target_h), 5), "0", cli.debug, cache)
                    warmed = True
                record = {"method": name, "experiment": experiment, "clip": clip, "environment": environment,
                          "settings": {k: v for k, v in vars(settings).items() if k not in ("input", "output")}}
                with meter.phase(record, "upscale"):
                    y = cli._process_frames_core(x, settings, "0", cli.debug, cache)
                output = (y.clamp(0, 1) * 255.0).round().to(torch.uint8).numpy()
                record["model_output_size"] = [int(output.shape[2]), int(output.shape[1])]
                if (output.shape[2], output.shape[1]) != (target_w, target_h):
                    with meter.phase(record, "resize"):
                        output = benchio.resize(output, (target_w, target_h), "lanczos")
                    record["resize_to_target"] = "lanczos"
                benchio.save(path, np.ascontiguousarray(output), record, meta)
        cache.clear()
        torch.cuda.empty_cache()
    meter.close()


if __name__ == "__main__":
    main()
