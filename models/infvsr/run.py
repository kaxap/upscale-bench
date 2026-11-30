"""
upscale-bench runner for InfVSR (Liu et al., ICML 2026): a one-step, causal, streaming generative video
super-resolution model. A Wan2.1-1.3B DiT, fine-tuned into an autoregressive one-step restorer with a rolling
KV cache, refines Wan 2.1 VAE latents of the bicubic-upscaled input chunk by chunk (9 frames, then 12); semantic
conditioning comes from RAM + DAPE (SeeSR) features of the first frame.

Code: github.com/Kai-Liu001/InfVSR, cloned at a pinned commit into .cache/src; this runner calls its `InfVSR` pipeline
on the bench's frames in the same chunks as its `inference.py` (scene detection off: every clip is one shot). Its VAE
tiles only above 1024 rows; for the 1280x960 outputs this runner tiles it (384 px tiles, 48 px overlap) to fit 16 GB.

    infvsr   zzqingz/InfVSR InfVSR.ckpt (bf16) + Wan2.1_VAE.pth + RAM swin-L + DAPE, scale 2

    uv run python run.py
    uv run python run.py --experiments sr2x_ref --clips closeup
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
# fewer fragmented allocator blocks (Linux; PyTorch ignores it on Windows)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

SOURCE_URL = "https://github.com/Kai-Liu001/InfVSR"
SOURCE_COMMIT = "a5b9342d29ff9d118424f3ce7e6e322c0fe0f857"
SOURCE = HERE / ".cache" / "src"
WEIGHTS = HERE / ".cache" / "weights"
# (repo, repo type, revision, file): InfVSR's own external_weights.json pins
FILES = [
    ("zzqingz/InfVSR", "model", "e1efd9d4e641e3d537c20950c1e9007056b505fd", "InfVSR.ckpt"),
    ("Wan-AI/Wan2.1-T2V-1.3B", "model", "37ec512624d61f7aa208f7ea8140a131f93afc9a", "Wan2.1_VAE.pth"),
    ("xinyu1205/recognize-anything", "space", "7c76cec1377de0d46df8091a032c4b667aea4459", "ram_swin_large_14m.pth"),
    ("alexnasa/SEESR", "model", "4059ae0246bf52f5ac5017821bb6e59a6849a758", "DAPE.pth"),
]
GROUP, NAME = "infvsr", "infvsr"
TILE, TILE_STRIDE = 48, 42  # VAE tiles in latent px (x8 = 384 px, 48 px overlap), above 640x480 only


def ensure_source_and_weights() -> None:
    if not (SOURCE / ".git").exists():
        subprocess.run(["git", "clone", "-q", SOURCE_URL, str(SOURCE)], check=True)
    head = subprocess.run(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if head != SOURCE_COMMIT:
        subprocess.run(["git", "-C", str(SOURCE), "checkout", "-q", SOURCE_COMMIT], check=True)
    from huggingface_hub import hf_hub_download

    for repo, repo_type, revision, name in FILES:
        if not (WEIGHTS / name).exists():
            hf_hub_download(repo, name, repo_type=repo_type, revision=revision, local_dir=WEIGHTS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["sr2x_native", "sr2x_ref"])
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ensure_source_and_weights()
    sys.path.insert(0, str(SOURCE))
    import numpy as np
    import torch

    import diffsynth_wan.pipeline as pipeline_module
    from diffsynth_wan.pipeline import InfVSR
    from diffsynth_wan.vae_sequence import VAESequence

    class TiledVAESequence(VAESequence):
        """InfVSR tiles its VAE only above 1024 rows (its 4K target); an untiled 1280x960 decode asks for ~24 GB.
        Tile everything above 640x480 instead (TILE / TILE_STRIDE). Measured on 21 frames at 1280x960: 512 px tiles
        peak at 12.9 GB and spill on a 16 GB Windows card (~7 min per clip); 384 px tiles peak at 9.8 GB."""

        def __init__(self, vae, height, width, device):
            super().__init__(vae, height, width, device, tile_size=TILE, tile_stride=TILE_STRIDE)
            self.tiled = self.tiled or height * width > 640 * 480

    pipeline_module.VAESequence = TiledVAESequence

    device = torch.device("cuda")
    model = InfVSR(WEIGHTS / "InfVSR.ckpt", SOURCE / "diffsynth_wan" / "config.json", WEIGHTS / "Wan2.1_VAE.pth",
                   WEIGHTS / "ram_swin_large_14m.pth", WEIGHTS / "DAPE.pth", device="cuda")
    environment = benchio.environment(device, source=SOURCE_URL, source_commit=SOURCE_COMMIT, dtype="bfloat16",
                                      weights={name: f"{repo}@{revision[:10]}" for repo, _, revision, name in FILES},
                                      chunks="9 then 12 frames (inference.py)", scale=2,
                                      vae_tiling=f"above 640x480: {TILE * 8} px tiles, {(TILE - TILE_STRIDE) * 8} px overlap")
    meter = benchio.Meter(device)

    def chunks(frames: np.ndarray):
        start, size = 0, 9
        while start < len(frames):
            batch = torch.from_numpy(frames[start:start + size]).permute(3, 0, 1, 2)[None].float() / 127.5 - 1.0
            yield batch
            start += size
            size = 12

    def restore(frames: np.ndarray) -> np.ndarray:
        pieces = []
        for piece in model(chunks(frames), scale=2):  # [1, 3, T, H, W] in [-1, 1], on the CPU
            pieces.append(piece[0])
            torch.cuda.empty_cache()  # hand the chunk's activations back before the next one
        video = torch.cat(pieces, dim=1)
        return ((video.float() + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).numpy()

    for experiment in args.experiments:
        warmed = False
        for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
            path = benchio.output_path(GROUP, experiment, clip, NAME)
            if path.exists() and not args.force:
                print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                continue
            frames = benchio.load_input(clip_dir)
            if not warmed:
                restore(frames[:9])
                warmed = True
            record = {"method": NAME, "experiment": experiment, "clip": clip, "environment": environment, "native_scale": 2}
            with meter.phase(record, "upscale"):
                output = restore(frames)
            benchio.save(path, np.ascontiguousarray(output), record, meta)
            torch.cuda.empty_cache()
    meter.close()


if __name__ == "__main__":
    main()
