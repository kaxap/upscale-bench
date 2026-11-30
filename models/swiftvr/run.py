"""
upscale-bench runner for SwiftVR (2026): a streaming, one-step generative video restoration model. A Wan2.2-TI2V-5B
DiT with mask-free shifted-window attention runs on the latents of a light "restoration-aware autoencoder" (ReAE)
that replaces the Wan VAE; frames are processed causally in chunks. The input is bilinearly resized to the output
size first, then restored.

Code: github.com/H-oliday/SwiftVR (Apache-2.0 code; weights under the SwiftVR Research License), cloned at a pinned
commit into .cache/src; this runner drives its causal `pipe.stream()` session with the bench's frames, in the same
chunks as its offline `restore_video` (first chunk clip_len + 4 frames, then clip_len). `decord` (video file reading
only, no Windows wheel) is stubbed out.

    swiftvr         H-oliday/SwiftVR, bfloat16, clip_len 24, dit_overlap 0 (restore_video defaults), PyTorch SDPA
    swiftvr-clip8   the same with 8-frame streaming chunks (--clip-len 8): fits a 16 GB card at 1280x960 without
                    spilling into system memory, which clip_len 24 does (peak 15.4 GB allocated)
    On load, the original Q/K/V projection weights that SwiftVR keeps next to its fused ones are freed (1.42B
    parameters, 2.8 GB; see drop_unfused_projections).

    uv run python run.py
    uv run python run.py --experiments sr2x_ref --clips closeup
"""

import argparse
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import benchio  # noqa: E402

benchio.model_cache(HERE)

SOURCE_URL = "https://github.com/H-oliday/SwiftVR"
SOURCE_COMMIT = "4fb82651efee06a90ac47fd2d9af2f632e84ab45"
SOURCE = HERE / ".cache" / "src"
WEIGHTS_REPO, WEIGHTS_REVISION = "H-oliday/SwiftVR", "a0b09461bd89847712dd91dbb4c63541b4693936"
WEIGHTS = HERE / ".cache" / "weights"
GROUP, NAME, CLIP_LEN = "swiftvr", "swiftvr", 24  # clip_len: restore_video's default


def ensure_source_and_weights() -> None:
    if not (SOURCE / ".git").exists():
        subprocess.run(["git", "clone", "-q", SOURCE_URL, str(SOURCE)], check=True)
    head = subprocess.run(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if head != SOURCE_COMMIT:
        subprocess.run(["git", "-C", str(SOURCE), "checkout", "-q", SOURCE_COMMIT], check=True)
    from huggingface_hub import snapshot_download

    snapshot_download(WEIGHTS_REPO, revision=WEIGHTS_REVISION, local_dir=WEIGHTS,
                      allow_patterns=["transformer/*", "reae.safetensors", "prompt_embedding.safetensors", "LICENSE"])


def drop_unfused_projections(transformer) -> int:
    """
    SwiftVR's `prepare_for_inference` fuses Q/K/V (and cross-attention K/V) into new layers but keeps the originals,
    which the fused code path never reads again: ~1.4B duplicate parameters, 2.8 GB of bf16 on the GPU, enough to push
    a 16 GB card into system memory. Their weights are replaced by empty tensors (the modules stay, since the code
    checks that they exist). Returns the number of parameters freed.
    """
    import torch
    from torch import nn

    freed = 0
    for module in transformer.modules():
        if not getattr(module, "fused_projections", False):
            continue
        names = ["to_k", "to_v"] + (["to_q"] if module.cross_attention_dim_head is None else [])
        if getattr(module, "added_kv_proj_dim", None) is not None:
            names += ["add_k_proj", "add_v_proj"]
        for name in names:
            layer = getattr(module, name, None)
            if not isinstance(layer, nn.Linear) or layer.weight.numel() == 0:
                continue
            freed += layer.weight.numel() + (layer.bias.numel() if layer.bias is not None else 0)
            layer.weight = nn.Parameter(layer.weight.new_empty(0), requires_grad=False)
            if layer.bias is not None:
                layer.bias = nn.Parameter(layer.bias.new_empty(0), requires_grad=False)
    torch.cuda.empty_cache()
    return freed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["sr2x_native", "sr2x_ref"])
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--clip-len", type=int, default=CLIP_LEN,
                        help="streaming chunk size (multiple of 4); other values are saved as swiftvr-clip<N>")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    clip_len = args.clip_len
    name = NAME if clip_len == CLIP_LEN else f"{NAME}-clip{clip_len}"

    ensure_source_and_weights()
    decord = types.ModuleType("decord")  # only used for reading video files, which this runner never does
    decord.bridge = types.SimpleNamespace(set_bridge=lambda name: None)
    sys.modules.setdefault("decord", decord)
    sys.path.insert(0, str(SOURCE))
    import numpy as np
    import torch

    from swiftvr import SwiftVRPipeline
    from swiftvr.models.transformer import get_attention_backend
    from swiftvr.streaming.chunk import build_chunk_specs

    device = torch.device("cuda")
    pipe = SwiftVRPipeline.from_pretrained(str(WEIGHTS)).to("cuda", dtype="bfloat16")
    freed = drop_unfused_projections(pipe.transformer)
    print(f"freed {freed / 1e9:.2f}B duplicate projection parameters", flush=True)
    environment = benchio.environment(device, source=SOURCE_URL, source_commit=SOURCE_COMMIT, weights_repo=WEIGHTS_REPO,
                                      weights_revision=WEIGHTS_REVISION, dtype="bfloat16", clip_len=clip_len,
                                      attention=get_attention_backend(), upscale_mode=pipe.upscale_mode)
    meter = benchio.Meter(device)

    def restore(frames: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        session = pipe.stream(clip_len=clip_len, resolution=size, dit_overlap=0)
        pieces = []
        for spec in build_chunk_specs(len(frames), clip_len):
            chunk = torch.from_numpy(frames[spec.frame_start: spec.frame_start + spec.frame_count])
            out = session.step(chunk)
            if out is not None:
                pieces.append(out)
        tail = session.flush()
        if tail is not None:
            pieces.append(tail)
        video = torch.cat(pieces, dim=1)[0]  # [T, 3, H, W] in [0, 1]
        return (video.float().clamp(0, 1) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()

    for experiment in args.experiments:
        warmed = False
        for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
            path = benchio.output_path(GROUP, experiment, clip, name)
            if path.exists() and not args.force:
                print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                continue
            frames = benchio.load_input(clip_dir)
            size = tuple(meta["target_size"])
            if not warmed:
                restore(frames[:9], size)
                warmed = True
            record = {"method": name, "experiment": experiment, "clip": clip, "environment": environment}
            with meter.phase(record, "upscale"):
                output = restore(frames, size)
            record["frames_from_model"] = int(output.shape[0])
            if output.shape[0] != meta["target_frames"]:
                raise SystemExit(f"SwiftVR returned {output.shape[0]} frames for {meta['target_frames']}")
            benchio.save(path, output, record, meta)
            torch.cuda.empty_cache()
    meter.close()


if __name__ == "__main__":
    main()
