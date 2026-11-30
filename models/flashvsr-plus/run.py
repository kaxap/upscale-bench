"""
upscale-bench runner for FlashVSR+ (Yao et al. 2026, OpenImagingLab): a one-step, streaming diffusion video
super-resolution model on a Wan2.1-1.3B DiT with hybrid (local + sparse global) causal attention, a tiny conditional
decoder instead of the Wan VAE decoder, and preference-aligned distillation (RY-DMD). Successor of FlashVSR (2025).

Code: github.com/OpenImagingLab/FlashVSR_Plus (Apache-2.0), cloned at a pinned commit into .cache/src; this runner
calls its Python API (`build_inference_pipeline` + `InferenceRequest(lq_video=...)`). Like the official CLI, the input
is first bicubic-resized to the output size; the model then restores at that size.

    flashvsr-plus-turbo   ruchangyao/FlashVSR_plus turbo/  (faster preset)
    flashvsr-plus-base    ruchangyao/FlashVSR_plus base/   (quality preset)
    Settings: the CLI defaults (seed 1, temporal compression 4, no colour correction, tiny decoder), attention on
    PyTorch SDPA (`hardware_profile="generic"`): the faster Block-Sparse-Attention / Triton operators need a CUDA or
    flash-attn build. That SDPA path expands the sparse block mask densely and refuses at 1280x1024, so this runner
    computes it in chunks of query rows (same result, bounded memory; see patch_chunked_sdpa). Output sides must be
    multiples of 128, so the bicubic-upscaled input is reflect-padded (960 -> 1024, 480 -> 512 rows) and the output
    cropped back.

    uv run python run.py
    uv run python run.py --experiments sr2x_ref --methods flashvsr-plus-turbo --clips closeup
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

SOURCE_URL = "https://github.com/OpenImagingLab/FlashVSR_Plus"
SOURCE_COMMIT = "b515ffc6dba57fdc9ad84c66cadd87d05f27590a"
SOURCE = HERE / ".cache" / "src"
WEIGHTS_REPO, WEIGHTS_REVISION = "ruchangyao/FlashVSR_plus", "46b79520946ac67dec94d1566490690953c7debc"
GROUP = "flashvsr-plus"
METHODS = {"flashvsr-plus-turbo": "turbo", "flashvsr-plus-base": "base"}


def ensure_source_and_weights(modes: list[str]) -> None:
    if not (SOURCE / ".git").exists():
        subprocess.run(["git", "clone", "-q", SOURCE_URL, str(SOURCE)], check=True)
    head = subprocess.run(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if head != SOURCE_COMMIT:
        subprocess.run(["git", "-C", str(SOURCE), "checkout", "-q", SOURCE_COMMIT], check=True)
    from huggingface_hub import snapshot_download

    snapshot_download(WEIGHTS_REPO, revision=WEIGHTS_REVISION, local_dir=SOURCE / "ckpts",
                      allow_patterns=[f"{m}/*" for m in modes] + ["TCDecoder.ckpt", "config.json"])


def patch_chunked_sdpa(max_mask_entries: int = 400_000_000) -> None:
    """
    FlashVSR+'s portable SDPA path expands the sparse [B, H, Q/128, K/128] block mask into a dense token mask and
    refuses above 2e9 entries, which 1280x1024 outputs exceed. Attention rows are independent, so the same masked SDPA
    is run here on chunks of query rows, each expanding only its slice of the block mask (with the code's own rule for
    rows that see no key: attend the key at the same position). The result is the same as the unchunked expansion.
    """
    import torch
    import torch.nn.functional as F

    import models.attention as attention_module
    from models.attention_backends import kernels

    original = kernels.run_attention

    def run_attention(q, k, v, *, kernel="auto", token_mask=None, block_mask=None, block_token_size=None):
        chunkable = (block_mask is not None and kernel.lower() in ("auto", "sdpa") and block_token_size
                     and kernels._optional_module("block_sparse_attn") is None)
        if not chunkable:
            return original(q, k, v, kernel=kernel, token_mask=token_mask, block_mask=block_mask,
                            block_token_size=block_token_size)
        size = block_token_size
        query_tokens, key_tokens = q.shape[2], k.shape[2]
        per_row = q.shape[0] * q.shape[1] * key_tokens
        rows = max(size, (max_mask_entries // per_row) // size * size)
        out = []
        for start in range(0, query_tokens, rows):
            end = min(start + rows, query_tokens)
            mask = block_mask[..., start // size: -(-end // size), :]
            mask = mask.repeat_interleave(size, dim=-2).repeat_interleave(size, dim=-1)[..., : end - start, :key_tokens].bool()
            empty = ~mask.any(dim=-1, keepdim=True)
            if empty.any():
                fallback = torch.zeros_like(mask)
                diagonal = torch.arange(start, min(end, key_tokens), device=mask.device)
                fallback[..., diagonal - start, diagonal] = True
                mask = torch.where(empty, fallback, mask)
            out.append(F.scaled_dot_product_attention(q[:, :, start:end], k, v, attn_mask=mask, dropout_p=0.0))
        return torch.cat(out, dim=2)

    kernels.run_attention = run_attention
    attention_module.run_attention = run_attention


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["sr2x_native", "sr2x_ref"])
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ensure_source_and_weights([METHODS[m] for m in args.methods])
    sys.path.insert(0, str(SOURCE))
    import numpy as np
    import torch
    import torch.nn.functional as F

    from inference import InferenceRequest, build_inference_pipeline
    from inference.presets import model_paths_for_mode, stream_config_for_mode

    patch_chunked_sdpa(int(os.environ.get("BENCH_SDPA_MAX_MASK", 400_000_000)))  # env: test hook for the chunking

    device = torch.device("cuda")
    meter = benchio.Meter(device)

    def prepare(frames: np.ndarray, size: tuple[int, int]) -> tuple[torch.Tensor, tuple[int, int]]:
        """bicubic to the output size (as the official CLI does), reflect-pad to multiples of 128, [1, 3, T, H, W] in [-1, 1]"""
        hr = benchio.resize(frames, size, "bicubic")
        x = torch.from_numpy(hr).to(device).permute(3, 0, 1, 2).float() / 127.5 - 1.0  # [3, T, H, W]
        pad_h, pad_w = (-hr.shape[1]) % 128, (-hr.shape[2]) % 128
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x[None], (pad_h, pad_w)

    for name in args.methods:
        mode = METHODS[name]
        config = stream_config_for_mode(mode, device="cuda:0", hardware_profile="generic")
        pipeline = build_inference_pipeline(config, model_paths_for_mode(SOURCE, mode))
        environment = benchio.environment(device, source=SOURCE_URL, source_commit=SOURCE_COMMIT, mode=mode,
                                          weights_repo=WEIGHTS_REPO, weights_revision=WEIGHTS_REVISION,
                                          attention="sdpa (hardware_profile=generic), query-chunked block-mask expansion", seed=config.seed,
                                          temporal_compression=config.temporal_compression)
        for experiment in args.experiments:
            warmed = False
            for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
                path = benchio.output_path(GROUP, experiment, clip, name)
                if path.exists() and not args.force:
                    print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                    continue
                frames = benchio.load_input(clip_dir)
                target_w, target_h = meta["target_size"]
                if not warmed:  # untimed pass on a short slice: kernel selection, allocator warm-up
                    with torch.no_grad():
                        pipeline.infer(InferenceRequest(lq_video=prepare(frames[:9], (target_w, target_h))[0]))
                    warmed = True
                record = {"method": name, "experiment": experiment, "clip": clip, "environment": environment}
                with torch.no_grad(), meter.phase(record, "upscale"):
                    x, (pad_h, pad_w) = prepare(frames, (target_w, target_h))
                    result = pipeline.infer(InferenceRequest(lq_video=x))
                    video = result.video[0, :, :, :target_h, :target_w]  # [3, T, H, W]
                    output = ((video.float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
                record["padding"] = [pad_h, pad_w]
                record["runner_metadata"] = {k: v for k, v in result.metadata.items() if isinstance(v, (int, float, str, bool))}
                benchio.save(path, np.ascontiguousarray(output[: meta["target_frames"]]), record, meta)
        del pipeline
        torch.cuda.empty_cache()
    meter.close()


if __name__ == "__main__":
    main()
