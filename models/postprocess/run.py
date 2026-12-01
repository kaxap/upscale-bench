"""
upscale-bench post-processing experiment: can a generative upscaler's output be made faithful to its input without
losing the detail it adds? Not a model: it rewrites other models' outputs from work/outputs.

    <method>+wl<k>          wavelet low-band swap: the output keeps its own high-frequency wavelet bands (levels 1..k,
                            the finest k octaves) and takes the remaining low-frequency band from the Lanczos-upscaled
                            input.
    <method>+wl<k>@<base>   the same, with the low band from another model's output (--base GROUP/METHOD), e.g. a
                            faithful video model such as BasicVSR++ under a generative model's fine detail.

This is the "wavelet colour fix" of StableSR / SeedVR / DOVE (there with k = 5, so only colour and large-scale shading
are taken from the input) applied at smaller k, so that also the coarse structure comes from the input. k = 1 keeps
only the octave above the input's Nyquist frequency, i.e. the detail the input cannot contain; larger k lets the model
change more. The wavelet is the same a-trous decomposition (3x3 binomial kernel, dilation 2^i, replicate padding).

Note on fairness: the swap never downscales the output and uses neither of the bench's filters (the back-projection
metrics and the sr2x_ref input use PIL bicubic), but it takes the coarse bands from the input, so on the real video a
better back-projection score is largely by construction. The ground-truth metrics of sr2x_ref are the independent
test. Cost: the source model's time, plus the base model's with --base, plus the swap itself.

    uv run python run.py --sources seedvr2/seedvr2-3b dove/dove --levels 1 2 3
    uv run python run.py --sources seedvr2/seedvr2-3b --levels 1 --base basicvsrpp/basicvsrpp-reds4
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import benchio  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

GROUP = "postprocess"
KERNEL = torch.tensor([[1 / 16, 1 / 8, 1 / 16], [1 / 8, 1 / 4, 1 / 8], [1 / 16, 1 / 8, 1 / 16]])


def wavelet_blur(x: torch.Tensor, radius: int) -> torch.Tensor:
    """x: [N, C, H, W]; 3x3 binomial blur with dilation `radius` (a-trous), replicate padding"""
    c = x.shape[1]
    kernel = KERNEL.to(x)[None, None].repeat(c, 1, 1, 1)
    x = F.pad(x, (radius, radius, radius, radius), mode="replicate")
    return F.conv2d(x, kernel, groups=c, dilation=radius)


def low_band(x: torch.Tensor, levels: int) -> torch.Tensor:
    for i in range(levels):
        x = wavelet_blur(x, 2 ** i)
    return x


@torch.no_grad()
def swap_low_band(output: np.ndarray, reference: np.ndarray, levels: int, device: torch.device) -> np.ndarray:
    result = []
    for start in range(0, len(output), 8):
        out = torch.from_numpy(output[start:start + 8]).to(device).permute(0, 3, 1, 2).float() / 255.0
        ref = torch.from_numpy(reference[start:start + 8]).to(device).permute(0, 3, 1, 2).float() / 255.0
        mixed = out - low_band(out, levels) + low_band(ref, levels)
        result.append((mixed.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", nargs="+", required=True, metavar="GROUP/METHOD")
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--base", default=None, metavar="GROUP/METHOD",
                        help="take the low band from this model's output instead of the Lanczos-upscaled input")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--experiments", nargs="+", default=["sr2x_native", "sr2x_ref"])
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    suffix = f"@{args.base.split('/')[1]}" if args.base else ""
    for source in args.sources:
        group, method = source.split("/")
        for experiment in args.experiments:
            for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
                source_path = benchio.output_path(group, experiment, clip, method)
                if not source_path.exists():
                    print(f"missing {source_path}", flush=True)
                    continue
                output = None
                for levels in args.levels:
                    name = f"{method}+wl{levels}{suffix}"
                    path = benchio.output_path(GROUP, experiment, clip, name)
                    if path.exists() and not args.force:
                        continue
                    if output is None:
                        output = np.load(source_path)
                        base_seconds = 0.0
                        if args.base:
                            base_group, base_method = args.base.split("/")
                            base_path = benchio.output_path(base_group, experiment, clip, base_method)
                            reference = np.load(base_path)
                            base_record = json.loads(base_path.with_suffix(".json").read_text(encoding="utf-8"))
                            base_seconds = base_record.get("seconds_total", 0.0)
                        else:
                            reference = benchio.resize(benchio.load_input(clip_dir), meta["target_size"], "lanczos")
                        source_record = json.loads(source_path.with_suffix(".json").read_text(encoding="utf-8"))
                    start = time.perf_counter()
                    mixed = swap_low_band(output, reference, levels, device)
                    seconds = time.perf_counter() - start
                    # cost = the source model's time plus the post-processing (save() sums the *_seconds fields)
                    record = {"method": name, "experiment": experiment, "clip": clip, "source": source,
                              "levels": levels, "low_band_from": args.base or "lanczos-upscaled input",
                              "source_seconds": source_record.get("seconds_total", 0.0),
                              "base_seconds": base_seconds,
                              "postprocess_seconds": round(seconds, 3),
                              "environment": benchio.environment(device)}
                    benchio.save(path, mixed, record, meta)


if __name__ == "__main__":
    main()
