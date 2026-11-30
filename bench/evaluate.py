"""
Scores every output under work/outputs/<group>/<experiment>/<clip>/<method>.npy and writes
work/metrics/<group>/<experiment>/<clip>/<method>.json (cached by file size + mtime), then aggregates tables into
<results_dir>/<experiment>.csv / .json for each group (baselines are included in every model's tables).

Full-reference experiments (reference.npy exists):
    psnr_y, ssim_y            BT.601 luma, every frame (temporal experiments: also *_interp on the generated frames)
    lpips                     AlexNet LPIPS v0.1, every frame (lower is better)
    dists                     DISTS, every 4th frame (temporal experiments: every 4th generated frame)
    delta_e00                 mean CIEDE2000 colour error, every 4th frame
No-reference experiments (only the input exists):
    bp_psnr_y, bp_ssim_y      back-projection consistency: output downscaled (PIL bicubic, antialiased) to the input
                              size vs the input frames; low values mean the output contradicts its own input
    bp_delta_e00              colour shift of the downscaled output vs the input
Both:
    hff                       Steppe's absolute sharpness scale (Immerkaer luma noise, quantile-mapped), every 4th frame
    warp_error                temporal stability: mean |out[t+1] - warp(out[t])| (0-255) on non-occluded pixels; flow
                              from DIS optical flow on the reference (or input) frames, so every method is warped with
                              the same motion. The reference's own value is reported as the natural level.
    niqe, musiq, clipiqa      no-reference IQA (pyiqa), every 8th frame; niqe lower is better, others higher

    uv run python evaluate.py [--threads 4] [--groups steppe-wan2.1] [--experiments sr2x_ref]
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parent / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / ".cache" / "hf"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from skimage.color import deltaE_ciede2000, rgb2lab  # noqa: E402
from skimage.metrics import structural_similarity  # noqa: E402

from common import INPUTS, OUTPUTS, ROOT, WORK, hff_of, load_spec, resize_frames, rgb_to_y  # noqa: E402

METRICS_DIR = WORK / "metrics"
LOWER_IS_BETTER = {"lpips", "dists", "delta_e00", "bp_delta_e00", "warp_error", "niqe", "lpips_interp"}
_iqa: dict[str, object] = {}


def iqa(name: str):
    if name not in _iqa:
        import pyiqa

        _iqa[name] = pyiqa.create_metric(name, device="cpu")
    return _iqa[name]


def to_tensor(frame: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(frame).permute(2, 0, 1)[None].float() / 255.0


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a - b) ** 2).mean())
    return 99.0 if mse == 0 else 10.0 * np.log10(255.0**2 / mse)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(structural_similarity(a, b, data_range=255.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False))


def delta_e(a: np.ndarray, b: np.ndarray) -> float:
    return float(deltaE_ciede2000(rgb2lab(a), rgb2lab(b)).mean())


# --- temporal stability ------------------------------------------------------------------------------------------
_flow_cache: dict[tuple, list] = {}


def motion(frames: np.ndarray, key: tuple) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    returns:
        per pair t -> t+1: (backward flow on the t+1 grid [H, W, 2], non-occluded mask [H, W] bool)
    """
    if key in _flow_cache:
        return _flow_cache[key]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames]
    height, width = gray[0].shape
    grid = np.stack(np.meshgrid(np.arange(width), np.arange(height)), -1).astype(np.float32)
    pairs = []
    for t in range(len(gray) - 1):
        forward = dis.calc(gray[t], gray[t + 1], None)   # gray[t](x) ~ gray[t+1](x + forward)
        backward = dis.calc(gray[t + 1], gray[t], None)  # gray[t+1](x) ~ gray[t](x + backward)
        target = grid + backward
        forward_at = cv2.remap(forward, target[..., 0], target[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        loop = backward + forward_at
        bound = 0.01 * ((backward**2).sum(-1) + (forward_at**2).sum(-1)) + 0.5
        inside = (target[..., 0] >= 0) & (target[..., 0] <= width - 1) & (target[..., 1] >= 0) & (target[..., 1] <= height - 1)
        pairs.append((backward, ((loop**2).sum(-1) < bound) & inside))
    _flow_cache[key] = pairs
    return pairs


def warp_error(frames: np.ndarray, pairs: list) -> float:
    height, width = frames.shape[1:3]
    errors = []
    for t, (backward, mask) in enumerate(pairs):
        scale_y, scale_x = height / backward.shape[0], width / backward.shape[1]
        if (scale_x, scale_y) != (1.0, 1.0):
            backward = cv2.resize(backward, (width, height), interpolation=cv2.INTER_LINEAR) * np.array([scale_x, scale_y], np.float32)
            mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
        grid = np.stack(np.meshgrid(np.arange(width), np.arange(height)), -1).astype(np.float32) + backward
        warped = cv2.remap(frames[t], grid[..., 0], grid[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        difference = np.abs(frames[t + 1].astype(np.float32) - warped.astype(np.float32)).mean(-1)
        errors.append(float(difference[mask].mean()))
    return float(np.mean(errors))


# --- scoring -----------------------------------------------------------------------------------------------------
def nr_scores(frames: np.ndarray, indices) -> dict[str, float]:
    scores = {}
    for name in ("niqe", "musiq", "clipiqa"):
        with torch.no_grad():
            scores[name] = float(np.mean([float(iqa(name)(to_tensor(frames[i]))) for i in indices]))
    return scores


def score(output: np.ndarray, experiment: str, clip: str, kind: str, with_nr: bool) -> dict:
    directory = INPUTS / experiment / clip
    model_input = np.load(directory / "input.npy")
    has_reference = (directory / "reference.npy").exists()
    result: dict = {"frames": int(output.shape[0]), "height": int(output.shape[1]), "width": int(output.shape[2])}
    every4 = range(0, output.shape[0], 4)

    if has_reference:
        reference = np.load(directory / "reference.npy")
        assert reference.shape == output.shape, (reference.shape, output.shape)
        y_out, y_ref = rgb_to_y(output), rgb_to_y(reference)
        psnrs = [psnr(y_out[i], y_ref[i]) for i in range(len(output))]
        ssims = [ssim(y_out[i], y_ref[i]) for i in range(len(output))]
        with torch.no_grad():
            lpips = [float(iqa("lpips")(to_tensor(output[i]), to_tensor(reference[i]))) for i in range(len(output))]
            # every 4th frame; for frame interpolation every 4th *generated* (odd) frame
            dists_frames = range(1, len(output), 4) if kind == "temporal" else range(0, len(output), 4)
            dists = {i: float(iqa("dists")(to_tensor(output[i]), to_tensor(reference[i]))) for i in dists_frames}
        result.update(
            psnr_y=float(np.mean(psnrs)), ssim_y=float(np.mean(ssims)), lpips=float(np.mean(lpips)),
            dists=float(np.mean(list(dists.values()))),
            delta_e00=float(np.mean([delta_e(output[i], reference[i]) for i in every4])),
        )
        if kind == "temporal":
            generated = range(1, len(output), 2)
            result.update(
                psnr_y_interp=float(np.mean([psnrs[i] for i in generated])),
                ssim_y_interp=float(np.mean([ssims[i] for i in generated])),
                lpips_interp=float(np.mean([lpips[i] for i in generated])),
            )
        pairs = motion(reference, (experiment, clip))
        result["warp_error"] = warp_error(output, pairs)
        result["reference_warp_error"] = warp_error(reference, pairs)
        result["reference_hff"] = float(np.mean([hff_of(reference[i]) for i in every4]))
    else:
        if kind == "spatial":
            aligned_out = output
        else:  # spatiotemporal: even output frames are the input instants
            aligned_out = output[::2]
        down = resize_frames(aligned_out, (model_input.shape[2], model_input.shape[1]), "bicubic")
        y_down, y_in = rgb_to_y(down), rgb_to_y(model_input)
        result.update(
            bp_psnr_y=float(np.mean([psnr(y_down[i], y_in[i]) for i in range(len(down))])),
            bp_ssim_y=float(np.mean([ssim(y_down[i], y_in[i]) for i in range(len(down))])),
            bp_delta_e00=float(np.mean([delta_e(down[i], model_input[i]) for i in range(0, len(down), 4)])),
        )
        if kind == "spatial":
            pairs = motion(model_input, (experiment, clip))
            result["warp_error"] = warp_error(output, pairs)
            result["input_warp_error"] = warp_error(model_input, pairs)
        result["input_hff"] = float(np.mean([hff_of(model_input[i]) for i in range(0, len(model_input), 4)]))
    result["hff"] = float(np.mean([hff_of(output[i]) for i in every4]))
    if with_nr:
        result.update(nr_scores(output, range(0, output.shape[0], 8)))
    return result


def evaluate_all(groups: list[str] | None, experiments: list[str] | None) -> None:
    spec = load_spec()
    for path in sorted(OUTPUTS.glob("*/*/*/*.npy")):
        group, experiment, clip, method = path.parts[-4], path.parts[-3], path.parts[-2], path.stem
        if (groups and group not in groups and group != "baselines") or (experiments and experiment not in experiments):
            continue
        if experiment not in spec["experiments"]:
            continue
        kind = spec["experiments"][experiment]["kind"]
        cache = METRICS_DIR / group / experiment / clip / f"{method}.json"
        stamp = f"{path.stat().st_size}:{path.stat().st_mtime_ns}"
        if cache.exists() and json.loads(cache.read_text(encoding="utf-8")).get("_stamp") == stamp:
            continue
        start = time.perf_counter()
        output = np.load(path)
        result = score(output, experiment, clip, kind, with_nr=kind != "temporal")
        sidecar = path.with_suffix(".json")
        if sidecar.exists():
            run = json.loads(sidecar.read_text(encoding="utf-8"))
            # runs that shared the CPU with another job keep their quality metrics but contribute no timings
            timing_keys = () if run.get("timing_contended") else (
                "seconds_total", "seconds_per_output_frame", "encode_seconds", "upscale_seconds",
                "decode_seconds", "decode_peak_rss_gb", "upscale_peak_rss_gb", "encode_peak_rss_gb",
                "encode_peak_vram_gb", "upscale_peak_vram_gb", "decode_peak_vram_gb")
            result["timing_contended"] = bool(run.get("timing_contended"))
            for key in timing_keys:
                if key in run:
                    result[key] = run[key]
            if timing_keys and "seconds_per_output_frame" not in result and "seconds_total" in run:
                result["seconds_per_output_frame"] = run["seconds_total"] / output.shape[0]
        result["_stamp"] = stamp
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"{group}/{experiment}/{clip}/{method}: " + ", ".join(
            f"{k}={v:.4g}" for k, v in result.items() if isinstance(v, float)) + f"  ({time.perf_counter() - start:.0f}s)", flush=True)


def aggregate(results_dirs: dict[str, Path]) -> None:
    """Writes one table per experiment and group: rows = methods (baselines + the group's configs), mean over clips."""
    spec = load_spec()
    rows_by_experiment: dict[str, dict[tuple[str, str], dict[str, dict]]] = {}
    for path in sorted(METRICS_DIR.glob("*/*/*/*.json")):
        group, experiment, clip, method = path.parts[-4], path.parts[-3], path.parts[-2], path.stem
        rows_by_experiment.setdefault(experiment, {}).setdefault((group, method), {})[clip] = json.loads(path.read_text(encoding="utf-8"))
    for group, directory in results_dirs.items():
        directory.mkdir(parents=True, exist_ok=True)
        for experiment, rows in rows_by_experiment.items():
            clips = spec["experiments"][experiment].get("clips", list(spec["clips"]))
            table = []
            for (row_group, method), per_clip in rows.items():
                if row_group not in (group, "baselines"):
                    continue
                keys = sorted({k for r in per_clip.values() for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and not k.startswith("_")})
                mean = {k: float(np.mean([r[k] for r in per_clip.values() if r.get(k) is not None])) for k in keys
                        if any(r.get(k) is not None for r in per_clip.values())}
                table.append({"group": row_group, "method": method, "clips": sorted(per_clip),
                              "complete": sorted(per_clip) == sorted(clips), "mean": mean, "per_clip": per_clip})
            if not any(row["group"] == group for row in table):
                continue
            (directory / f"{experiment}.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
            columns = sorted({k for row in table for k in row["mean"]})
            with open(directory / f"{experiment}.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["group", "method", "clips"] + columns)
                for row in table:
                    writer.writerow([row["group"], row["method"], "|".join(row["clips"])]
                                    + [f"{row['mean'][c]:.5g}" if c in row["mean"] else "" for c in columns])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--groups", nargs="*", default=None)
    parser.add_argument("--experiments", nargs="*", default=None)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--run", default="",
                        help="write the tables to models/<group>/results/<run>/ instead of results/, e.g. `cuda` for "
                             "a GPU re-run next to the report's CPU run (tables.py: runs=cpu,cuda)")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    if not args.aggregate_only:
        evaluate_all(args.groups, args.experiments)
    model_groups = sorted(p.name for p in OUTPUTS.iterdir() if p.name != "baselines")
    if args.groups:  # rewrite only the tables of the groups asked for; the others may come from another run's cache
        model_groups = [group for group in model_groups if group in args.groups]
    aggregate({group: ROOT / "models" / group / "results" / args.run
               for group in model_groups if (ROOT / "models" / group).exists()})


if __name__ == "__main__":
    main()
