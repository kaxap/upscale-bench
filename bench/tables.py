"""
Fills markdown tables in a report card from models/<group>/results/<experiment>.json, so no number is copied by hand.

A table is declared in the markdown with a marker pair; everything between the markers is regenerated:

    <!-- table experiment=sr2x_ref methods=lanczos,steppe-200M-1step metrics=psnr_y,lpips [rows=+reference] [per_clip=lpips] -->
    <!-- /table -->

    methods   method names in display order; "+reference" / "+input" add the ground truth / input frames as a context
              row (their own warp error and hff)
    metrics   metric keys (see METRICS); the best real method per column is bold
    per_clip  instead of the mean over clips, one column per clip for that single metric
    clips     average over these clips only (for ablations run on a subset); default: all clips of the experiment
    runs      which run's results: cpu (default) = results/, anything else = results/<run>/ (evaluate.py --run cuda);
              several (runs=cpu,cuda) give one row per method and run, unranked, for comparing the runs

    uv run python tables.py ../models/steppe-wan2.1/README.md
"""

import json
import re
import sys
from pathlib import Path

from common import ROOT, load_spec
from figures import name

# key: (header, format, direction[, format for tables with a GPU run, whose phases take seconds, not minutes])
# direction: 1 higher is better, -1 lower is better, 0 informational
METRICS = {
    "psnr_y": ("PSNR-Y dB ↑", "{:.2f}", 1),
    "ssim_y": ("SSIM-Y ↑", "{:.4f}", 1),
    "lpips": ("LPIPS ↓", "{:.4f}", -1),
    "dists": ("DISTS ↓", "{:.4f}", -1),
    "delta_e00": ("ΔE00 ↓", "{:.2f}", -1),
    "psnr_y_interp": ("PSNR-Y dB ↑ (new frames)", "{:.2f}", 1),
    "ssim_y_interp": ("SSIM-Y ↑ (new frames)", "{:.4f}", 1),
    "lpips_interp": ("LPIPS ↓ (new frames)", "{:.4f}", -1),
    "bp_psnr_y": ("back-proj. PSNR-Y dB ↑", "{:.2f}", 1),
    "bp_ssim_y": ("back-proj. SSIM-Y ↑", "{:.4f}", 1),
    "bp_delta_e00": ("back-proj. ΔE00 ↓", "{:.2f}", -1),
    "warp_error": ("warp error ↓", "{:.2f}", -1),
    "hff": ("hff", "{:.3f}", 0),
    "niqe": ("NIQE ↓", "{:.2f}", -1),
    "musiq": ("MUSIQ ↑", "{:.1f}", 1),
    "clipiqa": ("CLIP-IQA ↑", "{:.3f}", 1),
    "seconds_per_output_frame": ("s / frame", "{:.2f}", 0),
    "encode_seconds": ("encode s", "{:.0f}", 0, "{:.1f}"),
    "upscale_seconds": ("upscale s", "{:.0f}", 0, "{:.1f}"),
    "decode_seconds": ("decode s", "{:.0f}", 0, "{:.1f}"),
    "decode_peak_rss_gb": ("decode peak RAM GB", "{:.1f}", 0),
    "encode_peak_vram_gb": ("encode peak VRAM GB", "{:.1f}", 0),
    "upscale_peak_vram_gb": ("upscale peak VRAM GB", "{:.1f}", 0),
    "decode_peak_vram_gb": ("decode peak VRAM GB", "{:.1f}", 0),
}
RUN_LABELS = {"cpu": "CPU", "cuda": "GPU"}
# the run in results/ (run "cpu" here) was made on the CPU only for these groups; every other model's is a GPU run
CPU_DEFAULT_GROUPS = {"steppe-wan2.1"}


def run_label(group: str, run: str) -> str:
    if run == "cpu" and group not in CPU_DEFAULT_GROUPS:
        return "GPU"
    return RUN_LABELS.get(run, run)
CONTEXT_ROWS = {
    "+reference": ("Ground truth (original frames)", {"warp_error": "reference_warp_error", "hff": "reference_hff"}),
    "+input": ("Input frames (640x480)", {"warp_error": "input_warp_error", "hff": "input_hff"}),
}
NOT_RANKED = {"wanvae-floor"}  # sees the ground truth; an upper bound, not a competitor


def load_rows(group: str, experiment: str, run: str) -> dict[str, dict]:
    path = ROOT / "models" / group / "results" / ("" if run == "cpu" else run) / f"{experiment}.json"
    return {row["method"]: row for row in json.loads(path.read_text(encoding="utf-8"))} if path.exists() else {}


def render(group: str, experiment: str, methods: list[str], metrics: list[str], per_clip: str | None,
           subset: list[str] | None = None, runs: list[str] | None = None) -> str:
    runs = runs or ["cpu"]
    rows_by_run = {run: load_rows(group, experiment, run) for run in runs}
    clips = subset or load_spec()["experiments"][experiment].get("clips", list(load_spec()["clips"]))

    def mean_of(row: dict, key: str) -> float | None:
        """Mean over `clips`; None unless every clip has the value (timings of CPU-contended runs are absent)."""
        if subset is None:
            return row["mean"].get(key) if row["complete"] else None
        values = [row["per_clip"].get(clip, {}).get(key) for clip in clips]
        if any(v is None for v in values):
            return None
        return sum(values) / len(values)
    def header(metric: str) -> str:
        text = METRICS[metric][0]
        if metric == "seconds_per_output_frame" and len(runs) == 1:
            text = f"{run_label(group, runs[0])} {text}"
        return text

    if per_clip:
        columns = [(clip, clip) for clip in clips] + [("mean", "mean")]
    else:
        columns = [(m, header(m)) for m in metrics]

    def value(method: str, column: str, run: str = runs[0]) -> float | None:
        rows = rows_by_run[run]
        if method in CONTEXT_ROWS:
            mapping = CONTEXT_ROWS[method][1]
            source = next(iter(rows.values()), None)
            if source is None:
                return None
            key = mapping.get(per_clip or column)
            if key is None:
                return None
            if per_clip and column != "mean":
                return source["per_clip"].get(column, {}).get(key)
            return mean_of(source, key)
        row = rows.get(method)
        if row is None:
            return None
        if per_clip:
            return row["per_clip"].get(column, {}).get(per_clip) if column != "mean" else mean_of(row, per_clip)
        return mean_of(row, column)

    best = {}
    for column, _ in columns if len(runs) == 1 else []:
        direction = METRICS[per_clip][2] if per_clip else METRICS[column][2]
        candidates = [value(m, column) for m in methods if m not in CONTEXT_ROWS and m not in NOT_RANKED]
        candidates = [v for v in candidates if v is not None]
        if direction and len(candidates) > 1:
            best[column] = max(candidates) if direction > 0 else min(candidates)
    lines = ["| method | " + " | ".join(h for _, h in columns) + " |", "|---|" + "---:|" * len(columns)]
    for method, run in [(m, r) for m in methods for r in (runs[:1] if m in CONTEXT_ROWS else runs)]:
        label = CONTEXT_ROWS[method][0] if method in CONTEXT_ROWS else name(method)
        if method in CONTEXT_ROWS:
            label = f"*{label}*"
        elif len(runs) > 1:
            label = f"{label} · {run_label(group, run)}"
        cells = []
        for column, _ in columns:
            v = value(method, column, run)
            spec = METRICS[per_clip or column]
            fmt = spec[3] if len(spec) > 3 and runs != ["cpu"] else spec[1]
            text = "–" if v is None else fmt.format(v)
            row = rows_by_run[run].get(method)
            if (v is not None and column == "seconds_per_output_frame" and row and row.get("group") == "baselines"
                    and run_label(group, run) == "GPU"):
                text += " (CPU)"  # the classical baselines always run on the CPU
            if v is not None and column in best and abs(v - best[column]) < 1e-12 and method not in CONTEXT_ROWS:
                text = f"**{text}**"
            cells.append(text)
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def fill(markdown_path: Path) -> None:
    group = markdown_path.resolve().parent.name
    text = markdown_path.read_text(encoding="utf-8")
    pattern = re.compile(r"(<!-- table (?P<args>[^>]*?) -->\n)(?P<body>.*?)(<!-- /table -->)", re.S)

    def replace(match: re.Match) -> str:
        args = dict(part.split("=", 1) for part in match.group("args").split())
        methods = args["methods"].split(",") + [r for r in args.get("rows", "").split(",") if r]
        metrics = args.get("metrics", "").split(",") if args.get("metrics") else []
        subset = args["clips"].split(",") if "clips" in args else None
        runs = args["runs"].split(",") if "runs" in args else None
        table = render(group, args["experiment"], methods, metrics, args.get("per_clip"), subset, runs)
        return match.group(1) + table + "\n" + match.group(4)

    markdown_path.write_text(pattern.sub(replace, text), encoding="utf-8")


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        fill(Path(argument))
