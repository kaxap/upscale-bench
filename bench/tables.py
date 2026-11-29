"""
Fills markdown tables in a report card from models/<group>/results/<experiment>.json, so no number is copied by hand.

A table is declared in the markdown with a marker pair; everything between the markers is regenerated:

    <!-- table experiment=sr2x_ref methods=lanczos,steppe-200M-1step metrics=psnr_y,lpips [rows=+reference] [per_clip=lpips] -->
    <!-- /table -->

    methods   method names in display order; "+reference" / "+input" add the ground truth / input frames as a context
              row (their own warp error and hff)
    metrics   metric keys (see METRICS); the best real method per column is bold
    per_clip  instead of the mean over clips, one column per clip for that single metric

    uv run python tables.py ../models/steppe-wan2.1/README.md
"""

import json
import re
import sys
from pathlib import Path

from common import ROOT, load_spec
from figures import name

# key: (header, format, direction)  direction: 1 higher is better, -1 lower is better, 0 informational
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
    "seconds_per_output_frame": ("CPU s / frame", "{:.2f}", 0),
    "encode_seconds": ("encode s", "{:.0f}", 0),
    "upscale_seconds": ("upscale s", "{:.0f}", 0),
    "decode_seconds": ("decode s", "{:.0f}", 0),
    "decode_peak_rss_gb": ("decode peak RAM GB", "{:.1f}", 0),
}
CONTEXT_ROWS = {
    "+reference": ("Ground truth (original frames)", {"warp_error": "reference_warp_error", "hff": "reference_hff"}),
    "+input": ("Input frames (640x480)", {"warp_error": "input_warp_error", "hff": "input_hff"}),
}
NOT_RANKED = {"wanvae-floor"}  # sees the ground truth; an upper bound, not a competitor


def render(group: str, experiment: str, methods: list[str], metrics: list[str], per_clip: str | None) -> str:
    path = ROOT / "models" / group / "results" / f"{experiment}.json"
    rows = {row["method"]: row for row in json.loads(path.read_text())} if path.exists() else {}
    clips = load_spec()["experiments"][experiment].get("clips", list(load_spec()["clips"]))
    if per_clip:
        header, fmt, direction = METRICS[per_clip]
        columns = [(clip, clip) for clip in clips] + [("mean", "mean")]
    else:
        columns = [(m, METRICS[m][0]) for m in metrics]

    def value(method: str, column: str) -> float | None:
        if method in CONTEXT_ROWS:
            mapping = CONTEXT_ROWS[method][1]
            source = next(iter(rows.values()), None)
            if source is None:
                return None
            key = mapping.get(per_clip or column)
            if key is None:
                return None
            if per_clip:
                values = {c: r.get(key) for c, r in source["per_clip"].items()}
                return values.get(column) if column != "mean" else source["mean"].get(key)
            return source["mean"].get(key)
        row = rows.get(method)
        if row is None:
            return None
        if per_clip:
            return row["per_clip"].get(column, {}).get(per_clip) if column != "mean" else (row["mean"].get(per_clip) if row["complete"] else None)
        return row["mean"].get(column) if row["complete"] else None

    best = {}
    for column, _ in columns:
        direction = METRICS[per_clip][2] if per_clip else METRICS[column][2]
        candidates = [value(m, column) for m in methods if m not in CONTEXT_ROWS and m not in NOT_RANKED]
        candidates = [v for v in candidates if v is not None]
        if direction and len(candidates) > 1:
            best[column] = max(candidates) if direction > 0 else min(candidates)
    lines = ["| method | " + " | ".join(h for _, h in columns) + " |", "|---|" + "---:|" * len(columns)]
    for method in methods:
        label = CONTEXT_ROWS[method][0] if method in CONTEXT_ROWS else name(method)
        if method in CONTEXT_ROWS:
            label = f"*{label}*"
        cells = []
        for column, _ in columns:
            v = value(method, column)
            fmt = METRICS[per_clip][1] if per_clip else METRICS[column][1]
            text = "–" if v is None else fmt.format(v)
            if v is not None and column in best and abs(v - best[column]) < 1e-12 and method not in CONTEXT_ROWS:
                text = f"**{text}**"
            cells.append(text)
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def fill(markdown_path: Path) -> None:
    group = markdown_path.resolve().parent.name
    text = markdown_path.read_text()
    pattern = re.compile(r"(<!-- table (?P<args>[^>]*?) -->\n)(?P<body>.*?)(<!-- /table -->)", re.S)

    def replace(match: re.Match) -> str:
        args = dict(part.split("=", 1) for part in match.group("args").split())
        methods = args["methods"].split(",") + [r for r in args.get("rows", "").split(",") if r]
        metrics = args.get("metrics", "").split(",") if args.get("metrics") else []
        table = render(group, args["experiment"], methods, metrics, args.get("per_clip"))
        return match.group(1) + table + "\n" + match.group(4)

    markdown_path.write_text(pattern.sub(replace, text))


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        fill(Path(argument))
