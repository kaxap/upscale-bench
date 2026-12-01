"""
Cross-model comparison over every model folder: leaderboards per experiment (mean over the clips, every method that
ran on all clips) and side-by-side figures of each model's default method. Reads the per-output metrics cache of
evaluate.py (work/metrics/), so run that first.

Writes:
    results/leaderboard_<experiment>.md|json      one row per method
    results/figures/faces_<experiment>.jpg        the soloist's face, every model's default method, every clip
    results/figures/crops_<experiment>_<clip>.jpg the clip's region of interest, same methods
    results/figures/chart_*.png                   fidelity vs perception, temporal stability, speed
and fills README.md between <!-- leaderboard experiment=... [methods=defaults] --> ... <!-- /leaderboard --> markers,
and the "improving the results" table (both experiments side by side, rows in IMPROVEMENTS) between
<!-- improvements --> ... <!-- /improvements -->.

Speed: s / frame is the GPU wall time of the whole method (all phases) per output frame on the RTX 4090 Laptop GPU,
from each output's sidecar. Steppe's report-card run was on a CPU, so all its numbers here come from its GPU re-run
(models/steppe-wan2.1/results/cuda/; quality identical within noise).

    uv run python compare.py
    uv run python compare.py --skip-figures
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from common import INPUTS, OUTPUTS, ROOT, WORK, load_spec  # noqa: E402
from figures import SURFACE, TEXT, TEXT_2, crop, font, labelled_grid, style  # noqa: E402
from tables import METRICS  # noqa: E402

RESULTS = ROOT / "results"
METRICS_DIR = WORK / "metrics"

# group -> (display name of the model, methods in display order; the first is the model's default)
MODELS = {
    "baselines": ("Classical", ["lanczos", "bicubic", "minterpolate", "blend", "repeat"]),
    "realesrgan": ("Real-ESRGAN", ["realesrgan-x2plus", "realesrgan-x4plus"]),
    "swin2sr": ("Swin2SR", ["swin2sr-realworld-x4", "swin2sr-classical-x2", "swin2sr-compressed-x4"]),
    "wan-vae-upscale2x": ("Wan2.1 VAE upscale2x", ["wan-vae-upscale2x", "wan-vae-upscale2x-videolatents"]),
    "steppe-wan2.1": ("Steppe-Wan2.1", ["steppe-200M-1step", "steppe-20M-1step", "wanvae-roundtrip"]),
    "ltxv-spatial-upscaler": ("LTX-Video spatial upscaler", ["ltxv-upscaler", "ltxv-vae-roundtrip"]),
    "sd-x2-latent-upscaler": ("SD x2 latent upscaler", ["sd-x2-latent"]),
    "seedvr2": ("SeedVR2", ["seedvr2-3b", "seedvr2-7b"]),
    "flashvsr-plus": ("FlashVSR+", ["flashvsr-plus-base", "flashvsr-plus-turbo"]),
    "swiftvr": ("SwiftVR", ["swiftvr-clip8", "swiftvr"]),
    "infvsr": ("InfVSR", ["infvsr"]),
    "kandinsky6-vsr": ("Kandinsky 6.0 VSR 2.0", ["kandinsky6-vsr"]),
    "span": ("SPAN (2xNomosUni)", ["span-2x-nomosuni"]),
    "atd": ("ATD (4xRealWebPhoto)", ["atd-4x-realwebphoto"]),
    "basicvsr": ("BasicVSR", ["basicvsr-reds4"]),
    "basicvsrpp": ("BasicVSR++", ["basicvsrpp-reds4", "basicvsrpp-vimeo-bd", "basicvsrpp-reds4+deh264"]),
    "realbasicvsr": ("RealBasicVSR", ["realbasicvsr", "realbasicvsr-wogan"]),
    "vrt": ("VRT", ["vrt-reds", "vrt-vimeo-bd"]),
    "edvr": ("EDVR", ["edvr-l"]),
    "dove": ("DOVE", ["dove"]),
    "sparkvsr": ("SparkVSR", ["sparkvsr", "sparkvsr-ref-basicvsrpp-reds4"]),
    "stream-diffvsr": ("Stream-DiffVSR", ["stream-diffvsr"]),
    "star": ("STAR", ["star-light"]),
    "frame-interpolation": ("Frame interpolation", ["rife-4.26", "film"]),
    "postprocess": ("Low-band swap (post-processing)", [
        "seedvr2-3b+wl1", "seedvr2-3b+wl2", "seedvr2-3b+wl3", "seedvr2-3b+wl1@basicvsrpp-reds4",
        "seedvr2-3b+wl1@basicvsrpp-reds4+deh264", "realesrgan-x2plus+wl1", "realesrgan-x2plus+wl1@basicvsrpp-reds4",
        "realesrgan-x2plus+wl1@basicvsrpp-reds4+deh264", "kandinsky6-vsr+wl1", "kandinsky6-vsr+wl1@basicvsrpp-reds4",
        "swiftvr-clip8+wl1", "swiftvr-clip8+wl1@basicvsrpp-reds4", "infvsr+wl1", "flashvsr-plus-base+wl1", "dove+wl1",
        "sparkvsr+wl1", "star-light+wl1", "stream-diffvsr+wl1"]),
}
NO_DEFAULT = {"postprocess"}  # in the full leaderboards (results/), not as a model in the README's default tables
LABELS = {
    "lanczos": "Lanczos", "bicubic": "Bicubic",
    "realesrgan-x2plus": "Real-ESRGAN x2plus", "realesrgan-x4plus": "Real-ESRGAN x4plus (4x→Lanczos)",
    "swin2sr-realworld-x4": "Swin2SR real-world x4 (→Lanczos)", "swin2sr-classical-x2": "Swin2SR classical x2",
    "swin2sr-compressed-x4": "Swin2SR compressed x4 (→Lanczos)",
    "wan-vae-upscale2x": "Wan2.1 VAE upscale2x (per frame)", "wan-vae-upscale2x-videolatents": "Wan2.1 VAE upscale2x (video latents)",
    "steppe-200M-1step": "Steppe 200M 1-step", "steppe-20M-1step": "Steppe 20M 1-step", "wanvae-roundtrip": "Wan VAE round-trip + Lanczos",
    "ltxv-upscaler": "LTX-Video spatial upscaler", "ltxv-vae-roundtrip": "LTX VAE round-trip + Lanczos",
    "sd-x2-latent": "SD x2 latent upscaler",
    "seedvr2-3b": "SeedVR2 3B", "seedvr2-7b": "SeedVR2 7B (fp8)",
    "flashvsr-plus-base": "FlashVSR+ Base", "flashvsr-plus-turbo": "FlashVSR+ Turbo",
    "swiftvr": "SwiftVR", "swiftvr-clip8": "SwiftVR (8-frame chunks)", "infvsr": "InfVSR", "kandinsky6-vsr": "Kandinsky 6.0 VSR 2.0",
    "span-2x-nomosuni": "SPAN 2x NomosUni (multi-JPEG)",
    "atd-4x-realwebphoto": "ATD 4x RealWebPhoto (→Lanczos)",
    "basicvsr-reds4": "BasicVSR REDS (4x→Lanczos)",
    "basicvsrpp-reds4": "BasicVSR++ REDS (4x→Lanczos)",
    "basicvsrpp-vimeo-bd": "BasicVSR++ Vimeo BD (4x→Lanczos)",
    "realbasicvsr": "RealBasicVSR (4x→Lanczos)",
    "realbasicvsr-wogan": "RealBasicVSR w/o GAN (4x→Lanczos)",
    "vrt-reds": "VRT REDS (4x→Lanczos)",
    "vrt-vimeo-bd": "VRT Vimeo BD (4x→Lanczos)",
    "edvr-l": "EDVR-L (4x→Lanczos)",
    "dove": "DOVE",
    "sparkvsr": "SparkVSR (no keyframe)",
    "sparkvsr-ref-basicvsrpp-reds4": "SparkVSR, BasicVSR++ keyframe",
    "stream-diffvsr": "Stream-DiffVSR (4x→Lanczos)",
    "star-light": "STAR (light degradation)",
    "rife-4.26": "RIFE 4.26", "film": "FILM",
    "repeat": "Frame repeat", "blend": "Linear blend", "minterpolate": "ffmpeg minterpolate (MCI)",
}
COLUMNS = {
    "sr2x_ref": ["psnr_y", "ssim_y", "lpips", "dists", "delta_e00", "warp_error", "musiq", "clipiqa", "seconds_per_output_frame"],
    "sr2x_native": ["bp_psnr_y", "bp_delta_e00", "warp_error", "hff", "niqe", "musiq", "clipiqa", "seconds_per_output_frame", "peak_vram_gb"],
    "vfi2x_ref": ["psnr_y_interp", "ssim_y_interp", "lpips_interp", "warp_error", "seconds_per_output_frame"],
}
EXTRA = {"peak_vram_gb": ("peak VRAM GB", "{:.1f}", 0)}
GPU_RERUN_GROUPS = {"steppe-wan2.1"}  # report card on the CPU, GPU re-run in results/cuda/
NOT_RANKED = {"wanvae-roundtrip", "ltxv-vae-roundtrip", "wan-vae-upscale2x-videolatents"}  # controls, not upscalers

# rows of the README's "improving the results" table: (section, group, method); post-processed outputs live in the
# "postprocess" group (models/postprocess: <source>+wl<k>[@<base>])
IMPROVEMENTS = [
    ("Reference points", "baselines", "lanczos"),
    ("Reference points", "swin2sr", "swin2sr-classical-x2"),
    ("Reference points", "wan-vae-upscale2x", "wan-vae-upscale2x"),
    ("Video models that use neighbouring frames", "basicvsrpp", "basicvsrpp-reds4"),
    ("Video models that use neighbouring frames", "basicvsr", "basicvsr-reds4"),
    ("Video models that use neighbouring frames", "basicvsrpp", "basicvsrpp-reds4+deh264"),
    ("Video models that use neighbouring frames", "edvr", "edvr-l"),
    ("Video models that use neighbouring frames", "vrt", "vrt-reds"),
    ("Video models that use neighbouring frames", "stream-diffvsr", "stream-diffvsr"),
    ("Generative models, then the low-band swap", "seedvr2", "seedvr2-3b"),
    ("Generative models, then the low-band swap", "postprocess", "seedvr2-3b+wl1"),
    ("Generative models, then the low-band swap", "postprocess", "seedvr2-3b+wl1@basicvsrpp-reds4"),
    ("Generative models, then the low-band swap", "realesrgan", "realesrgan-x2plus"),
    ("Generative models, then the low-band swap", "postprocess", "realesrgan-x2plus+wl1"),
    ("Generative models, then the low-band swap", "postprocess", "realesrgan-x2plus+wl1@basicvsrpp-reds4"),
    ("Generative models, then the low-band swap", "kandinsky6-vsr", "kandinsky6-vsr"),
    ("Generative models, then the low-band swap", "postprocess", "kandinsky6-vsr+wl1"),
    ("Generative models, then the low-band swap", "swiftvr", "swiftvr-clip8"),
    ("Generative models, then the low-band swap", "postprocess", "swiftvr-clip8+wl1"),
    ("Generative models, then the low-band swap", "infvsr", "infvsr"),
    ("Generative models, then the low-band swap", "postprocess", "infvsr+wl1"),
    ("Generative models, then the low-band swap", "flashvsr-plus", "flashvsr-plus-base"),
    ("Generative models, then the low-band swap", "postprocess", "flashvsr-plus-base+wl1"),
    ("Generative models, then the low-band swap", "dove", "dove"),
    ("Generative models, then the low-band swap", "postprocess", "dove+wl1"),
    ("Generative models, then the low-band swap", "sparkvsr", "sparkvsr"),
    ("Generative models, then the low-band swap", "postprocess", "sparkvsr+wl1"),
    ("Generative models, then the low-band swap", "star", "star-light"),
    ("Generative models, then the low-band swap", "postprocess", "star-light+wl1"),
]
# rows of results/figures/improvements_faces_<experiment>.jpg: (group, method, short label)
IMPROVEMENT_FIGURE = [
    ("baselines", "lanczos", "Lanczos"),
    ("basicvsrpp", "basicvsrpp-reds4", "BasicVSR++ REDS"),
    ("edvr", "edvr-l", "EDVR-L"),
    ("seedvr2", "seedvr2-3b", "SeedVR2 3B"),
    ("postprocess", "seedvr2-3b+wl1", "SeedVR2 3B, low band swapped"),
    ("realesrgan", "realesrgan-x2plus", "Real-ESRGAN x2plus"),
    ("postprocess", "realesrgan-x2plus+wl1@basicvsrpp-reds4", "Real-ESRGAN on BasicVSR++ low band"),
    ("kandinsky6-vsr", "kandinsky6-vsr", "Kandinsky 6.0 VSR 2.0"),
    ("postprocess", "kandinsky6-vsr+wl1", "Kandinsky, low band swapped"),
]
IMPROVEMENT_COLUMNS = [("sr2x_ref", "lpips"), ("sr2x_ref", "dists"), ("sr2x_ref", "psnr_y"),
                       ("sr2x_native", "bp_psnr_y"), ("sr2x_native", "warp_error"), ("sr2x_native", "hff"),
                       ("sr2x_native", "musiq"), ("sr2x_native", "seconds_per_output_frame")]


def label(method: str) -> str:
    if method in LABELS:
        return LABELS[method]
    post = re.fullmatch(r"(?P<source>.+)\+wl(?P<levels>\d+)(@(?P<base>.+))?", method)
    if post:  # models/postprocess outputs
        base = label(post["base"]) if post["base"] else "Lanczos"
        return f"{label(post['source'])} → low band from {base} (wl{post['levels']})"
    pre = re.fullmatch(r"(?P<model>.+)\+deh264", method)
    if pre:
        return f"{label(pre['model'])} after 1xDeH264 clean-up"
    return method


def run_tables(group: str, experiment: str) -> dict[str, dict] | None:
    """
    Groups whose report card was made on the CPU and re-run on the GPU (Steppe): their rows come from the GPU run's
    tables (models/<group>/results/cuda/), so quality and speed are from one run and the comparison does not depend on
    which run's outputs the metrics cache last saw.
    """
    path = ROOT / "models" / group / "results" / "cuda" / f"{experiment}.json"
    if group not in GPU_RERUN_GROUPS or not path.exists():
        return None
    return {row["method"]: row for row in json.loads(path.read_text(encoding="utf-8"))
            if row["group"] == group and row["complete"]}


def method_mean(group: str, experiment: str, method: str, clips: list[str]) -> dict | None:
    """mean metrics of one method over the experiment's clips (None unless it has metrics for every clip)"""
    tables = run_tables(group, experiment)
    if tables is not None:
        return dict(tables[method]["mean"]) if method in tables else None
    per_clip = {}
    for clip in clips:
        path = METRICS_DIR / group / experiment / clip / f"{method}.json"
        if path.exists():
            per_clip[clip] = json.loads(path.read_text(encoding="utf-8"))
    if sorted(per_clip) != sorted(clips):
        return None
    keys = sorted({k for r in per_clip.values() for k, v in r.items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool)})  # sorted: stable JSON output
    mean = {k: float(np.mean([r[k] for r in per_clip.values() if k in r])) for k in keys}
    vram = [mean[k] for k in mean if k.endswith("_peak_vram_gb")]
    if vram:
        mean["peak_vram_gb"] = max(vram)
    return mean


def rows(experiment: str) -> list[dict]:
    spec = load_spec()
    clips = spec["experiments"][experiment].get("clips", list(spec["clips"]))
    out = []
    for group, (model, methods) in MODELS.items():
        for method in methods:
            mean = method_mean(group, experiment, method, clips)
            if mean is None:
                continue
            out.append({"group": group, "model": model, "method": method, "label": label(method),
                        "default": method == methods[0] and group not in NO_DEFAULT, "mean": mean})
    return out


def render_improvements() -> str:
    """both experiments side by side for the IMPROVEMENTS rows that have results in both"""
    spec = load_spec()
    clips = {e: spec["experiments"][e].get("clips", list(spec["clips"])) for e in ("sr2x_ref", "sr2x_native")}
    table = []
    for section, group, method in IMPROVEMENTS:
        means = {e: method_mean(group, e, method, clips[e]) for e in clips}
        if all(means.values()):
            table.append((section, method, means))
    best = {}
    for experiment, column in IMPROVEMENT_COLUMNS:
        direction = METRICS[column][2]
        values = [m[experiment][column] for _, method, m in table if column in m[experiment] and method != "lanczos"]
        if direction and values:
            best[(experiment, column)] = max(values) if direction > 0 else min(values)
    names = {"lpips": "LPIPS ↓ (GT)", "dists": "DISTS ↓ (GT)", "psnr_y": "PSNR-Y dB ↑ (GT)",
             "bp_psnr_y": "back-proj. PSNR-Y dB ↑ (real)", "warp_error": "warp error ↓ (real)", "hff": "hff (real)",
             "musiq": "MUSIQ ↑ (real)", "seconds_per_output_frame": "s / 1280x960 frame"}
    lines = ["| method | " + " | ".join(names[c] for _, c in IMPROVEMENT_COLUMNS) + " |",
             "|---|" + "---:|" * len(IMPROVEMENT_COLUMNS)]
    current = None
    for section, method, means in table:
        if section != current:
            lines.append(f"| ***{section}*** |" + " |" * len(IMPROVEMENT_COLUMNS))
            current = section
        cells = []
        for experiment, column in IMPROVEMENT_COLUMNS:
            value = means[experiment].get(column)
            text = fmt(column, value)
            if value is not None and (experiment, column) in best and np.isclose(value, best[(experiment, column)]):
                text = f"**{text}**"
            cells.append(text)
        lines.append(f"| {label(method)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def fmt(metric: str, value: float | None) -> str:
    if value is None:
        return "–"
    if metric == "seconds_per_output_frame" and value < 0.1:
        return f"{value:.3f}"
    spec = METRICS.get(metric) or EXTRA[metric]
    return spec[1].format(value)


def header(metric: str) -> str:
    return (METRICS.get(metric) or EXTRA[metric])[0]


def render(experiment: str, only_defaults: bool) -> str:
    table = [r for r in rows(experiment) if r["default"] or not only_defaults]
    columns = [c for c in COLUMNS[experiment] if any(c in r["mean"] for r in table)]
    best = {}
    ranked = [r for r in table if r["method"] not in NOT_RANKED]
    for column in columns:
        direction = (METRICS.get(column) or EXTRA[column])[2]
        values = [r["mean"][column] for r in ranked if column in r["mean"]]
        if direction and values:
            best[column] = max(values) if direction > 0 else min(values)
    sort_key = {"sr2x_ref": ("lpips", 1), "sr2x_native": ("bp_psnr_y", -1), "vfi2x_ref": ("lpips_interp", 1)}[experiment]
    table.sort(key=lambda r: sort_key[1] * r["mean"].get(sort_key[0], np.inf * sort_key[1]))
    lines = ["| model | method | " + " | ".join(header(c) for c in columns) + " |",
             "|---|---|" + "---:|" * len(columns)]
    for r in table:
        cells = []
        for column in columns:
            value = r["mean"].get(column)
            text = fmt(column, value)
            if value is not None and column in best and r["method"] not in NOT_RANKED and np.isclose(value, best[column]):
                text = f"**{text}**"
            cells.append(text)
        name = r["label"] + (" *(control)*" if r["method"] in NOT_RANKED else "")
        lines.append(f"| {r['model']} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_tables() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    spec = load_spec()
    for experiment in COLUMNS:
        table = rows(experiment)
        if not table:
            continue
        (RESULTS / f"leaderboard_{experiment}.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
        (RESULTS / f"leaderboard_{experiment}.md").write_text(
            f"# {spec['experiments'][experiment]['title']}\n\nMean over the clips; best real method per column in bold; "
            f"controls are not ranked.\n\n{render(experiment, False)}\n", encoding="utf-8")
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    pattern = re.compile(r"(<!-- leaderboard (?P<args>[^>]*?) -->\n)(?P<body>.*?)(<!-- /leaderboard -->)", re.S)

    def replace(match: re.Match) -> str:
        args = dict(part.split("=", 1) for part in match.group("args").split())
        return match.group(1) + render(args["experiment"], args.get("methods") == "defaults") + "\n" + match.group(4)

    text = pattern.sub(replace, text)
    improvements = re.compile(r"(<!-- improvements -->\n)(?P<body>.*?)(<!-- /improvements -->)", re.S)
    text = improvements.sub(lambda m: m.group(1) + render_improvements() + "\n" + m.group(3), text)
    readme.write_text(text, encoding="utf-8")


# --- figures -----------------------------------------------------------------------------------------------------
def figure_methods(experiment: str) -> list[tuple[str, str]]:
    """(group, method) of every model's default that ran on all clips, in MODELS order"""
    have = {(r["group"], r["method"]) for r in rows(experiment)}
    picks = [(g, m[0]) for g, (_, m) in MODELS.items()
             if (g, m[0]) in have and g != "frame-interpolation" and g not in NO_DEFAULT]
    return picks


def load(group: str, experiment: str, clip: str, method: str):
    if method in ("input", "reference"):
        path = INPUTS / experiment / clip / f"{method}.npy"
    else:
        path = OUTPUTS / group / experiment / clip / f"{method}.npy"
    return np.load(path, mmap_mode="r") if path.exists() else None


def faces(experiment: str, frame_index: int, out: Path, picks: list[tuple[str, str, str]] | None = None,
          subtitle: str = "every model's default") -> None:
    """picks: (group, method, label) rows; default: every model's default method"""
    spec = load_spec()
    clips = [c for c in spec["clips"] if "face" in spec["clips"][c]]
    picks = picks if picks is not None else [(g, m, label(m)) for g, m in figure_methods(experiment)]
    methods = ([("", "input", "Input")] + ([("", "reference", "Ground truth")] if experiment == "sr2x_ref" else [])
               + picks)
    tile, pad, label_w, head_h, top_h = (192, 144), 6, 300, 64, 26
    canvas = Image.new("RGB", (label_w + len(clips) * (tile[0] + pad), head_h + top_h + len(methods) * (tile[1] + pad)), SURFACE)
    draw = ImageDraw.Draw(canvas)
    meta = json.loads((INPUTS / experiment / clips[0] / "meta.json").read_text(encoding="utf-8"))
    draw.text((pad, 8), f"Faces · {experiment} · frame {frame_index} · {subtitle}", fill=TEXT, font=font(20, bold=True))
    draw.text((pad, 36), f"64x48 px box of the 640x480 frame around the soloist's face; nearest-neighbour zoom of the "
              f"{meta['target_size'][0]}x{meta['target_size'][1]} output (input: of the {meta['input_size'][0]}x{meta['input_size'][1]} input).",
              fill=TEXT_2, font=font(14))
    for col, clip in enumerate(clips):
        draw.text((label_w + col * (tile[0] + pad), head_h), clip, fill=TEXT, font=font(15, bold=True))
    for row, (group, method, text) in enumerate(methods):
        y0 = head_h + top_h + row * (tile[1] + pad)
        draw.text((pad, y0 + tile[1] // 2 - 10), text, fill=TEXT, font=font(14, bold=method in ("input", "reference")))
        for col, clip in enumerate(clips):
            frames = load(group, experiment, clip, method)
            if frames is None:
                continue
            cx, cy = spec["clips"][clip]["face"]
            scale = frames.shape[2] / 640
            box = (int((cx - 32) * scale), int((cy - 24) * scale), int(64 * scale), int(48 * scale))
            canvas.paste(crop(frames[frame_index], box, tile), (label_w + col * (tile[0] + pad), y0))
    canvas.save(out, quality=92)


def crops(experiment: str, clip: str, frame_index: int, out: Path) -> None:
    spec = load_spec()
    x, y, w, h = spec["clips"][clip]["roi"]
    meta = json.loads((INPUTS / experiment / clip / "meta.json").read_text(encoding="utf-8"))
    out_w = meta["target_size"][0]
    s_out, s_in = out_w / 640, meta["input_size"][0] / 640
    display = (int(w * 1.6), int(h * 1.6))
    methods = [("", "input")] + ([("", "reference")] if experiment == "sr2x_ref" else []) + figure_methods(experiment)
    tiles = []
    for group, method in methods:
        frames = load(group, experiment, clip, method)
        if frames is None:
            continue
        s = s_in if method == "input" else s_out
        text = {"input": "Input", "reference": "Ground truth"}.get(method, label(method))
        tiles.append((text, crop(frames[frame_index], (int(x * s), int(y * s), int(w * s), int(h * s)), display)))
    labelled_grid(tiles, 4, f"{experiment} · {clip} · frame {frame_index} · every model's default",
                  f"{spec['experiments'][experiment]['title']}.\nCrop {w}x{h} px of the 640x480 frame at ({x},{y}), "
                  f"shown at {display[0]}x{display[1]} (nearest neighbour).").save(out, quality=90)


def short_label(method: str) -> str:
    return label(method).replace(" (4x→Lanczos)", "").replace(" (→Lanczos)", "").replace(" (per frame)", "")


def place_labels(fig, ax, points: list[tuple[float, float, str]]) -> None:
    """annotates each point at the first offset where its text overlaps neither a label placed before nor a point
    (greedy, top to bottom); labels moved away from their point get a thin leader line"""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_display = ax.transData.transform
    from matplotlib.transforms import Bbox

    taken = [Bbox.from_bounds(*(to_display((x, y)) - 5), 10, 10) for x, y, _ in points]  # the markers
    offsets = [(6, 0)] + [(dx, dy) for dy in (-12, 12, -24, 24, -36, 36, -48, 48, -60, 60, -72, 72)
                          for dx in (8, -8, 40, -40)] + [(-6, 0)]
    for x, y, text in sorted(points, key=lambda p: (-p[1], p[0])):
        for i, (dx, dy) in enumerate(offsets):
            kwargs = dict(xytext=(dx, dy), textcoords="offset points", fontsize=8, color=TEXT, va="center",
                          ha="left" if dx > 0 else "right")
            ann = ax.annotate(text, (x, y), **kwargs)
            box = ann.get_window_extent(renderer).expanded(1.04, 1.25)
            if not any(box.overlaps(other) for other in taken) or i == len(offsets) - 1:
                taken.append(box)
                if i > 0:  # moved: redraw with a leader line
                    ann.remove()
                    ax.annotate(text, (x, y), arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.5, shrinkA=0,
                                                              shrinkB=4), **kwargs)
                break
            ann.remove()

def charts(out_dir: Path) -> None:
    ref = {r["method"]: r for r in rows("sr2x_ref")}
    native = {r["method"]: r for r in rows("sr2x_native")}
    picks = [m for g, m in figure_methods("sr2x_ref")]
    color_of = {"baselines": "#666666"}
    palette = ["#257de0", "#f47230", "#00b894", "#8e44ad", "#e84393", "#c9a227", "#1b4f72", "#d63031", "#6ab04c", "#6c5ce7", "#00cec9", "#a0522d"]
    groups = [g for g in MODELS if g not in color_of]
    for i, g in enumerate(groups):
        color_of[g] = palette[i % len(palette)]

    # 1) fidelity (PSNR-Y) vs perceptual distance (LPIPS) on sr2x_ref
    fig, ax = plt.subplots(figsize=(10, 6.6), dpi=130)
    style(ax)
    points = []
    for m in picks:
        r = ref[m]
        ax.scatter(r["mean"]["psnr_y"], r["mean"]["lpips"], s=60, color=color_of[r["group"]], zorder=3)
        points.append((r["mean"]["psnr_y"], r["mean"]["lpips"], short_label(m)))
    place_labels(fig, ax, points)
    ax.set_xlabel("PSNR-Y dB vs ground truth (higher = more faithful)")
    ax.set_ylabel("LPIPS (lower = perceptually closer)")
    ax.set_title("320x240 → 640x480 against the original frames (mean of 4 clips)", loc="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out_dir / "chart_fidelity_vs_perception.png")
    plt.close(fig)

    # 2) temporal stability and speed on sr2x_native, one bar per model default
    native_picks = [m for g, m in figure_methods("sr2x_native")]
    for key, title, file, log in [
        ("warp_error", "Temporal instability on the real video: warp error at 1280x960 (lower = steadier; the input's own level is the dashed line)", "chart_warp_error.png", False),
        ("seconds_per_output_frame", "GPU seconds per 1280x960 output frame, RTX 4090 Laptop (16 GB), log scale (Lanczos: CPU)", "chart_speed.png", True),
    ]:
        items = sorted([(native[m]["mean"].get(key), m) for m in native_picks if key in native[m]["mean"]])
        fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(items) + 1.4), dpi=130)
        style(ax)
        ax.barh([label(m) for _, m in items], [v for v, _ in items], color=[color_of[native[m]["group"]] for _, m in items], height=0.6)
        for i, (v, _) in enumerate(items):
            ax.text(v, i, f" {v:.2f}" if v < 10 else f" {v:.0f}", va="center", fontsize=8, color=TEXT)
        if key == "warp_error":
            level = np.mean([native[m]["mean"]["input_warp_error"] for m in native_picks if "input_warp_error" in native[m]["mean"]])
            ax.axvline(level, color=TEXT_2, ls="--", lw=1)
        if log:
            ax.set_xscale("log")
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=10, color=TEXT, wrap=True)
        fig.tight_layout()
        fig.savefig(out_dir / file)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()
    write_tables()
    if args.skip_figures:
        return
    out_dir = RESULTS / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = load_spec()
    for experiment in ("sr2x_native", "sr2x_ref"):
        if figure_methods(experiment):
            faces(experiment, 24, out_dir / f"faces_{experiment}.jpg")
            faces(experiment, 24, out_dir / f"improvements_faces_{experiment}.jpg", IMPROVEMENT_FIGURE,
                  "faithful video models and the low-band swap")
            for clip in spec["clips"]:
                crops(experiment, clip, 24, out_dir / f"crops_{experiment}_{clip}.jpg")
    charts(out_dir)


if __name__ == "__main__":
    main()
