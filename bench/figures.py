"""
Visual material for a model's report card, written to models/<group>/results/figures/:
    crops_<experiment>_<clip>.jpg     same region, same frame, every method (pixel-exact, nearest-neighbour zoom)
    frame_sr2x_native_<clip>.jpg      full 1280x960 frame, Lanczos vs the default model
    faces_<experiment>.jpg            the soloist's face in every clip, every method (zoomed)
    compare_sr2x_native.mp4           side-by-side Lanczos | model on all clips (1:1 pixels of the 1280x960 output)
    demo_st2x_<clip>.mp4 / compare_st2x_<clip>.mp4   2x space + 2x time demo at 50 fps
    chart_*.png                       metric charts (reference palette of the dataviz method, validated)
    chart_speed_<run>_<run>.png       --compare-runs only: phase timings of several runs (e.g. CPU vs GPU) side by side

    uv run python figures.py --group steppe-wan2.1 --default steppe-200M-1step
    uv run python figures.py --group steppe-wan2.1 --default steppe-200M-1step --compare-runs "cpu=CPU" "cuda=GPU"
"""

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from common import INPUTS, OUTPUTS, ROOT, ffmpeg_tool, load_spec  # noqa: E402

# matplotlib bundles DejaVu Sans, so the panels render identically on Linux, Windows and macOS
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONT = str(FONT_DIR / "DejaVuSans.ttf")
FONT_BOLD = str(FONT_DIR / "DejaVuSans-Bold.ttf")
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3 (all-pairs validated, light surface)

NAMES = {
    "input": "Input (nearest zoom)",
    "reference": "Ground truth (original)",
    "bicubic": "Bicubic",
    "lanczos": "Lanczos",
    "wanvae-roundtrip": "Wan VAE round-trip + Lanczos",
    "wanvae-floor": "Wan VAE floor (GT enc→dec)",
    "steppe-200M-1step": "Steppe 200M 1-step (default)",
    "steppe-20M-1step": "Steppe 20M 1-step (lite)",
    "steppe-200M-base": "Steppe 200M base, 20 steps",
    "steppe-200M-1step_hff-off": "200M 1-step, hff off",
    "steppe-200M-1step_hff0.3": "200M 1-step, hff 0.3",
    "steppe-200M-1step_hff0.6": "200M 1-step, hff 0.6",
    "steppe-200M-1step_hff1.0": "200M 1-step, hff 1.0",
    "steppe-200M-1step_g2": "200M 1-step, guidance 2",
    "steppe-200M-1step_seed1": "200M 1-step, seed 1",
    "steppe-200M-1step_win4": "200M 1-step, temporal window 4",
    "steppe-200M-1step@fp32vae": "200M 1-step, fp32 VAE",
    "steppe-200M-1step@tiles2x2": "200M 1-step, 2x2 decode tiles",
    "realesrgan-x2plus": "Real-ESRGAN x2plus",
    "realesrgan-x4plus": "Real-ESRGAN x4plus (4x→Lanczos)",
    "swin2sr-realworld-x4": "Swin2SR real-world x4 (→Lanczos)",
    "swin2sr-classical-x2": "Swin2SR classical x2",
    "swin2sr-compressed-x4": "Swin2SR compressed x4 (→Lanczos)",
    "wan-vae-upscale2x": "Wan VAE upscale2x (per frame)",
    "wan-vae-upscale2x-videolatents": "Wan VAE upscale2x (video latents)",
    "ltxv-upscaler": "LTX-Video spatial upscaler",
    "ltxv-vae-roundtrip": "LTX VAE round-trip + Lanczos",
    "sd-x2-latent": "SD x2 latent upscaler",
    "seedvr2-3b": "SeedVR2 3B",
    "seedvr2-7b": "SeedVR2 7B (fp8)",
    "flashvsr-plus-base": "FlashVSR+ Base",
    "flashvsr-plus-turbo": "FlashVSR+ Turbo",
    "swiftvr": "SwiftVR",
    "swiftvr-clip8": "SwiftVR (8-frame chunks)",
    "infvsr": "InfVSR",
    "kandinsky6-vsr": "Kandinsky 6.0 VSR 2.0",
    "span-2x-nomosuni": "SPAN 2x NomosUni (multi-JPEG)",
    "atd-4x-realwebphoto": "ATD 4x RealWebPhoto (→Lanczos)",
    "basicvsr-reds4": "BasicVSR REDS (4x→Lanczos)",
    "basicvsrpp-reds4": "BasicVSR++ REDS (4x→Lanczos)",
    "basicvsrpp-vimeo-bd": "BasicVSR++ Vimeo BD (4x→Lanczos)",
    "basicvsrpp-reds4+deh264": "BasicVSR++ REDS after 1xDeH264",
    "sparkvsr-ref-basicvsrpp-reds4": "SparkVSR, BasicVSR++ keyframe",
    "realbasicvsr": "RealBasicVSR (4x→Lanczos)",
    "realbasicvsr-wogan": "RealBasicVSR w/o GAN (4x→Lanczos)",
    "vrt-reds": "VRT REDS (4x→Lanczos)",
    "vrt-vimeo-bd": "VRT Vimeo BD (4x→Lanczos)",
    "edvr-l": "EDVR-L (4x→Lanczos)",
    "dove": "DOVE",
    "sparkvsr": "SparkVSR (no keyframe)",
    "stream-diffvsr": "Stream-DiffVSR (4x→Lanczos)",
    "star-light": "STAR (light degradation)",
    "rife-4.26": "RIFE 4.26",
    "film": "FILM",
    "repeat": "Frame repeat",
    "blend": "Linear blend",
    "minterpolate": "ffmpeg minterpolate (MCI)",
    "lanczos+blend": "Lanczos + blend",
    "lanczos+minterpolate": "Lanczos + minterpolate",
}


def name(method: str) -> str:
    return NAMES.get(method, method)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


def load(group: str, experiment: str, clip: str, method: str) -> np.ndarray | None:
    if method in ("input", "reference"):
        path = INPUTS / experiment / clip / f"{method}.npy"
    else:
        path = OUTPUTS / group / experiment / clip / f"{method}.npy"
        if not path.exists():
            path = OUTPUTS / "baselines" / experiment / clip / f"{method}.npy"
    return np.load(path, mmap_mode="r") if path.exists() else None


def crop(frame: np.ndarray, box: tuple[int, int, int, int], display: tuple[int, int]) -> Image.Image:
    x, y, w, h = box
    return Image.fromarray(np.ascontiguousarray(frame[y:y + h, x:x + w])).resize(display, Image.Resampling.NEAREST)


def labelled_grid(tiles: list[tuple[str, Image.Image]], columns: int, title: str, subtitle: str) -> Image.Image:
    tile_w, tile_h = tiles[0][1].size
    pad, label_h = 8, 30
    head_h = 46 + 20 * (subtitle.count("\n") + 1)
    rows = -(-len(tiles) // columns)
    canvas = Image.new("RGB", (pad + columns * (tile_w + pad), head_h + rows * (label_h + tile_h + pad)), SURFACE)
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), title, fill=TEXT, font=font(20, bold=True))
    draw.text((pad, 36), subtitle, fill=TEXT_2, font=font(14))
    for index, (label, image) in enumerate(tiles):
        col, row = index % columns, index // columns
        x0 = pad + col * (tile_w + pad)
        y0 = head_h + row * (label_h + tile_h + pad)
        draw.text((x0, y0 + 6), label, fill=TEXT, font=font(15))
        canvas.paste(image, (x0, y0 + label_h))
    return canvas


def crops_figure(group: str, experiment: str, clip: str, methods: list[str], frame_index: int, out: Path) -> None:
    spec = load_spec()
    meta = json.loads((INPUTS / experiment / clip / "meta.json").read_text(encoding="utf-8"))
    x, y, w, h = spec["clips"][clip]["roi"]  # in original 640x480 coordinates
    in_w = meta["input_size"][0]
    out_w = meta["target_size"][0]
    scale_out = out_w / 640  # 640x480 -> output coordinates
    display_zoom = 2 if out_w <= 640 else 1
    display = (int(w * scale_out * display_zoom), int(h * scale_out * display_zoom))
    tiles = []
    for method in methods:
        frames = load(group, experiment, clip, method)
        if frames is None:
            continue
        if method == "input":
            if meta["input_frames"] != meta["target_frames"]:
                continue
            s = in_w / 640
            box = (int(x * s), int(y * s), int(w * s), int(h * s))
        else:
            box = (int(x * scale_out), int(y * scale_out), int(w * scale_out), int(h * scale_out))
        tiles.append((name(method), crop(frames[frame_index], box, display)))
    zoom = f"{display_zoom}x nearest-neighbour zoom of the {meta['target_size'][0]}x{meta['target_size'][1]} output" if display_zoom > 1 else f"1:1 pixels of the {meta['target_size'][0]}x{meta['target_size'][1]} output"
    title = f"{experiment} · {clip} · frame {frame_index}"
    subtitle = f"{spec['experiments'][experiment]['title']}.\nCrop {w}x{h} px of the 640x480 frame at ({x},{y}); {zoom}."
    labelled_grid(tiles, 3 if display[0] >= 380 else 4, title, subtitle).save(out, quality=92)


def faces_figure(group: str, experiment: str, methods: list[str], frame_index: int, out: Path) -> None:
    """Rows = methods, columns = clips: a 64x48 px (640x480 coordinates) box around the soloist's face, zoomed."""
    spec = load_spec()
    clips = [c for c in spec["experiments"][experiment].get("clips", list(spec["clips"])) if "face" in spec["clips"][c]]
    meta = json.loads((INPUTS / experiment / clips[0] / "meta.json").read_text(encoding="utf-8"))
    tile = (288, 216)
    pad, label_w, head_h, top_h = 8, 250, 64, 26
    rows = [m for m in methods if load(group, experiment, clips[0], m) is not None]
    canvas = Image.new("RGB", (label_w + len(clips) * (tile[0] + pad), head_h + top_h + len(rows) * (tile[1] + pad)), SURFACE)
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), f"Faces · {experiment} · frame {frame_index}", fill=TEXT, font=font(20, bold=True))
    (iw, ih), (tw, th), s = meta["input_size"], meta["target_size"], meta["input_size"][0] / 640
    draw.text((pad, 36), f"64x48 px box of the 640x480 frame around the soloist's face (~{10 * s:.0f}-{20 * s:.0f} px tall in the "
              f"{iw}x{ih} input), nearest-neighbour zoom of the {tw}x{th} output.", fill=TEXT_2, font=font(14))
    for col, clip in enumerate(clips):
        draw.text((label_w + col * (tile[0] + pad), head_h), clip, fill=TEXT, font=font(15, bold=True))
    for row, method in enumerate(rows):
        y0 = head_h + top_h + row * (tile[1] + pad)
        draw.text((pad, y0 + tile[1] // 2 - 10), name(method), fill=TEXT, font=font(14))
        for col, clip in enumerate(clips):
            frames = load(group, experiment, clip, method)
            if frames is None:
                continue
            cx, cy = spec["clips"][clip]["face"]
            scale = frames.shape[2] / 640
            box = (int((cx - 32) * scale), int((cy - 24) * scale), int(64 * scale), int(48 * scale))
            canvas.paste(crop(frames[frame_index], box, tile), (label_w + col * (tile[0] + pad), y0))
    canvas.save(out, quality=92)


def full_frame(group: str, clip: str, default: str, out: Path) -> None:
    left, right = load(group, "sr2x_native", clip, "lanczos"), load(group, "sr2x_native", clip, default)
    if left is None or right is None:
        return
    tiles = [(name("lanczos"), Image.fromarray(np.ascontiguousarray(left[24]))), (name(default), Image.fromarray(np.ascontiguousarray(right[24])))]
    labelled_grid(tiles, 2, f"sr2x_native · {clip} · frame 24 (full 1280x960)", f"Left: classical Lanczos 2x. Right: {name(default)}. Open at 100% to compare.").save(out, quality=88)


def encode_video(frames: list[np.ndarray], fps: float, out: Path, crf: int = 17) -> None:
    height, width = frames[0].shape[:2]
    command = [ffmpeg_tool("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-framerate", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
               "-pix_fmt", "yuv420p", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-color_primaries", "bt709",
               "-color_trc", "bt709", "-colorspace", "bt709", "-movflags", "+faststart", str(out)]
    subprocess.run(command, input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames), check=True)


def label_strip(width: int, text: str) -> np.ndarray:
    strip = Image.new("RGB", (width, 32), (20, 20, 20))
    ImageDraw.Draw(strip).text((10, 6), text, fill=(240, 240, 240), font=font(17))
    return np.asarray(strip)


def side_by_side(left: np.ndarray, right: np.ndarray, left_label: str, right_label: str, center: tuple[int, int], size=(640, 480)) -> list[np.ndarray]:
    height, width = left.shape[1:3]
    cx, cy = center
    x0 = int(np.clip(cx - size[0] // 2, 0, width - size[0]))
    y0 = int(np.clip(cy - size[1] // 2, 0, height - size[1]))
    frames = []
    for a, b in zip(left, right):
        a = np.asarray(a[y0:y0 + size[1], x0:x0 + size[0]])
        b = np.asarray(b[y0:y0 + size[1], x0:x0 + size[0]])
        top = np.concatenate([label_strip(size[0], left_label), label_strip(size[0], right_label)], axis=1)
        body = np.concatenate([a, np.full((size[1], 4, 3), 20, np.uint8), b], axis=1)[:, : 2 * size[0]]
        frames.append(np.concatenate([top, body], axis=0))
    return frames


def videos(group: str, default: str, out_dir: Path) -> None:
    spec = load_spec()
    sequence = []
    for clip in spec["clips"]:
        left, right = load(group, "sr2x_native", clip, "lanczos"), load(group, "sr2x_native", clip, default)
        if left is None or right is None:
            continue
        x, y, w, h = spec["clips"][clip]["roi"]
        sequence += side_by_side(left, right, f"Lanczos 2x  ·  {clip}", f"{name(default)}", (2 * (x + w // 2), 2 * (y + h // 2)))
    if sequence:
        encode_video(sequence, 25, out_dir / "compare_sr2x_native.mp4")
    for clip in spec["experiments"]["st2x_native"].get("clips", []):
        steppe = load(group, "st2x_native", clip, default)
        classical = load(group, "st2x_native", clip, "lanczos+minterpolate")
        if steppe is None:
            continue
        encode_video(list(steppe), 50, out_dir / f"demo_st2x_{clip}.mp4", crf=18)
        if classical is not None:
            x, y, w, h = spec["clips"][clip]["roi"]
            encode_video(side_by_side(classical, steppe, "Lanczos + minterpolate (50 fps)", f"Steppe 2x space + 2x time (50 fps)",
                                      (2 * (x + w // 2), 2 * (y + h // 2))), 50, out_dir / f"compare_st2x_{clip}.mp4")


# --- charts ------------------------------------------------------------------------------------------------------
def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def family(method: str) -> int:
    if method.startswith("steppe"):
        return 2
    if method.startswith("wanvae"):
        return 1
    return 0


def table(group: str, experiment: str, run: str = "cpu") -> dict[str, dict]:
    """run: cpu = results/ (the report's run), anything else = results/<run>/ (evaluate.py --run)"""
    path = ROOT / "models" / group / "results" / ("" if run == "cpu" else run) / f"{experiment}.json"
    if not path.exists():
        return {}
    return {row["method"]: row for row in json.loads(path.read_text(encoding="utf-8")) if row["complete"]}


def chart_tradeoff(group: str, out: Path) -> None:
    rows = table(group, "sr2x_ref")
    # complete rows only: the seed / window ablations cover two clips, so their means are not comparable
    methods = [m for m in rows if m in NAMES and "@" not in m and rows[m]["complete"]
               and m not in ("repeat", "blend", "minterpolate")]
    if not methods:
        return
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    variants = [m for m in methods if m.startswith("steppe-200M-1step_")]  # hff / guidance sweep: one unlabelled cloud
    families = ["Classical resampling", "Wan VAE only (no upscaler)", "Steppe"]
    for index, label in enumerate(families):
        main = [m for m in methods if family(m) == index and m not in variants]
        ax.scatter([rows[m]["mean"]["lpips"] for m in main], [rows[m]["mean"]["psnr_y"] for m in main], s=64,
                   color=SERIES[index], edgecolors=SURFACE, linewidths=2, label=label, zorder=3)
    if variants:
        ax.scatter([rows[m]["mean"]["lpips"] for m in variants], [rows[m]["mean"]["psnr_y"] for m in variants], s=40,
                   facecolors=SURFACE, edgecolors=SERIES[2], linewidths=1.5, label="Steppe 200M 1-step, hff / guidance sweep", zorder=2)
    offsets = {"steppe-200M-1step": (8, -12), "steppe-200M-base": (-6, 8)}
    for m in methods:
        if m in variants:
            continue
        mean = rows[m]["mean"]
        dx, dy = offsets.get(m, (6, 4))
        ax.annotate(name(m), (mean["lpips"], mean["psnr_y"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.5, color=TEXT, ha="right" if dx < 0 else "left")
    ax.set_xlabel("LPIPS vs original frames  (lower is better →  left)", color=TEXT, fontsize=10)
    ax.set_ylabel("PSNR-Y, dB  (higher is better)", color=TEXT, fontsize=10)
    ax.set_title("Fidelity on the soft source: 320x240 → 640x480, mean of 4 clips", color=TEXT, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def chart_hff(group: str, out: Path) -> None:
    rows = table(group, "sr2x_ref")
    settings = [("off", "steppe-200M-1step_hff-off"), ("0.3", "steppe-200M-1step_hff0.3"), ("0.6", "steppe-200M-1step_hff0.6"),
                ("0.9", "steppe-200M-1step"), ("1.0", "steppe-200M-1step_hff1.0")]
    settings = [(label, m) for label, m in settings if m in rows]
    if len(settings) < 3:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    labels = [label for label, _ in settings]
    panels = [("hff", "Measured output hff", "reference_hff", "original frames"),
              ("lpips", "LPIPS vs original (lower is better)", None, None),
              ("psnr_y", "PSNR-Y vs original, dB", None, None)]
    for ax, (key, title, ref_key, ref_label) in zip(axes, panels):
        style(ax)
        values = [rows[m]["mean"][key] for _, m in settings]
        ax.plot(range(len(values)), values, color=SERIES[0], linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
        if ref_key:
            ref = rows[settings[0][1]]["mean"][ref_key]
            ax.axhline(ref, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
            ax.annotate(ref_label, (len(values) - 1, ref), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8, color=TEXT_2)
        if key != "hff" and "lanczos" in rows:
            ref = rows["lanczos"]["mean"][key]
            ax.axhline(ref, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
            ax.annotate("Lanczos", (len(values) - 1, ref), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8, color=TEXT_2)
        ax.set_xticks(range(len(values)), labels)
        ax.set_xlabel("hff setting (Steppe 200M 1-step)", color=TEXT, fontsize=9)
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def chart_speed(group: str, out: Path) -> None:
    bars = []
    for experiment, label in (("sr2x_native", "640x480 → 1280x960"), ("sr2x_ref", "320x240 → 640x480"), ("vfi2x_ref", "12.5 → 25 fps @ 640x480")):
        rows = table(group, experiment)
        for method in ("steppe-20M-1step", "steppe-200M-1step", "steppe-200M-base", "wanvae-roundtrip"):
            if method in rows and "decode_seconds" in rows[method]["mean"]:
                mean = rows[method]["mean"]
                frames = mean["frames"]
                bars.append((f"{name(method).replace(' (default)', '').replace(' (lite)', '')}\n{label}",
                             [mean.get("encode_seconds", 0) / frames, mean.get("upscale_seconds", 0) / frames, mean.get("decode_seconds", 0) / frames]))
    if not bars:
        return
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(bars) + 1.4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.grid(True, axis="x", color=GRID)
    ax.grid(False, axis="y")
    parts = ["VAE encode", "Steppe upscale", "VAE decode"]
    for index, part in enumerate(parts):
        left = [sum(b[1][:index]) for b in bars]
        ax.barh(range(len(bars)), [b[1][index] for b in bars], left=left, height=0.6, color=SERIES[index],
                edgecolor=SURFACE, linewidth=2, label=part)
    for index, (_, values) in enumerate(bars):
        ax.annotate(f"{sum(values):.1f} s", (sum(values), index), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars], fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel("CPU seconds per output frame (4-core Xeon, bf16, PyTorch 2.9)", color=TEXT, fontsize=9)
    ax.set_title("Where the time goes", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, ncol=3, loc="lower right", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def chart_speed_runs(group: str, runs: list[str], labels: list[str], out: Path) -> None:
    """
    The same phase breakdown as chart_speed for several runs (e.g. CPU and GPU), one panel per run. Each panel has
    its own x scale (the runs differ by an order of magnitude), so totals and the speed-up are written on the bars.
    """
    tables = {run: {e: table(group, e, run) for e in ("sr2x_native", "sr2x_ref", "vfi2x_ref")} for run in runs}
    rows, values = [], {run: [] for run in runs}
    for experiment, label in (("sr2x_native", "640x480 → 1280x960"), ("sr2x_ref", "320x240 → 640x480"), ("vfi2x_ref", "12.5 → 25 fps @ 640x480")):
        for method in ("steppe-20M-1step", "steppe-200M-1step", "steppe-200M-base", "wanvae-roundtrip"):
            means = [tables[run][experiment].get(method, {}).get("mean", {}) for run in runs]
            if not all("decode_seconds" in mean for mean in means):
                continue
            rows.append(f"{name(method).replace(' (default)', '').replace(' (lite)', '')}\n{label}")
            for run, mean in zip(runs, means):
                values[run].append([mean.get(k, 0) / mean["frames"] for k in ("encode_seconds", "upscale_seconds", "decode_seconds")])
    if not rows:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(4.6 * len(runs) + 1.6, 0.55 * len(rows) + 1.6), dpi=150, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    parts = ["VAE encode", "Steppe upscale", "VAE decode"]
    for panel, (ax, run, label) in enumerate(zip(axes, runs, labels)):
        style(ax)
        ax.grid(True, axis="x", color=GRID)
        ax.grid(False, axis="y")
        bars = values[run]
        for index, part in enumerate(parts):
            ax.barh(range(len(bars)), [b[index] for b in bars], left=[sum(b[:index]) for b in bars], height=0.6,
                    color=SERIES[index], edgecolor=SURFACE, linewidth=2, label=part)
        for index, bar in enumerate(bars):
            text = f"{sum(bar):.2f} s" if sum(bar) < 1 else f"{sum(bar):.1f} s"
            if panel:
                text += f"  ({sum(values[runs[0]][index]) / sum(bar):.0f}x faster)"
            ax.annotate(text, (sum(bar), index), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT)
        ax.set_xlim(0, max(sum(b) for b in bars) * (1.75 if panel else 1.3))
        ax.set_xlabel("seconds per output frame (own scale)", color=TEXT, fontsize=9)
        ax.set_title(label, color=TEXT, fontsize=10, loc="left")
    axes[0].set_yticks(range(len(rows)), rows, fontsize=8, color=TEXT)
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXT, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.06))
    fig.suptitle("Where the time goes, per device", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def generic_figures(group: str, default: str, skip_videos: bool, out_dir: Path) -> None:
    """Every other model: crops, faces and full frames of all of the group's methods next to the classical baselines."""
    spec = load_spec()
    methods = {e: sorted({p.stem for p in (OUTPUTS / group / e).glob("*/*.npy")}, key=lambda m: (m != default, m))
               for e in spec["experiments"]}
    for clip in spec["clips"]:
        if methods.get("sr2x_native"):
            crops_figure(group, "sr2x_native", clip, ["input", "lanczos"] + methods["sr2x_native"], 24, out_dir / f"crops_sr2x_native_{clip}.jpg")
            full_frame(group, clip, default, out_dir / f"frame_sr2x_native_{clip}.jpg")
        if methods.get("sr2x_ref"):
            crops_figure(group, "sr2x_ref", clip, ["reference", "input", "lanczos"] + methods["sr2x_ref"], 24, out_dir / f"crops_sr2x_ref_{clip}.jpg")
        if methods.get("vfi2x_ref"):
            crops_figure(group, "vfi2x_ref", clip, ["reference", "repeat", "blend", "minterpolate"] + methods["vfi2x_ref"], 49,
                         out_dir / f"crops_vfi2x_ref_{clip}.jpg")
    if methods.get("sr2x_native"):
        faces_figure(group, "sr2x_native", ["input", "lanczos"] + methods["sr2x_native"], 24, out_dir / "faces_sr2x_native.jpg")
    if methods.get("sr2x_ref"):
        faces_figure(group, "sr2x_ref", ["reference", "lanczos"] + methods["sr2x_ref"], 24, out_dir / "faces_sr2x_ref.jpg")
    if not skip_videos and methods.get("sr2x_native"):
        videos(group, default, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True)
    parser.add_argument("--default", required=True)
    parser.add_argument("--skip-videos", action="store_true")
    parser.add_argument("--compare-runs", nargs="+", metavar="RUN=LABEL",
                        help="only draw chart_speed_<runs>.png comparing runs, e.g. "
                             "'cpu=CPU: 4-core Xeon' 'cuda=GPU: RTX 4090 Laptop' (cpu = results/, else results/<run>/)")
    args = parser.parse_args()
    group, default = args.group, args.default
    out_dir = ROOT / "models" / group / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.compare_runs:
        runs, labels = zip(*(item.split("=", 1) for item in args.compare_runs))
        out = out_dir / f"chart_speed_{'_'.join(runs)}.png"
        chart_speed_runs(group, list(runs), list(labels), out)
        print(out.name)
        return
    spec = load_spec()
    if group != "steppe-wan2.1":
        generic_figures(group, default, args.skip_videos, out_dir)
        print("\n".join(sorted(p.name for p in out_dir.iterdir())))
        return
    native = ["input", "bicubic", "lanczos", "wanvae-roundtrip", "steppe-20M-1step", default, "steppe-200M-base"]
    reference = ["reference", "input", "lanczos", "wanvae-floor", "wanvae-roundtrip", "steppe-20M-1step", default, "steppe-200M-base"]
    sweep = ["reference", "steppe-200M-1step_hff-off", "steppe-200M-1step_hff0.3", "steppe-200M-1step_hff0.6", default,
             "steppe-200M-1step_hff1.0", "steppe-200M-1step_g2", "steppe-200M-1step_seed1", "steppe-200M-1step_win4"]
    temporal = ["reference", "repeat", "blend", "minterpolate", "wanvae-floor", "steppe-20M-1step", default]
    for clip in spec["clips"]:
        crops_figure(group, "sr2x_native", clip, native, 24, out_dir / f"crops_sr2x_native_{clip}.jpg")
        crops_figure(group, "sr2x_ref", clip, reference, 24, out_dir / f"crops_sr2x_ref_{clip}.jpg")
        crops_figure(group, "sr2x_ref", clip, sweep, 24, out_dir / f"crops_sr2x_ref_sweep_{clip}.jpg")
        crops_figure(group, "vfi2x_ref", clip, temporal, 49, out_dir / f"crops_vfi2x_ref_{clip}.jpg")
        full_frame(group, clip, default, out_dir / f"frame_sr2x_native_{clip}.jpg")
    faces_figure(group, "sr2x_native", ["input", "lanczos", "wanvae-roundtrip", "steppe-20M-1step", default, "steppe-200M-base"], 24,
                 out_dir / "faces_sr2x_native.jpg")
    faces_figure(group, "sr2x_ref", ["reference", "lanczos", "wanvae-floor", "wanvae-roundtrip", "steppe-20M-1step", default,
                                     "steppe-200M-base", "steppe-200M-1step_hff0.3", "steppe-200M-1step_hff-off"], 24,
                 out_dir / "faces_sr2x_ref.jpg")
    for clip in spec["experiments"]["st2x_native"].get("clips", []):
        crops_figure(group, "st2x_native", clip, ["lanczos+blend", "lanczos+minterpolate", default], 49, out_dir / f"crops_st2x_native_{clip}.jpg")
    chart_tradeoff(group, out_dir / "chart_ref_tradeoff.png")
    chart_hff(group, out_dir / "chart_hff_sweep.png")
    chart_speed(group, out_dir / "chart_speed.png")
    if not args.skip_videos:
        videos(group, default, out_dir)
    print("\n".join(sorted(p.name for p in out_dir.iterdir())))


if __name__ == "__main__":
    main()
