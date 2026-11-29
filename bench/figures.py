"""
Visual material for a model's report card, written to models/<group>/results/figures/:
    crops_<experiment>_<clip>.jpg     same region, same frame, every method (pixel-exact, nearest-neighbour zoom)
    frame_sr2x_native_<clip>.jpg      full 1280x960 frame, Lanczos vs the default model
    xt_sr2x_native_<clip>.png         x-t slices (one pixel row over time): flicker shows up as broken streaks
    compare_sr2x_native.mp4           side-by-side Lanczos | model on all clips (1:1 pixels of the 1280x960 output)
    demo_st2x_<clip>.mp4 / compare_st2x_<clip>.mp4   2x space + 2x time demo at 50 fps
    chart_*.png                       metric charts (reference palette of the dataviz method, validated)

    uv run python figures.py --group steppe-wan2.1 --default steppe-200M-1step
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

from common import INPUTS, OUTPUTS, ROOT, load_spec  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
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
    pad, label_h, head_h = 8, 30, 64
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
    meta = json.loads((INPUTS / experiment / clip / "meta.json").read_text())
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
    subtitle = f"{spec['experiments'][experiment]['title']}. Crop {w}x{h} px of the 640x480 frame at ({x},{y}); {zoom}."
    labelled_grid(tiles, 3 if display[0] >= 380 else 4, title, subtitle).save(out, quality=92)


def faces_figure(group: str, experiment: str, methods: list[str], frame_index: int, out: Path) -> None:
    """Rows = methods, columns = clips: a 64x48 px (640x480 coordinates) box around the soloist's face, zoomed."""
    spec = load_spec()
    clips = [c for c in spec["experiments"][experiment].get("clips", list(spec["clips"])) if "face" in spec["clips"][c]]
    meta = json.loads((INPUTS / experiment / clips[0] / "meta.json").read_text())
    tile = (288, 216)
    pad, label_w, head_h, top_h = 8, 250, 64, 26
    rows = [m for m in methods if load(group, experiment, clips[0], m) is not None]
    canvas = Image.new("RGB", (label_w + len(clips) * (tile[0] + pad), head_h + top_h + len(rows) * (tile[1] + pad)), SURFACE)
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), f"Faces · {experiment} · frame {frame_index}", fill=TEXT, font=font(20, bold=True))
    draw.text((pad, 36), f"64x48 px box of the 640x480 frame around the soloist's face (~15-20 px tall in the source), nearest-neighbour zoom of the {meta['target_size'][0]}x{meta['target_size'][1]} output.", fill=TEXT_2, font=font(14))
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
    labelled_grid(tiles, 2, f"sr2x_native · {clip} · frame 24 (full 1280x960)", "Left: classical Lanczos 2x. Right: Steppe. Open at 100% to compare.").save(out, quality=88)


def xt_slices(group: str, clip: str, methods: list[str], out: Path) -> None:
    spec = load_spec()
    x, y, w, h = spec["clips"][clip]["roi"]
    row = 2 * (y + h // 2)
    tiles = []
    for method in methods:
        frames = load(group, "sr2x_native", clip, method)
        if frames is None:
            continue
        if method == "input":
            strip = np.asarray(frames[:, row // 2, x:x + w])
            strip = np.repeat(np.repeat(strip, 2, axis=1), 6, axis=0)
        else:
            strip = np.repeat(np.asarray(frames[:, row, 2 * x:2 * x + 2 * w]), 6, axis=0)
        tiles.append((name(method), Image.fromarray(np.ascontiguousarray(strip))))
    labelled_grid(tiles, 2, f"x-t slices · sr2x_native · {clip}",
                  f"One pixel row (y={row} of 960) through the dancer, stacked over 49 frames (time runs down, 6 px per frame). Clean streaks = stable; broken, noisy streaks = flicker.").save(out)


def encode_video(frames: list[np.ndarray], fps: float, out: Path, crf: int = 17) -> None:
    height, width = frames[0].shape[:2]
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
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


def table(group: str, experiment: str) -> dict[str, dict]:
    path = ROOT / "models" / group / "results" / f"{experiment}.json"
    if not path.exists():
        return {}
    return {row["method"]: row for row in json.loads(path.read_text()) if row["complete"]}


def chart_tradeoff(group: str, out: Path) -> None:
    rows = table(group, "sr2x_ref")
    methods = [m for m in rows if m in NAMES and "@" not in m and m not in ("repeat", "blend", "minterpolate")]
    if not methods:
        return
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    families = ["Classical resampling", "Wan VAE only (no upscaler)", "Steppe"]
    for index, label in enumerate(families):
        xs = [rows[m]["mean"]["lpips"] for m in methods if family(m) == index]
        ys = [rows[m]["mean"]["psnr_y"] for m in methods if family(m) == index]
        ax.scatter(xs, ys, s=64, color=SERIES[index], edgecolors=SURFACE, linewidths=2, label=label, zorder=3)
    for m in methods:
        mean = rows[m]["mean"]
        ax.annotate(name(m).replace(" (default)", "*"), (mean["lpips"], mean["psnr_y"]), xytext=(6, 4),
                    textcoords="offset points", fontsize=7.5, color=TEXT)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True)
    parser.add_argument("--default", required=True)
    parser.add_argument("--skip-videos", action="store_true")
    args = parser.parse_args()
    group, default = args.group, args.default
    out_dir = ROOT / "models" / group / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = load_spec()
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
        xt_slices(group, clip, ["input", "lanczos", "wanvae-roundtrip", default], out_dir / f"xt_sr2x_native_{clip}.png")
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
