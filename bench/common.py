"""
Shared helpers for the upscale-bench harness: paths, frame I/O, colour conversion, resampling and the sharpness
(hff) estimator. Model-agnostic: models exchange plain uint8 RGB arrays [T, H, W, 3] stored as .npy files.

Layout of the (git-ignored) work directory:
    work/inputs/<experiment>/<clip>/input.npy       frames handed to every method
    work/inputs/<experiment>/<clip>/reference.npy   ground truth (full-reference experiments only)
    work/inputs/<experiment>/<clip>/meta.json
    work/outputs/<group>/<experiment>/<clip>/<method>.npy   + <method>.json (timings, settings)
        group: "baselines" for the classical methods, otherwise the model folder name (e.g. "steppe-wan2.1")
"""

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
WORK = ROOT / "work"
INPUTS = WORK / "inputs"
OUTPUTS = WORK / "outputs"


def ffmpeg_tool(name: str) -> str:
    """Full path of ffmpeg / ffprobe, or a clear exit when FFmpeg is not installed."""
    path = shutil.which(name)
    if path is None:
        sys.exit(f"{name} was not found on PATH. Install FFmpeg (Windows: `winget install Gyan.FFmpeg`, then open a new "
                 "terminal; macOS: `brew install ffmpeg`; Debian/Ubuntu: `apt install ffmpeg`).")
    return path


def load_spec() -> dict:
    return json.loads((BENCH / "clips.json").read_text(encoding="utf-8"))


def read_video_rgb(path: Path, start: int, count: int, step: int = 1) -> np.ndarray:
    """
    Decodes frames [start, start + count * step) every `step` frames as RGB24, BT.709 limited range -> full range
    (the source is tagged bt709/tv).

    returns:
        frames: [count, H, W, 3], dtype: uint8
    """
    probe = subprocess.run(
        [ffmpeg_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(path)],
        capture_output=True, check=True, text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    width, height = stream["width"], stream["height"]
    select = f"select='between(n\\,{start}\\,{start + count * step - 1})*not(mod(n-{start}\\,{step}))'"
    command = [
        ffmpeg_tool("ffmpeg"), "-v", "error", "-i", str(path),
        "-vf", f"{select},scale=in_color_matrix=bt709:in_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,format=rgb24",
        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)
    assert frames.shape[0] == count, (frames.shape, count)
    return frames.copy()


def resize_frames(frames: np.ndarray, size: tuple[int, int], method: str) -> np.ndarray:
    """
    args:
        frames: [T, H, W, 3] uint8; size: (width, height)
        method: "bicubic" | "lanczos" | "nearest" | "area" (PIL; antialiased when downscaling)
    """
    resample = {
        "bicubic": Image.Resampling.BICUBIC,
        "lanczos": Image.Resampling.LANCZOS,
        "nearest": Image.Resampling.NEAREST,
        "area": Image.Resampling.BOX,
    }[method]
    return np.stack([np.asarray(Image.fromarray(frame).resize(size, resample)) for frame in frames])


def rgb_to_y(frames: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma in [16, 235] as used by the SR literature (MATLAB rgb2ycbcr), float64."""
    frames = frames.astype(np.float64)
    return 16.0 + (65.481 * frames[..., 0] + 128.553 * frames[..., 1] + 24.966 * frames[..., 2]) / 255.0


def save_frames(path: Path, frames: np.ndarray, meta: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, frames)
    if meta is not None:
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


# --- High-frequency feature (hff) -------------------------------------------------------------------------------
# Immerkaer (1996) fast noise-variance estimate of the luma, mapped to [0, 1] with the quantile table that Steppe uses
# for its `hff` conditioning (calibrated by TensorForger on ~10k ReLAION images; values copied from
# github.com/TensorForger/ComfyUI-Steppe steppe/hff.py, MIT licence). Lets us check how much fine detail an output
# really has on the same absolute scale as the model's `hff` knob.
IMMERKAER_QUANTILES = np.array((
    0.00000000, 0.00020116, 0.00036722, 0.00045936, 0.00058467, 0.00066617, 0.00073944, 0.00081956,
    0.00088596, 0.00095097, 0.00101954, 0.00107751, 0.00112964, 0.00118689, 0.00124444, 0.00129973,
    0.00135998, 0.00142074, 0.00148595, 0.00155106, 0.00161290, 0.00168215, 0.00174499, 0.00181354,
    0.00186737, 0.00193704, 0.00199897, 0.00207116, 0.00212763, 0.00219403, 0.00225236, 0.00232901,
    0.00238967, 0.00244775, 0.00252111, 0.00260088, 0.00267553, 0.00276829, 0.00283433, 0.00291129,
    0.00298126, 0.00305011, 0.00313832, 0.00321171, 0.00330140, 0.00337240, 0.00345847, 0.00355506,
    0.00365330, 0.00375433, 0.00386084, 0.00395091, 0.00405266, 0.00416922, 0.00428589, 0.00439411,
    0.00451155, 0.00462194, 0.00477484, 0.00490455, 0.00505853, 0.00519100, 0.00533937, 0.00548513,
    0.00564388, 0.00578612, 0.00592169, 0.00607432, 0.00626565, 0.00647446, 0.00669298, 0.00689549,
    0.00709790, 0.00729320, 0.00755613, 0.00778564, 0.00800775, 0.00827138, 0.00862279, 0.00891582,
    0.00919540, 0.00957094, 0.00995562, 0.01035687, 0.01084383, 0.01131693, 0.01175147, 0.01235478,
    0.01285607, 0.01353223, 0.01422602, 0.01504661, 0.01593244, 0.01703135, 0.01859967, 0.02029203,
    0.02264602, 0.02552253, 0.03004623, 0.03913622, 0.13334534,
))


def immerkaer_sigma(frame: np.ndarray) -> float:
    """frame: [H, W, 3] uint8 -> Immerkaer noise sigma of the (0.299, 0.587, 0.114) luma in [0, 1] units."""
    luma = (frame.astype(np.float64) / 255.0) @ np.array([0.299, 0.587, 0.114])
    response = (
        luma[:-2, :-2] - 2 * luma[:-2, 1:-1] + luma[:-2, 2:]
        - 2 * luma[1:-1, :-2] + 4 * luma[1:-1, 1:-1] - 2 * luma[1:-1, 2:]
        + luma[2:, :-2] - 2 * luma[2:, 1:-1] + luma[2:, 2:]
    )
    return float(math.sqrt(math.pi / 2.0) / 6.0 * np.abs(response).mean())


def hff_of(frame: np.ndarray) -> float:
    raw = immerkaer_sigma(frame)
    table = IMMERKAER_QUANTILES
    index = int(np.clip(np.searchsorted(table, raw, side="right") - 1, 0, table.size - 2))
    fraction = (raw - table[index]) / max(table[index + 1] - table[index], 1e-12)
    return float(np.clip((index + fraction) / (table.size - 1), 0.0, 1.0))
