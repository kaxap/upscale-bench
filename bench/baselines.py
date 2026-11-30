"""
Classical reference methods, written to work/outputs/baselines/<experiment>/<clip>/<method>.npy.

Spatial:  bicubic, lanczos (PIL).
Temporal: repeat (frame duplication), blend (average of the two neighbours),
          minterpolate (ffmpeg motion-compensated interpolation, mci + aobmc + bidirectional ME).

    uv run python baselines.py
"""

import json
import subprocess
import time

import numpy as np

from common import INPUTS, OUTPUTS, ffmpeg_tool, load_spec, resize_frames, save_frames


def spatial(frames: np.ndarray, size: tuple[int, int]) -> dict[str, tuple[np.ndarray, float]]:
    results = {}
    for method in ("bicubic", "lanczos"):
        start = time.perf_counter()
        output = resize_frames(frames, size, method)
        results[method] = (output, time.perf_counter() - start)
    return results


def minterpolate(frames: np.ndarray, input_fps: float, fps: float, target_frames: int) -> np.ndarray:
    count, height, width = frames.shape[:3]
    command = [
        ffmpeg_tool("ffmpeg"), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-framerate", f"{input_fps}", "-i", "-",
        "-vf", f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    # minterpolate stops at the last input timestamp minus one output frame; padding with copies of the last frame
    # lets it emit the full 2N-1 frames (the tail frames are then cut)
    padded = np.concatenate([frames, frames[-1:], frames[-1:]])
    raw = subprocess.run(command, input=padded.tobytes(), capture_output=True, check=True).stdout
    output = np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)
    assert output.shape[0] >= target_frames, (output.shape, target_frames)
    output = output[:target_frames].copy()
    # the original frames must come through unchanged at the even indices
    assert np.abs(output[::2].astype(int) - frames.astype(int)).mean() < 1.0, "minterpolate misaligned"
    return output


def temporal(frames: np.ndarray, meta: dict) -> dict[str, tuple[np.ndarray, float]]:
    target = meta["target_frames"]
    assert target == 2 * frames.shape[0] - 1
    results = {}
    start = time.perf_counter()
    repeat = np.repeat(frames, 2, axis=0)[:target]
    results["repeat"] = (repeat, time.perf_counter() - start)
    start = time.perf_counter()
    blend = repeat.copy()
    blend[1::2] = ((frames[:-1].astype(np.uint16) + frames[1:].astype(np.uint16) + 1) // 2).astype(np.uint8)
    results["blend"] = (blend, time.perf_counter() - start)
    start = time.perf_counter()
    motion = minterpolate(frames, meta["input_fps"], meta["fps"], target)
    results["minterpolate"] = (motion, time.perf_counter() - start)
    return results


def main() -> None:
    spec = load_spec()
    for experiment, setup in spec["experiments"].items():
        for clip in setup.get("clips", spec["clips"]):
            directory = INPUTS / experiment / clip
            frames = np.load(directory / "input.npy")
            meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
            if setup["kind"] == "spatial":
                results = spatial(frames, tuple(meta["target_size"]))
            elif setup["kind"] == "spatiotemporal":
                # lanczos in space, then the temporal baselines at the target size
                upscaled = spatial(frames, tuple(meta["target_size"]))["lanczos"][0]
                results = {f"lanczos+{k}": v for k, v in temporal(upscaled, meta).items() if k != "repeat"}
            else:
                results = temporal(frames, meta)
            for method, (output, seconds) in results.items():
                save_frames(
                    OUTPUTS / "baselines" / experiment / clip / f"{method}.npy",
                    output,
                    {"method": method, "seconds_total": seconds, "frames_out": int(output.shape[0])},
                )
                print(experiment, clip, method, output.shape, f"{seconds:.2f}s")


if __name__ == "__main__":
    main()
