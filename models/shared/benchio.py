"""
Shared plumbing for the model runners (this folder is not a model). Every runner keeps its own environment; this file
only needs numpy, Pillow and psutil, plus torch when timing CUDA work, which every model environment has.

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
    import benchio

Contract with the harness (see bench/common.py): read work/inputs/<experiment>/<clip>/input.npy + meta.json, write
work/outputs/<group>/<experiment>/<clip>/<method>.npy ([T, H, W, 3] uint8 at meta's target_size / target_frames) and a
<method>.json sidecar with seconds_total, seconds_per_output_frame and per-phase timings / peak memory.
"""

from __future__ import annotations

import json
import os
import platform
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import psutil
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
WORK = ROOT / "work"
INPUTS = WORK / "inputs"
OUTPUTS = WORK / "outputs"


def model_cache(here: Path) -> None:
    """Keeps every download of a model inside its own folder (models/<name>/.cache, git-ignored)."""
    os.environ.setdefault("HF_HOME", str(here / ".cache" / "hf"))
    os.environ.setdefault("TORCH_HOME", str(here / ".cache" / "torch"))


def clips(experiment: str, only: list[str] | None = None):
    """yields (clip name, meta dict, clip directory) for every prepared clip of an experiment"""
    directory = INPUTS / experiment
    if not directory.exists():
        raise SystemExit(f"{directory} is missing: run `uv run python prepare.py` in bench/ first")
    for clip_dir in sorted(p for p in directory.iterdir() if p.is_dir()):
        if only and clip_dir.name not in only:
            continue
        yield clip_dir.name, json.loads((clip_dir / "meta.json").read_text(encoding="utf-8")), clip_dir


def load_input(clip_dir: Path) -> np.ndarray:
    return np.load(clip_dir / "input.npy")


def output_path(group: str, experiment: str, clip: str, method: str) -> Path:
    return OUTPUTS / group / experiment / clip / f"{method}.npy"


def resize(frames: np.ndarray, size: tuple[int, int], method: str = "lanczos") -> np.ndarray:
    """[T, H, W, 3] uint8 -> (width, height); PIL, antialiased when downscaling"""
    resample = {"lanczos": Image.Resampling.LANCZOS, "bicubic": Image.Resampling.BICUBIC,
                "area": Image.Resampling.BOX}[method]
    if (frames.shape[2], frames.shape[1]) == tuple(size):
        return frames
    return np.stack([np.asarray(Image.fromarray(frame).resize(tuple(size), resample)) for frame in frames])


def environment(device=None, **extra) -> dict:
    record = {"python": platform.python_version(), "os": platform.platform(),
              "cpu": platform.processor() or platform.machine()}
    try:
        import torch

        record["torch"] = torch.__version__
        if device is not None and getattr(device, "type", str(device)) == "cuda":
            record["gpu"] = torch.cuda.get_device_name(device)
    except ImportError:
        pass
    record["device"] = str(device) if device is not None else None
    record.update(extra)
    return record


class Meter:
    """
    `with meter.phase(record, "upscale"):` stores <name>_seconds, <name>_peak_rss_gb and, on CUDA,
    <name>_peak_vram_gb (peak allocated by PyTorch) in `record`. CUDA work is synchronized at both ends and every
    phase starts from an emptied allocator cache, so phases do not inherit each other's cached blocks.
    """

    def __init__(self, device=None) -> None:
        self.cuda = device is not None and getattr(device, "type", str(device)) == "cuda"
        self.device = device
        self.process = psutil.Process()
        self.peak = 0
        self.running = True
        threading.Thread(target=self._sample, daemon=True).start()

    def _sample(self) -> None:
        while self.running:
            self.peak = max(self.peak, self.process.memory_info().rss)
            time.sleep(0.05)

    @contextmanager
    def phase(self, record: dict, name: str):
        if self.cuda:
            import torch

            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
        self.peak = self.process.memory_info().rss
        start = time.perf_counter()
        yield
        if self.cuda:
            import torch

            torch.cuda.synchronize(self.device)
        record[f"{name}_seconds"] = round(record.get(f"{name}_seconds", 0.0) + time.perf_counter() - start, 3)
        record[f"{name}_peak_rss_gb"] = round(max(self.peak, self.process.memory_info().rss) / 2**30, 3)
        if self.cuda:
            import torch

            vram = torch.cuda.max_memory_allocated(self.device) / 2**30
            record[f"{name}_peak_vram_gb"] = round(max(vram, record.get(f"{name}_peak_vram_gb", 0.0)), 3)

    def close(self) -> None:
        self.running = False


def save(path: Path, output: np.ndarray, record: dict, meta: dict) -> None:
    """checks the shape against meta.json, adds the totals and writes <method>.npy + <method>.json"""
    target_w, target_h = meta["target_size"]
    assert output.dtype == np.uint8, output.dtype
    assert output.shape == (meta["target_frames"], target_h, target_w, 3), (output.shape, meta)
    phases = [k for k in record if k.endswith("_seconds") and k != "seconds_total"]
    record["frames_out"] = int(output.shape[0])
    record["seconds_total"] = round(sum(record[k] for k in phases), 3)
    record["seconds_per_output_frame"] = round(record["seconds_total"] / output.shape[0], 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, output)
    path.with_suffix(".json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    print(f"{record.get('experiment')}/{record.get('clip')}/{path.name}: {output.shape} "
          + " ".join(f"{k}={record[k]}" for k in record if k.endswith(("_seconds", "_gb"))), flush=True)
