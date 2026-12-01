"""
upscale-bench runner for EDVR (Wang et al., CVPR-W 2019, NTIRE 2019 video restoration winner): a sliding-window video
super-resolution network. Every output frame is made from 5 input frames, aligned to the centre one at three scales by
pyramid / cascading deformable convolutions (PCD) and fused with temporal-spatial attention (TSA). Trained on REDS
with bicubic downsampling. The network is mmagic's own code, loaded through models/shared/mmagic_shim.py; the weights
are the official mmediting checkpoint. 4x, then Lanczos down to the 2x target.

    edvr-l   edvrl_c128b40_8x8_lr2e-4_600k_reds4 (EDVR-L with TSA: 128 channels, 40 reconstruction blocks)

At the clip's first and last two frames the missing neighbours are filled as mmagic's REDS4 test pipeline does
(GenerateFrameIndiceswithPadding, padding "reflection_circle").

    uv run python run.py
    uv run python run.py --experiments sr2x_ref --clips closeup
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import benchio  # noqa: E402
import mmagic_shim  # noqa: E402

benchio.model_cache(HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

GROUP = "edvr"
BASE = "https://download.openmmlab.com/mmediting/restorers/edvr/"
METHODS = {
    "edvr-l": {"file": "edvrl_c128b40_8x8_lr2e-4_600k_reds4_20220104-4509865f.pth", "train": "REDS, bicubic x4",
               "arch": dict(in_channels=3, out_channels=3, mid_channels=128, num_frames=5, deform_groups=8,
                            num_blocks_extraction=5, num_blocks_reconstruction=40, center_frame_idx=2,
                            with_tsa=True)},
}
NUM_FRAMES = 5


def fetch(name: str) -> Path:
    file = METHODS[name]["file"]
    path = HERE / ".cache" / "weights" / file
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BASE + file, path.with_suffix(".part"))
        path.with_suffix(".part").rename(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    # mmediting names carry the first 8 hex digits of the file's sha256
    if not digest.startswith(file.rsplit("-", 1)[1].removesuffix(".pth")):
        raise SystemExit(f"{file}: sha256 {digest} does not match the name")
    return path


def frame_indices(center: int, count: int, num_frames: int = NUM_FRAMES) -> list[int]:
    """mmagic / BasicSR generate_frame_indices with padding="reflection_circle" """
    last, half = count - 1, num_frames // 2
    indices = []
    for i in range(center - half, center + half + 1):
        if i < 0:
            indices.append(center + half - i)
        elif i > last:
            indices.append((center - half) - (i - last))
        else:
            indices.append(i)
    return indices


@torch.no_grad()
def upscale(net, frames: np.ndarray, device: torch.device) -> np.ndarray:
    lqs = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 255.0  # [T, 3, H, W], RGB 0..1
    out = []
    for t in range(len(frames)):
        window = lqs[frame_indices(t, len(frames))][None]  # [1, 5, 3, H, W]
        hr = net(window)[0]
        out.append((hr.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy())
    return np.stack(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["sr2x_native", "sr2x_ref"])
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    nets = mmagic_shim.load(HERE / ".cache" / "src")
    meter = benchio.Meter(device)
    for name in args.methods:
        spec = METHODS[name]
        weights = fetch(name)
        net = nets.EDVRNet(**spec["arch"])
        mmagic_shim.load_generator(net, weights)
        net = net.eval().to(device)
        environment = benchio.environment(device, mmagic_commit=nets.commit, weights=weights.name, dtype="float32",
                                          deform_conv="torchvision.ops.deform_conv2d", padding="reflection_circle",
                                          train=spec["train"])
        warmed = set()
        for experiment in args.experiments:
            for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
                path = benchio.output_path(GROUP, experiment, clip, name)
                if path.exists() and not args.force:
                    print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                    continue
                frames = benchio.load_input(clip_dir)
                if frames.shape[1:] not in warmed:
                    upscale(net, frames[:NUM_FRAMES], device)  # untimed: cuDNN autotuning for this shape
                    warmed.add(frames.shape[1:])
                record = {"method": name, "experiment": experiment, "clip": clip, "environment": environment,
                          "native_scale": 4}
                with meter.phase(record, "upscale"):
                    output = upscale(net, frames, device)
                with meter.phase(record, "resize"):
                    output = benchio.resize(output, meta["target_size"], "lanczos")
                record["resize_to_target"] = "lanczos"
                benchio.save(path, output, record, meta)
                print(f"{experiment}/{clip}: {record['upscale_seconds']:.1f} s", flush=True)
        del net
        torch.cuda.empty_cache()
    meter.close()


if __name__ == "__main__":
    main()
