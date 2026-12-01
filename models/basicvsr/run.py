"""
upscale-bench runner for BasicVSR (Chan et al., CVPR 2021, "BasicVSR: The Search for Essential Components in Video
Super-Resolution and Beyond"): a bidirectional recurrent network with SPyNet optical flow and feature warping, the
predecessor of BasicVSR++ (which adds second-order grid propagation and flow-guided deformable alignment). Trained for
4x on REDS with bicubic downsampling and a pixel loss. The network is mmagic's own code, loaded through
models/shared/mmagic_shim.py; the weights are the official mmediting checkpoint. 4x, then Lanczos down to the 2x target.

    basicvsr-reds4   basicvsr_reds4_20120409-0e599677.pth (REDS, BI; 30 residual blocks per direction)   openmmlab.com

All 49 frames of a clip are one sequence; SPyNet computes the 48 optical flows 8 pairs at a time (same flows, less
memory).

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

GROUP = "basicvsr"
BASE = "https://download.openmmlab.com/mmediting/restorers/basicvsr/"
METHODS = {
    "basicvsr-reds4": {"file": "basicvsr_reds4_20120409-0e599677.pth", "train": "REDS, BI x4",
                       "arch": dict(mid_channels=64, num_blocks=30)},
}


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


@torch.no_grad()
def upscale(net, frames: np.ndarray, device: torch.device) -> np.ndarray:
    lqs = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2)[None].float() / 255.0  # [1, T, 3, H, W], RGB 0..1
    out = net(lqs)[0]
    return (out.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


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
        net = nets.BasicVSRNet(**spec["arch"])
        mmagic_shim.load_generator(net, weights)
        mmagic_shim.batch_spynet(net)  # same flows, a fraction of the memory
        net = net.eval().to(device)
        environment = benchio.environment(device, mmagic_commit=nets.commit, weights=weights.name, dtype="float32",
                                          spynet_batch=8, train=spec["train"])
        warmed = set()
        for experiment in args.experiments:
            for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
                path = benchio.output_path(GROUP, experiment, clip, name)
                if path.exists() and not args.force:
                    print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                    continue
                frames = benchio.load_input(clip_dir)
                if frames.shape[1:] not in warmed:
                    upscale(net, frames[:3], device)  # untimed: cuDNN autotuning for this shape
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
