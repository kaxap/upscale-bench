"""
upscale-bench runner for BasicVSR++ (Chan et al., CVPR 2022): a recurrent video super-resolution network with
second-order grid propagation and flow-guided deformable alignment, trained on synthetic bicubic (BI) or
blur-downsample (BD) degradations. The networks are mmagic's own code, loaded through models/shared/mmagic_shim.py;
the weights are the official mmediting checkpoints. 4x, then Lanczos down to the 2x target.

    basicvsrpp-reds4      basicvsr_plusplus_c64n7_8x1_600k_reds4 (REDS, BI)          download.openmmlab.com
    basicvsrpp-vimeo-bd   basicvsr_plusplus_c64n7_8x1_300k_vimeo90k_bd (Vimeo-90K, BD)
    <method>+deh264       the same after a 1x H.264-artefact remover on the input frames (--prefilter deh264):
                          Phips/1xDeH264_realplksr, a RealPLKSR model trained to undo H.264 compression

All 49 frames of a clip are one sequence (propagation in both directions). At 640x480 the propagation features of the
whole clip (~19 GB in float32) are kept in CPU memory (mmagic's cpu_cache), and the optical flow of the 48 frame pairs
is computed 8 pairs at a time (mmagic_shim.batch_spynet); both give the same results with less GPU memory.

    uv run python run.py --prefilter deh264 --methods basicvsrpp-reds4

    uv run python run.py
    uv run python run.py --experiments sr2x_ref --methods basicvsrpp-reds4 --clips closeup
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
from huggingface_hub import hf_hub_download  # noqa: E402

GROUP = "basicvsrpp"
BASE = "https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/"
METHODS = {
    "basicvsrpp-reds4": {"file": "basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth",
                         "train": "REDS, BI x4"},
    "basicvsrpp-vimeo-bd": {"file": "basicvsr_plusplus_c64n7_8x1_300k_vimeo90k_bd_20210305-ab315ab1.pth",
                            "train": "Vimeo-90K, BD x4"},
}
PREFILTERS = {
    "deh264": {"repo": "Phips/1xDeH264_realplksr", "revision": "d5810e10e028ca7cf265a2d899c55b8bca5a283f",
               "file": "1xDeH264_realplksr.safetensors"},
}
CPU_CACHE_ABOVE = 320 * 240  # input pixels per frame above which the propagation features are kept on the CPU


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


def load_prefilter(name: str, device: torch.device):
    import spandrel

    spec = PREFILTERS[name]
    weights = hf_hub_download(spec["repo"], spec["file"], revision=spec["revision"])
    descriptor = spandrel.ModelLoader(device=device).load_from_file(weights)
    assert descriptor.scale == 1
    return descriptor.model.eval(), {"prefilter": name, "spandrel": spandrel.__version__,
                                     "prefilter_architecture": descriptor.architecture.name,
                                     **{f"prefilter_{k}": v for k, v in spec.items()}}


@torch.no_grad()
def prefilter_frames(model, frames: np.ndarray, device: torch.device) -> np.ndarray:
    out = []
    for frame in frames:  # float32, one frame at a time
        x = torch.from_numpy(frame).to(device).permute(2, 0, 1)[None].float() / 255.0
        out.append((model(x).clamp(0, 1)[0].permute(1, 2, 0) * 255.0).round().to(torch.uint8).cpu().numpy())
    return np.stack(out)


@torch.no_grad()
def upscale(net, frames: np.ndarray, device: torch.device) -> np.ndarray:
    lqs = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2)[None].float() / 255.0  # [1, T, 3, H, W], RGB 0..1
    net.cpu_cache_length = 0 if frames.shape[1] * frames.shape[2] > CPU_CACHE_ABOVE else 10_000
    out = net(lqs)[0]
    return (out.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["sr2x_native", "sr2x_ref"])
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--prefilter", choices=list(PREFILTERS), default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    nets = mmagic_shim.load(HERE / ".cache" / "src")
    prefilter, prefilter_env = load_prefilter(args.prefilter, device) if args.prefilter else (None, {})
    meter = benchio.Meter(device)
    for base_name in args.methods:
        name = base_name + (f"+{args.prefilter}" if args.prefilter else "")
        weights = fetch(base_name)
        net = nets.BasicVSRPlusPlusNet(mid_channels=64, num_blocks=7, is_low_res_input=True)
        mmagic_shim.load_generator(net, weights)
        mmagic_shim.batch_spynet(net)  # same flows, a fraction of the memory
        net = net.eval().to(device)
        environment = benchio.environment(device, mmagic_commit=nets.commit, weights=weights.name, dtype="float32",
                                          deform_conv="torchvision.ops.deform_conv2d", spynet_batch=8,
                                          **METHODS[base_name], **prefilter_env)
        warmed = set()
        for experiment in args.experiments:
            for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
                path = benchio.output_path(GROUP, experiment, clip, name)
                if path.exists() and not args.force:
                    print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                    continue
                frames = benchio.load_input(clip_dir)
                if frames.shape[1:] not in warmed:  # untimed: cuDNN autotuning for this shape
                    upscale(net, prefilter_frames(prefilter, frames[:3], device) if prefilter else frames[:3], device)
                    warmed.add(frames.shape[1:])
                record = {"method": name, "experiment": experiment, "clip": clip, "environment": environment,
                          "native_scale": 4, "cpu_cache": frames.shape[1] * frames.shape[2] > CPU_CACHE_ABOVE}
                if prefilter:
                    with meter.phase(record, "prefilter"):
                        frames = prefilter_frames(prefilter, frames, device)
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
