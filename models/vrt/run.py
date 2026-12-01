"""
upscale-bench runner for VRT (Liang et al., "VRT: A Video Restoration Transformer", IEEE TIP 2024): a video transformer
with temporal mutual self-attention and parallel warping (flow-guided deformable alignment), trained for 4x video
super-resolution on synthetic degradations. The network code is the authors' network_vrt.py at a pinned commit
(downloaded at run time); the weights are the authors' GitHub release v0.0. 4x, then Lanczos down to the 2x target.

    vrt-reds        001_VRT_videosr_bi_REDS_6frames (REDS, bicubic x4)
    vrt-vimeo-bd    004_VRT_videosr_bd_Vimeo_7frames (Vimeo-90K, blur + downsample x4)

Inference follows the authors' main_test_vrt.py (clips of frames cut into 128x128 px patches with 20 px overlap,
stitched as the script does), with one change to fit 16 GB: clips of 16 frames instead of the default 40 (2 frames
overlap, averaged). With 40-frame clips one 128x128 patch needs more than the card's memory: on Windows 7 GB spilled
into shared system memory and the GPU stalled.

    uv run python run.py
    uv run python run.py --experiments sr2x_ref --methods vrt-reds --clips closeup
"""

import argparse
import hashlib
import importlib.util
import sys
import types
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import benchio  # noqa: E402

benchio.model_cache(HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

GROUP = "vrt"
COMMIT = "ed9498a9de21d80cde744b9ab5d3986e1a3bac83"  # JingyunLiang/VRT main
RELEASE = "https://github.com/JingyunLiang/VRT/releases/download/v0.0/"
ARCHS = {  # constructor arguments from main_test_vrt.py
    "reds6": dict(upscale=4, img_size=[6, 64, 64], window_size=[6, 8, 8], depths=[8] * 7 + [4] * 6,
                  indep_reconsts=[11, 12], embed_dims=[120] * 7 + [180] * 6, num_heads=[6] * 13, pa_frames=2,
                  deformable_groups=12),
    "vimeo7": dict(upscale=4, img_size=[8, 64, 64], window_size=[8, 8, 8], depths=[8] * 7 + [4] * 6,
                   indep_reconsts=[11, 12], embed_dims=[120] * 7 + [180] * 6, num_heads=[6] * 13, pa_frames=4,
                   deformable_groups=16),
}
METHODS = {
    "vrt-reds": {"file": "001_VRT_videosr_bi_REDS_6frames.pth", "arch": "reds6", "train": "REDS, bicubic x4",
                 "sha256": "64d44c1a6d15b77e83385cb20382bff221dcafdc163abed9f33a7f2037ef94c5"},
    "vrt-vimeo-bd": {"file": "004_VRT_videosr_bd_Vimeo_7frames.pth", "arch": "vimeo7",
                     "train": "Vimeo-90K, Gaussian blur + downsample x4",
                     "sha256": "adaf01543d117ae0be5f27d1aa7dda3a1f4a05b1ea137e171b5018addebca4dc"},
}
TILE, TILE_OVERLAP = (16, 128, 128), (2, 20, 20)  # main_test_vrt.py defaults: (40, 128, 128), (2, 20, 20)


def download(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, part)
        part.rename(path)
    return path


def load_network_module():
    try:  # removed from Python 3.12; network_vrt.py only uses it to compare torch versions
        import distutils.version  # noqa: F401
    except ImportError:
        from packaging.version import Version

        sys.modules["distutils"] = types.ModuleType("distutils")
        sys.modules["distutils.version"] = types.ModuleType("distutils.version")
        sys.modules["distutils.version"].LooseVersion = lambda v: Version(str(v).split("+")[0])
    path = download(f"https://raw.githubusercontent.com/JingyunLiang/VRT/{COMMIT}/models/network_vrt.py",
                    HERE / ".cache" / "src" / f"vrt-{COMMIT[:7]}" / "network_vrt.py")
    spec = importlib.util.spec_from_file_location("network_vrt", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fetch_weights(name: str) -> Path:
    spec = METHODS[name]
    path = download(RELEASE + spec["file"], HERE / ".cache" / "weights" / spec["file"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if spec["sha256"] and digest != spec["sha256"]:
        raise SystemExit(f"{path.name}: sha256 {digest} does not match the pinned {spec['sha256']}")
    return path


@torch.no_grad()
def test_clip(lq: torch.Tensor, model, scale: int) -> torch.Tensor:
    """main_test_vrt.test_clip: 128x128 patches; overlapping borders dropped as in the original (CPU accumulation)"""
    size, overlap = TILE[1], TILE_OVERLAP[1]
    b, d, c, h, w = lq.size()
    stride = size - overlap
    h_idx_list = list(range(0, h - size, stride)) + [max(0, h - size)]
    w_idx_list = list(range(0, w - size, stride)) + [max(0, w - size)]
    E = torch.zeros(b, d, c, h * scale, w * scale)
    W = torch.zeros_like(E)
    for h_idx in h_idx_list:
        for w_idx in w_idx_list:
            in_patch = lq[..., h_idx:h_idx + size, w_idx:w_idx + size]
            out_patch = model(in_patch).detach().cpu()
            out_patch_mask = torch.ones_like(out_patch)
            # as in the original, the dropped border is overlap // 2 output pixels (not input pixels)
            if h_idx < h_idx_list[-1]:
                out_patch[..., -overlap // 2:, :] *= 0
                out_patch_mask[..., -overlap // 2:, :] *= 0
            if w_idx < w_idx_list[-1]:
                out_patch[..., :, -overlap // 2:] *= 0
                out_patch_mask[..., :, -overlap // 2:] *= 0
            if h_idx > h_idx_list[0]:
                out_patch[..., :overlap // 2, :] *= 0
                out_patch_mask[..., :overlap // 2, :] *= 0
            if w_idx > w_idx_list[0]:
                out_patch[..., :, :overlap // 2] *= 0
                out_patch_mask[..., :, :overlap // 2] *= 0
            E[..., h_idx * scale:(h_idx + size) * scale, w_idx * scale:(w_idx + size) * scale].add_(out_patch)
            W[..., h_idx * scale:(h_idx + size) * scale, w_idx * scale:(w_idx + size) * scale].add_(out_patch_mask)
    return E.div_(W)


@torch.no_grad()
def test_video(lq: torch.Tensor, model, scale: int) -> torch.Tensor:
    """main_test_vrt.test_video: overlapping clips of TILE[0] frames, averaged where they overlap"""
    num_frame, overlap = TILE[0], TILE_OVERLAP[0]
    b, d, c, h, w = lq.size()
    stride = num_frame - overlap
    d_idx_list = list(range(0, d - num_frame, stride)) + [max(0, d - num_frame)]
    E = torch.zeros(b, d, c, h * scale, w * scale)
    W = torch.zeros(b, d, 1, 1, 1)
    for d_idx in d_idx_list:
        out_clip = test_clip(lq[:, d_idx:d_idx + num_frame], model, scale)
        E[:, d_idx:d_idx + num_frame].add_(out_clip)
        W[:, d_idx:d_idx + num_frame].add_(torch.ones((b, min(num_frame, d), 1, 1, 1)))
    return E.div_(W)


def upscale(model, frames: np.ndarray, device: torch.device) -> np.ndarray:
    lq = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2)[None].float() / 255.0  # [1, T, 3, H, W] RGB
    out = test_video(lq, model, 4)[0]
    return (out.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["sr2x_native", "sr2x_ref"])
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    network = load_network_module()
    meter = benchio.Meter(device)
    for name in args.methods:
        spec = METHODS[name]
        weights = fetch_weights(name)
        model = network.VRT(**ARCHS[spec["arch"]])
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("params", state), strict=True)
        model = model.eval().to(device)
        environment = benchio.environment(device, vrt_commit=COMMIT, weights=weights.name, dtype="float32",
                                          tile=list(TILE), tile_overlap=list(TILE_OVERLAP),
                                          **{k: v for k, v in spec.items() if k != "sha256"})
        warmed = False
        for experiment in args.experiments:
            for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
                path = benchio.output_path(GROUP, experiment, clip, name)
                if path.exists() and not args.force:
                    print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                    continue
                frames = benchio.load_input(clip_dir)
                if not warmed:
                    upscale(model, frames[:8, :128, :128], device)  # untimed: cuDNN autotuning for the patch shape
                    warmed = True
                record = {"method": name, "experiment": experiment, "clip": clip, "environment": environment,
                          "native_scale": 4}
                with meter.phase(record, "upscale"):
                    output = upscale(model, frames, device)
                with meter.phase(record, "resize"):
                    output = benchio.resize(output, meta["target_size"], "lanczos")
                record["resize_to_target"] = "lanczos"
                benchio.save(path, output, record, meta)
                print(f"{experiment}/{clip}: {record['upscale_seconds']:.1f} s", flush=True)
        del model
        torch.cuda.empty_cache()
    meter.close()


if __name__ == "__main__":
    main()
