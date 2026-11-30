"""
upscale-bench runner for two learned frame-interpolation models (the 2x temporal experiment, vfi2x_ref):

    rife-4.26   RIFE v4.26 (Huang et al., Practical-RIFE by hzwer, MIT): IFNet, 5-level coarse-to-fine flow + fusion mask
    film        FILM (Reda et al. 2022, Google, Apache-2.0): multi-scale feature pyramid, bidirectional flow, fusion
    Weights: Comfy-Org/Frame-Interpolation (safetensors repacks). Architecture code: ComfyUI's own implementation
    (comfy_extras/frame_interpolation_models/{ifnet,film_net}.py, GPL-3.0), fetched at a pinned commit into .cache/src
    at run time and not vendored here; `comfy.ops` is replaced by a two-line shim (plain torch.nn layers).

Every input frame is kept; one frame is synthesised at t = 0.5 between each pair (49 -> 97 frames), in float32 on
the GPU. Frames are reflect-padded to multiples of 64 (both networks build 64x pyramids) and cropped back.

    uv run python run.py                       # vfi2x_ref, both models, all clips
    uv run python run.py --methods rife-4.26 --clips closeup
"""

import argparse
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import benchio  # noqa: E402

benchio.model_cache(HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

GROUP = "frame-interpolation"
WEIGHTS_REPO, WEIGHTS_REVISION = "Comfy-Org/Frame-Interpolation", "aa7009be4d1471ea0bac91d6fe4d7e4b637cbbfc"
COMFY_COMMIT = "77a66bf383752e8de414fded865bbe72d27e7e7f"
COMFY_FILES = ["comfy_extras/frame_interpolation_models/ifnet.py", "comfy_extras/frame_interpolation_models/film_net.py"]
SOURCE = HERE / ".cache" / "src"
METHODS = {
    "rife-4.26": "frame_interpolation/rife_v4.26.safetensors",
    "film": "frame_interpolation/film_net_fp16.safetensors",
}


def ensure_source() -> None:
    for name in COMFY_FILES:
        path = SOURCE / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(f"https://raw.githubusercontent.com/Comfy-Org/ComfyUI/{COMFY_COMMIT}/{name}", path)
    for package in ("comfy", "comfy_extras", "comfy_extras/frame_interpolation_models"):
        (SOURCE / package).mkdir(parents=True, exist_ok=True)
        (SOURCE / package / "__init__.py").touch()
    (SOURCE / "comfy" / "ops.py").write_text(
        "# shim for the bench: ComfyUI's disable_weight_init layers are plain torch.nn layers without init\n"
        "import types, torch.nn as nn\n"
        "disable_weight_init = types.SimpleNamespace(Conv2d=nn.Conv2d, ConvTranspose2d=nn.ConvTranspose2d)\n",
        encoding="utf-8")


def load_model(name: str, device: torch.device):
    sys.path.insert(0, str(SOURCE))
    from comfy_extras.frame_interpolation_models.film_net import FILMNet
    from comfy_extras.frame_interpolation_models.ifnet import IFNet, detect_rife_config

    state = load_file(hf_hub_download(WEIGHTS_REPO, METHODS[name], revision=WEIGHTS_REVISION))
    state = {k: v.float() for k, v in state.items()}
    if name == "film":
        model = FILMNet()
    else:
        head_ch, channels = detect_rife_config(state)
        model = IFNet(head_ch=head_ch, channels=channels)
    model.load_state_dict(state)
    return model.eval().to(device)


@torch.no_grad()
def interpolate(model, frames: np.ndarray, device: torch.device) -> np.ndarray:
    """[T, H, W, 3] -> [2T - 1, H, W, 3]: the input frames with a t = 0.5 frame between each pair"""
    height, width = frames.shape[1:3]
    pad_h, pad_w = (-height) % 64, (-width) % 64

    def prepare(frame):
        x = torch.from_numpy(frame).to(device).permute(2, 0, 1)[None].float() / 255.0
        return F.pad(x, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else x

    out = [frames[0]]
    current = prepare(frames[0])
    cache = {"next": model.extract_features(current)}
    for i in range(1, len(frames)):
        following = prepare(frames[i])
        cache["img0"] = cache.pop("next")
        cache["img1"] = model.extract_features(following)
        cache["next"] = cache["img1"]
        middle = model(current, following, timestep=0.5, cache=cache)[:, :, :height, :width].clamp(0, 1)
        out.append((middle[0].permute(1, 2, 0) * 255.0).round().to(torch.uint8).cpu().numpy())
        out.append(frames[i])
        current = following
    return np.stack(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["vfi2x_ref"])
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ensure_source()
    device = torch.device(args.device)
    meter = benchio.Meter(device)
    for name in args.methods:
        model = load_model(name, device)
        environment = benchio.environment(device, weights_repo=WEIGHTS_REPO, weights_revision=WEIGHTS_REVISION,
                                          weights=METHODS[name], code=f"ComfyUI@{COMFY_COMMIT}", dtype="float32")
        warmed = False
        for experiment in args.experiments:
            for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
                path = benchio.output_path(GROUP, experiment, clip, name)
                if path.exists() and not args.force:
                    print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                    continue
                frames = benchio.load_input(clip_dir)
                if meta["target_frames"] != 2 * meta["input_frames"] - 1 or meta["target_size"] != meta["input_size"]:
                    raise SystemExit(f"{experiment}: {name} only does 2x frame interpolation at the input size")
                if not warmed and device.type == "cuda":
                    interpolate(model, frames[:3], device)
                    warmed = True
                record = {"method": name, "experiment": experiment, "clip": clip, "environment": environment}
                with meter.phase(record, "upscale"):
                    output = interpolate(model, frames, device)
                benchio.save(path, output, record, meta)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    meter.close()


if __name__ == "__main__":
    main()
