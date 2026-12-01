"""
upscale-bench runner for Stream-DiffVSR (Shiu et al., 2025, "Low-Latency Streamable Video Super-Resolution via
Auto-Regressive Diffusion"): a 4-step distilled Stable Diffusion x4-upscaler UNet with a ControlNet that is fed the
previous output frame warped by RAFT optical flow (auto-regressive temporal guidance, past frames only), and a tiny
temporal VAE decoder. 4x, then Lanczos down to the 2x target.

    stream-diffvsr   Jamichsu/Stream-DiffVSR, 4 steps, guidance 0, empty prompt, seed 42 (the authors' inference.py)

The model card calls this checkpoint a "toy / proof-of-concept model trained on a limited amount of data" and expects
artifacts. The code is the authors' repository at a pinned commit (downloaded at run time), run as their inference.py
does: float32, the optical flow from torchvision's RAFT-large (DEFAULT weights) on the 4x bicubic-upscaled frames. One
change: the authors enable xformers attention, this runner uses PyTorch's SDPA (same attention, no xformers wheel for
this torch on Windows).

Only sr2x_ref (320x240 -> 1280x960 -> 640x480) fits a 16 GB card. On sr2x_native the pipeline works at 2560x1920:
RAFT's correlation volume alone asks for 22 GB, and with the flow computed at the input resolution and the pipeline in
float16 it still spilled 2-3 GB into shared system memory, at more than 20 minutes per clip.

    uv run python run.py                     # sr2x_ref, all clips
    uv run python run.py --clips closeup
"""

import argparse
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import benchio  # noqa: E402

benchio.model_cache(HERE)

import diffusers  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from accelerate.utils import set_seed  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from PIL import Image  # noqa: E402

GROUP, NAME = "stream-diffvsr", "stream-diffvsr"
CODE_COMMIT = "19106258c85b65eca4f43ac2746335ce5bfc54a1"  # jamichss/Stream-DiffVSR main
REPO, REVISION = "Jamichsu/Stream-DiffVSR", "1a13be9b9c908e0f33cbf61c7043bbe8bc091cad"
STEPS, SEED, NATIVE_SCALE = 4, 42, 4


def fetch_code() -> Path:
    root = HERE / ".cache" / "src" / f"Stream-DiffVSR-{CODE_COMMIT}"
    if not root.exists():
        url = f"https://codeload.github.com/jamichss/Stream-DiffVSR/tar.gz/{CODE_COMMIT}"
        data = urllib.request.urlopen(url).read()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            archive.extractall(root.parent, filter="data")
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["sr2x_ref"], help="sr2x_native does not fit 16 GB")
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(fetch_code()))
    from diffusers import DDIMScheduler
    from pipeline.stream_diffvsr_pipeline import ControlNetModel, StreamDiffVSRPipeline, UNet2DConditionModel
    from temporal_autoencoder.autoencoder_tiny import TemporalAutoencoderTiny
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    device = torch.device("cuda")
    model_path = snapshot_download(REPO, revision=REVISION)
    # as inference.py loads them with --model_id Jamichsu/Stream-DiffVSR
    controlnet = ControlNetModel.from_pretrained(model_path, subfolder="controlnet")
    unet = UNet2DConditionModel.from_pretrained(model_path, subfolder="unet")
    vae = TemporalAutoencoderTiny.from_pretrained(model_path, subfolder="vae")
    scheduler = DDIMScheduler.from_pretrained(model_path, subfolder="scheduler")
    pipe = StreamDiffVSRPipeline.from_pretrained(model_path, controlnet=controlnet, vae=vae, unet=unet,
                                                 scheduler=scheduler, custom_pipeline=None).to(device)
    pipe.set_progress_bar_config(disable=True)
    of_model = raft_large(weights=Raft_Large_Weights.DEFAULT).to(device).eval()
    of_model.requires_grad_(False)
    environment = benchio.environment(device, diffusers=diffusers.__version__, repo=REPO, revision=REVISION,
                                      code_commit=CODE_COMMIT, dtype="float32",
                                      steps=STEPS, guidance_scale=0, seed=SEED,
                                      optical_flow="raft_large DEFAULT",
                                      attention="sdpa (authors: xformers)")
    meter = benchio.Meter(device)

    def restore(frames: np.ndarray) -> np.ndarray:
        set_seed(SEED)
        with torch.no_grad():
            out = pipe("", [Image.fromarray(frame) for frame in frames], num_inference_steps=STEPS, guidance_scale=0,
                       of_model=of_model)
        return np.stack([np.asarray(frame[0].convert("RGB")) for frame in out.images])

    warmed = set()
    for experiment in args.experiments:
        for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
            path = benchio.output_path(GROUP, experiment, clip, NAME)
            if path.exists() and not args.force:
                print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                continue
            frames = benchio.load_input(clip_dir)
            if frames.shape[1:] not in warmed:  # untimed: first-call CUDA / cuDNN setup at this frame size
                restore(frames[:3])
                warmed.add(frames.shape[1:])
            record = {"method": NAME, "experiment": experiment, "clip": clip, "environment": environment,
                      "native_scale": NATIVE_SCALE}
            with meter.phase(record, "upscale"):
                output = restore(frames)
            assert output.shape[1:3] == (frames.shape[1] * NATIVE_SCALE, frames.shape[2] * NATIVE_SCALE), output.shape
            with meter.phase(record, "resize"):
                output = benchio.resize(output, meta["target_size"], "lanczos")
            record["resize_to_target"] = "lanczos"
            benchio.save(path, output, record, meta)
            print(f"{experiment}/{clip}: {record['upscale_seconds']:.1f} s", flush=True)
    meter.close()


if __name__ == "__main__":
    main()
