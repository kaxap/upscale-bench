"""
upscale-bench runner for SparkVSR (Yu et al., ECCV 2026, "Interactive Video Super-Resolution via Sparse Keyframe
Propagation"): CogVideoX1.5-5B (image-to-video variant) trained like DOVE in two stages to restore a bilinearly
upscaled video in one transformer step, optionally conditioned on a few high-resolution keyframes whose detail it
propagates through the clip. Without keyframes (no_ref) it is a blind one-step video upscaler.

    sparkvsr                 JiongzeYu/SparkVSR (stage-2), no_ref mode, bf16, upscale 2
    sparkvsr-ref-<method>    the same with frame 0 of another model's output as the keyframe (--ref-from
                             <group>/<method>, e.g. seedvr2/seedvr2-3b); the authors recommend one keyframe (index 0)
                             for clips of ~48 frames and a strong image upscaler (PiSA-SR or nano-banana-pro) to make it

The per-clip computation is the authors' process_video_ref_i2v from sparkvsr_inference_script.py at a pinned commit
(downloaded at run time; its unused imports decord and pyiqa are stubbed). As in the authors' commands (--is_vae_st,
ref_guidance_scale 1.0), the VAE uses slicing and tiling. Seed 42, reset for every clip.

    uv run python run.py
    uv run python run.py --ref-from seedvr2/seedvr2-3b
"""

import argparse
import importlib.util
import sys
import types
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
import benchio  # noqa: E402

benchio.model_cache(HERE)

import diffusers  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from diffusers import CogVideoXDPMScheduler, CogVideoXImageToVideoPipeline  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

GROUP, NAME = "sparkvsr", "sparkvsr"
CODE_COMMIT = "a082284b80005bb5615c0f5f5f5ed66650b1b1e7"  # taco-group/SparkVSR main
REPO, REVISION = "JiongzeYu/SparkVSR", "ec23be78e9f28c4433f61ec737ce6e17559cda90"
SCALE, SEED, NOISE_STEP, SR_NOISE_STEP = 2, 42, 0, 399  # script defaults (upscale 4 there)
REF_INDEX, REF_GUIDANCE = 0, 1.0  # the authors' advice for ~48-frame clips; default guidance


def load_spark_script():
    """the authors' sparkvsr_inference_script.py; decord (video reading) and pyiqa (metrics) are not used here"""
    import torchvision.io

    if not hasattr(torchvision.io, "write_video"):  # removed from recent torchvision; the script only imports it
        torchvision.io.write_video = None
    decord = types.ModuleType("decord")
    decord.bridge = types.SimpleNamespace(set_bridge=lambda name: None)
    sys.modules.setdefault("decord", decord)
    sys.modules.setdefault("pyiqa", types.ModuleType("pyiqa"))
    path = HERE / ".cache" / "src" / f"sparkvsr-{CODE_COMMIT[:7]}" / "sparkvsr_inference_script.py"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/taco-group/SparkVSR/{CODE_COMMIT}/sparkvsr_inference_script.py"
        urllib.request.urlretrieve(url, path.with_suffix(".part"))
        path.with_suffix(".part").rename(path)
    spec = importlib.util.spec_from_file_location("sparkvsr_inference_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def empty_prompt_embedding(model_path: Path, max_length: int, dtype: torch.dtype) -> torch.Tensor:
    """T5 embedding of "" exactly as process_video computes it when no cached embedding exists; cached on disk"""
    cache = HERE / ".cache" / f"empty_prompt_embedding_{REVISION[:7]}.safetensors"
    if not cache.exists():
        from transformers import T5EncoderModel, T5Tokenizer

        tokenizer = T5Tokenizer.from_pretrained(model_path, subfolder="tokenizer")
        encoder = T5EncoderModel.from_pretrained(model_path, subfolder="text_encoder", torch_dtype=dtype).to("cuda")
        ids = tokenizer("", padding="max_length", max_length=max_length, truncation=True, add_special_tokens=True,
                        return_tensors="pt").input_ids
        with torch.no_grad():
            embedding = encoder(ids.to("cuda"))[0].cpu()
        del encoder
        torch.cuda.empty_cache()
        save_file({"prompt_embedding": embedding.contiguous()}, cache)
    return load_file(cache)["prompt_embedding"]


def swap_transformer(pipe, device: torch.device) -> None:
    """Keeps the VAE on the GPU and moves the 11 GB transformer there only for its forward pass. (diffusers' model CPU
    offload does not work with the authors' code: it sends the video to pipe.vae.device, which reports the CPU while the
    VAE is offloaded, and the offload hook moves only the VAE, not its input, to the GPU.)"""
    pipe.vae.to(device)
    transformer = pipe.transformer.to("cpu")
    forward = transformer.forward

    def forward_on_gpu(*args, **kwargs):
        transformer.to(device)
        try:
            return forward(*args, **kwargs)
        finally:
            transformer.to("cpu")
            torch.cuda.empty_cache()

    transformer.forward = forward_on_gpu


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["sr2x_native", "sr2x_ref"])
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--ref-from", default=None, metavar="GROUP/METHOD",
                        help="keyframe 0 from this model's output in work/outputs (default: no keyframe)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device, dtype = torch.device("cuda"), torch.bfloat16
    spark = load_spark_script()
    name = NAME if not args.ref_from else f"{NAME}-ref-{args.ref_from.split('/')[1]}"
    model_path = Path(snapshot_download(REPO, revision=REVISION))
    pipe = CogVideoXImageToVideoPipeline.from_pretrained(model_path, text_encoder=None, tokenizer=None,
                                                         torch_dtype=dtype)
    pipe.scheduler = CogVideoXDPMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    embedding = empty_prompt_embedding(model_path, pipe.transformer.config.max_text_seq_length, dtype)
    swap_transformer(pipe, device)  # transformer (11 GB) and VAE activations take turns on the GPU
    # process_video_ref_i2v sends the video to pipe.device, which diffusers takes from the first module it finds in an
    # unordered set; with the transformer parked on the CPU that can be the CPU, so the pipeline reports the GPU
    pipe.__class__ = type("PinnedDevicePipeline", (pipe.__class__,),
                          {"device": property(lambda self: device), "dtype": property(lambda self: dtype)})
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    environment = benchio.environment(device, diffusers=diffusers.__version__, repo=REPO, revision=REVISION,
                                      code_commit=CODE_COMMIT, dtype="bfloat16", upscale=SCALE,
                                      upscale_mode="bilinear", noise_step=NOISE_STEP, sr_noise_step=SR_NOISE_STEP,
                                      seed=SEED, ref_mode="custom" if args.ref_from else "no_ref",
                                      ref_from=args.ref_from, ref_indices=[REF_INDEX] if args.ref_from else [],
                                      ref_guidance_scale=REF_GUIDANCE, vae_slicing_tiling=True,
                                      cpu_offload="transformer between calls")
    meter = benchio.Meter(device)

    def restore(frames: np.ndarray, ref_frame: np.ndarray | None) -> np.ndarray:
        assert (len(frames) - 1) % 8 == 0 and frames.shape[1] % 16 == 0 and frames.shape[2] % 16 == 0  # no padding
        torch.manual_seed(SEED)
        video = torch.from_numpy(frames).permute(0, 3, 1, 2).float()  # [F, C, H, W], 0..255, as the script reads it
        video = F.interpolate(video, size=(frames.shape[1] * SCALE, frames.shape[2] * SCALE), mode="bilinear",
                              align_corners=False)
        video = (video / 255.0 * 2.0 - 1.0)[None].permute(0, 2, 1, 3, 4).contiguous()  # [1, C, F, H, W], -1..1
        refs, indices = [], []
        if ref_frame is not None:  # [H, W, 3] uint8 at the target size -> [C, H, W] in -1..1, as the script loads refs
            refs, indices = [torch.from_numpy(ref_frame).permute(2, 0, 1).float() / 255.0 * 2.0 - 1.0], [REF_INDEX]
        with torch.no_grad():
            out = spark.process_video_ref_i2v(pipe=pipe, video=video, prompt="", ref_frames=refs, ref_indices=indices,
                                              chunk_start_idx=0, noise_step=NOISE_STEP, sr_noise_step=SR_NOISE_STEP,
                                              empty_prompt_embedding=embedding, ref_guidance_scale=REF_GUIDANCE)
        out = out[0].permute(1, 2, 3, 0).float().cpu()  # [F, H, W, C], 0..1
        return (out * 255.0).round().to(torch.uint8).numpy()

    warmed = set()
    for experiment in args.experiments:
        for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
            path = benchio.output_path(GROUP, experiment, clip, name)
            if path.exists() and not args.force:
                print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                continue
            frames = benchio.load_input(clip_dir)
            ref = None
            if args.ref_from:
                group, method = args.ref_from.split("/")
                ref = np.load(benchio.output_path(group, experiment, clip, method), mmap_mode="r")[REF_INDEX].copy()
            if frames.shape[1:] not in warmed:  # untimed: first-call CUDA / cuDNN setup at this frame size
                restore(frames[:9], ref)
                warmed.add(frames.shape[1:])
            record = {"method": name, "experiment": experiment, "clip": clip, "environment": environment,
                      "native_scale": SCALE}
            with meter.phase(record, "upscale"):
                output = restore(frames, ref)
            benchio.save(path, output, record, meta)
            print(f"{experiment}/{clip}: {record['upscale_seconds']:.1f} s", flush=True)
    meter.close()


if __name__ == "__main__":
    main()
