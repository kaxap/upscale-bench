"""
upscale-bench runner for STAR (Xie et al., ICCV 2025, "Spatial-Temporal Augmentation with Text-to-Video Models for
Real-World Video Super-resolution"), I2VGen-XL-based version: a video UNet with a ControlNet on the upscaled input,
trained for real-world video super-resolution with a local information enhancement module and a dynamic frequency
loss. The input is bilinearly upscaled, encoded by the SVD temporal VAE, noised to t=899 and denoised in 15 DPM++ 2M
SDE steps (classifier-free guidance 7.5) in overlapping 32-frame chunks, decoded, and colour-matched to the input
(AdaIN), all as in the authors' inference_sr.py.

    star-light   SherryX/STAR I2VGen-XL-based/light_deg.pt (the light-degradation model), upscale 2,
                 prompt "a good video" (the script's default) + the model's positive prompt, seed 666

The upscale factor is a free parameter of the script (target size = factor x input; the authors run 4x), so 2x is
native here. The code is the authors' repository at a pinned commit (downloaded at run time). Two of its imports are
replaced: xformers' memory_efficient_attention by PyTorch's SDPA (same attention, no xformers wheel for this torch on
Windows) and fairscale's checkpoint_wrapper (training only). To fit 16 GB the frames are denoised in chunks of 8
(max_chunk_len, 50% overlap as upstream) instead of 32: with 32-frame chunks 10 GB spilled into shared system memory
and one denoising step of a 49-frame 640x480 clip took more than 9 minutes. Even so, the 1280x960 output of
sr2x_native would take ~2 h for four clips, so STAR was run on sr2x_ref only, and during the VAE decode the generator
and text encoder wait on the CPU (else the decode spills). The text encoder's forward drops two layout permutes that
current open_clip (batch-first) no longer needs. Pinned downloads replace the script's unpinned ones: the SVD temporal
VAE (stabilityai/stable-video-diffusion-img2vid) and the OpenCLIP ViT-H-14 text encoder (laion2b, as safetensors).

    uv run python run.py                     # sr2x_ref, all clips
    uv run python run.py --clips closeup
"""

import argparse
import importlib.machinery
import io
import sys
import tarfile
import types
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

GROUP, NAME = "star", "star-light"
CODE_COMMIT = "69b8bc53e4bb04267265fa9a288ee30882c5b2ed"  # NJU-PCALab/STAR main
REPO, REVISION, CHECKPOINT = "SherryX/STAR", "fa650549e6927fca127151221abd2dda884f02c2", "I2VGen-XL-based/light_deg.pt"
VAE_REPO, VAE_REVISION = "stabilityai/stable-video-diffusion-img2vid", "9cf024d5bfa8f56622af86c884f26a52f6676f2e"
CLIP_REPO, CLIP_REVISION = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "1c2b8495b28150b8a4922ee1c8edee224c284c0c"
# inference_sr.py defaults / inference_sr.sh settings
SCALE, PROMPT, STEPS, SOLVER_MODE, GUIDE_SCALE, MAX_CHUNK_LEN, NOISE_LEVELS, SEED = (
    2, "a good video", 15, "fast", 7.5, 8, 900, 666)  # the script's max_chunk_len is 32


def fetch_code() -> Path:
    root = HERE / ".cache" / "src" / f"STAR-{CODE_COMMIT}"
    if not root.exists():
        data = urllib.request.urlopen(f"https://codeload.github.com/NJU-PCALab/STAR/tar.gz/{CODE_COMMIT}").read()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            archive.extractall(root.parent, filter="data")
    return root


def install_stand_ins() -> None:
    def memory_efficient_attention(q, k, v, attn_bias=None, op=None, p=0.0, scale=None):
        # STAR calls it with [batch * heads, tokens, head_dim] tensors and no bias. SDPA uses its memory-efficient
        # kernels only for 4-D inputs (3-D ones fall back to materialising the full attention matrix, 28 GB here),
        # so a singleton heads dimension is added: the same attention
        assert attn_bias is None and p == 0.0
        return F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], scale=scale)[:, 0]

    xformers = types.ModuleType("xformers")
    xformers.ops = types.ModuleType("xformers.ops")
    # a spec without a distribution: importlib.util.find_spec works, and diffusers still sees no xformers package
    xformers.__spec__ = importlib.machinery.ModuleSpec("xformers", None)
    xformers.ops.__spec__ = importlib.machinery.ModuleSpec("xformers.ops", None)
    xformers.ops.memory_efficient_attention = memory_efficient_attention
    sys.modules["xformers"], sys.modules["xformers.ops"] = xformers, xformers.ops
    fairscale = types.ModuleType("fairscale")
    fairscale.nn = types.ModuleType("fairscale.nn")
    fairscale.nn.checkpoint = types.ModuleType("fairscale.nn.checkpoint")
    fairscale.nn.checkpoint.checkpoint_wrapper = lambda module, *args, **kwargs: module
    sys.modules.update({"fairscale": fairscale, "fairscale.nn": fairscale.nn,
                        "fairscale.nn.checkpoint": fairscale.nn.checkpoint})


def load_star():
    root = fetch_code()
    sys.path.insert(0, str(root))
    import diffusers  # noqa: F401  (checks for optional packages at import: before the stand-ins exist)

    install_stand_ins()
    import open_clip

    clip_weights = hf_hub_download(CLIP_REPO, "open_clip_model.safetensors", revision=CLIP_REVISION)
    create = open_clip.create_model_and_transforms

    def create_pinned(arch, *args, pretrained=None, **kwargs):
        assert arch == "ViT-H-14" and pretrained == "laion2b_s32b_b79k", (arch, pretrained)
        return create(arch, *args, pretrained=clip_weights, **kwargs)

    open_clip.create_model_and_transforms = create_pinned
    import video_to_video.video_to_video_model as v2v
    from diffusers import AutoencoderKLTemporalDecoder

    class PinnedVAE(AutoencoderKLTemporalDecoder):
        @classmethod
        def from_pretrained(cls, repo, *args, **kwargs):
            assert repo == VAE_REPO
            return AutoencoderKLTemporalDecoder.from_pretrained(repo, *args, revision=VAE_REVISION, **kwargs)

    v2v.AutoencoderKLTemporalDecoder = PinnedVAE

    def encode_with_transformer(self, text):
        # the authors' code, without its two NLD <-> LND permutes: open_clip 2.20 ran the text transformer
        # sequence-first, current open_clip runs it batch-first
        x = self.model.token_embedding(text)
        x = x + self.model.positional_embedding
        x = self.text_transformer_forward(x, attn_mask=self.model.attn_mask)
        return self.model.ln_final(x)

    v2v.FrozenOpenCLIPEmbedder.encode_with_transformer = encode_with_transformer
    return root, v2v


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["sr2x_ref"], help="sr2x_native: hours on 16 GB")
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    from easydict import EasyDict

    root, v2v = load_star()
    from inference_utils import collate_fn, preprocess, tensor2vid
    from video_super_resolution.color_fix import adain_color_fix
    from video_to_video.utils.seed import setup_seed

    device = torch.device("cuda")
    checkpoint = hf_hub_download(REPO, CHECKPOINT, revision=REVISION)
    model_cfg = EasyDict(__name__="model_cfg")
    model_cfg.model_path = checkpoint
    model = v2v.VideoToVideo_sr(model_cfg)  # loads the checkpoint non-strictly, as upstream; checked below
    # upstream moves the 2B-parameter generator to the GPU in float32 (8 GB) and halves it there; the freed float32
    # blocks stay fragmented in PyTorch's cache, and on a 16 GB card Windows then spills into system memory (every
    # denoising step ~20x slower). A round trip through the CPU repacks the float16 weights.
    model.generator.to("cpu")
    torch.cuda.empty_cache()
    model.generator.to(device)
    torch.cuda.empty_cache()
    print(f"resident: {torch.cuda.memory_allocated() / 2**30:.1f} GB allocated, "
          f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserved", flush=True)
    # the temporal VAE decode (3 frames at a time) does not use the generator or the text encoder: they wait on the
    # CPU meanwhile (5.5 GB), else the decode spills into system memory (~15 min per 49-frame clip instead of ~2)
    decode = model.vae_decode_chunk

    def decode_without_resident_models(z, chunk_size=3):
        model.generator.to("cpu")
        model.text_encoder.model.to("cpu")
        torch.cuda.empty_cache()
        try:
            return decode(z, chunk_size)
        finally:
            model.generator.to(device)
            model.text_encoder.model.to(device)

    model.vae_decode_chunk = decode_without_resident_models
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    missing = [k for k in model.generator.state_dict() if k not in state]
    unexpected = [k for k in state if k not in model.generator.state_dict()]
    print(f"checkpoint: {len(state)} tensors, missing {len(missing)} {missing[:3]}, unexpected {len(unexpected)}",
          flush=True)
    del state
    environment = benchio.environment(device, repo=REPO, revision=REVISION, checkpoint=CHECKPOINT,
                                      code_commit=CODE_COMMIT, vae=f"{VAE_REPO}@{VAE_REVISION}",
                                      text_encoder=f"{CLIP_REPO}@{CLIP_REVISION}", dtype="float16 (autocast)",
                                      upscale=SCALE, prompt=PROMPT, steps=STEPS, solver="dpmpp_2m_sde",
                                      solver_mode=SOLVER_MODE, guide_scale=GUIDE_SCALE, max_chunk_len=MAX_CHUNK_LEN,
                                      total_noise_levels=NOISE_LEVELS, seed=SEED, color_fix="adain",
                                      attention="sdpa (authors: xformers)", checkpoint_missing_keys=len(missing))
    meter = benchio.Meter(device)

    def restore(frames: np.ndarray) -> np.ndarray:
        # STAR.enhance_a_video, from the decoded frames on: load_video gives BGR frames, preprocess flips them to RGB
        video_data = preprocess(list(np.ascontiguousarray(frames[..., ::-1])))
        _, _, h, w = video_data.shape
        pre_data = {"video_data": video_data, "y": PROMPT + model.positive_prompt, "target_res": (h * SCALE, w * SCALE)}
        setup_seed(SEED)
        with torch.no_grad():
            data_tensor = collate_fn(pre_data, "cuda:0")
            output = model.test(data_tensor, NOISE_LEVELS, steps=STEPS, solver_mode=SOLVER_MODE,
                                guide_scale=GUIDE_SCALE, max_chunk_len=MAX_CHUNK_LEN)
        output = adain_color_fix(tensor2vid(output), video_data)  # [F, H, W, C] float 0..255
        return output.round().clamp(0, 255).to(torch.uint8).numpy()

    warmed = set()
    for experiment in args.experiments:
        for clip, meta, clip_dir in benchio.clips(experiment, args.clips):
            path = benchio.output_path(GROUP, experiment, clip, NAME)
            if path.exists() and not args.force:
                print(f"skip {experiment}/{clip}/{path.name} (exists)", flush=True)
                continue
            frames = benchio.load_input(clip_dir)
            if frames.shape[1:] not in warmed:  # untimed: first-call CUDA / cuDNN setup at this frame size
                restore(frames[:4])
                warmed.add(frames.shape[1:])
            record = {"method": NAME, "experiment": experiment, "clip": clip, "environment": environment,
                      "native_scale": SCALE}
            with meter.phase(record, "upscale"):
                output = restore(frames)
            benchio.save(path, output, record, meta)
            print(f"{experiment}/{clip}: {record['upscale_seconds']:.1f} s", flush=True)
    meter.close()


if __name__ == "__main__":
    main()
