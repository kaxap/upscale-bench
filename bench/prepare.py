"""
Builds the experiment inputs (and ground truth) for every clip in clips.json into work/inputs/.

    uv run python prepare.py
"""

import json

from common import INPUTS, ROOT, load_spec, read_video_rgb, resize_frames, save_frames


def main() -> None:
    spec = load_spec()
    source = ROOT / spec["source"]
    for experiment, setup in spec["experiments"].items():
        for clip, clip_setup in spec["clips"].items():
            if clip not in setup.get("clips", spec["clips"]):
                continue
            directory = INPUTS / experiment / clip
            start, frames = clip_setup["start"], setup["frames"]
            original = read_video_rgb(source, start, frames)
            height, width = original.shape[1:3]
            meta = {"experiment": experiment, "clip": clip, "source_start_frame": start, "source_frames": frames}
            if setup["kind"] == "spatial":
                scale = setup["input_scale"]
                if scale == 1.0:
                    model_input = original
                else:
                    size = (round(width * scale), round(height * scale))
                    model_input = resize_frames(original, size, "bicubic")
                if setup["reference"]:
                    save_frames(directory / "reference.npy", original)
                meta.update(
                    input_size=[model_input.shape[2], model_input.shape[1]],
                    target_size=[model_input.shape[2] * 2, model_input.shape[1] * 2],
                    input_frames=int(model_input.shape[0]),
                    target_frames=int(model_input.shape[0]),
                    fps=spec["fps"],
                )
            elif setup["kind"] == "spatiotemporal":
                model_input = original
                meta.update(
                    input_size=[width, height],
                    target_size=[width * 2, height * 2],
                    input_frames=int(frames),
                    target_frames=int(2 * frames - 1),
                    input_fps=spec["fps"],
                    fps=spec["fps"] * 2,
                )
            else:
                stride = setup["input_stride"]
                model_input = original[::stride]
                save_frames(directory / "reference.npy", original)
                meta.update(
                    input_size=[width, height],
                    target_size=[width, height],
                    input_frames=int(model_input.shape[0]),
                    target_frames=int(original.shape[0]),
                    input_fps=spec["fps"] / stride,
                    fps=spec["fps"],
                )
            save_frames(directory / "input.npy", model_input)
            (directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(experiment, clip, model_input.shape, "->", meta["target_frames"], meta["target_size"])


if __name__ == "__main__":
    main()
