"""
Reproduces every Steppe-Wan2.1 run of the report card, in priority order (Linux, Windows, macOS).
Wall time for all stages: ~6 h on 4 Xeon CPU cores, ~19 min on an RTX 4090 Laptop GPU (16 GB).

    uv run python run_all.py                       all stages, auto device (CUDA if this torch build has it)
    uv run python run_all.py native ref            only these stages
    uv run python run_all.py all --device cpu      anything after the stage names is passed on to run.py

Stages: native | ref | vfi | sweep | demo | precision. Outputs that already exist are skipped, so an interrupted run
resumes where it stopped.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

STAGES = {
    # 640x480 -> 1280x960, the real use case
    "native": [["--experiment", "sr2x_native", "--configs", "steppe-200M-1step", "steppe-20M-1step", "wanvae-roundtrip"]],
    # 320x240 -> 640x480 vs the original frames
    "ref": [["--experiment", "sr2x_ref", "--configs", "steppe-200M-1step", "steppe-20M-1step", "wanvae-roundtrip",
             "wanvae-floor", "steppe-200M-base"]],
    # 12.5 fps -> 25 fps vs the dropped frames
    "vfi": [["--experiment", "vfi2x_ref", "--configs", "steppe-200M-1step", "steppe-20M-1step", "wanvae-floor"]],
    # hff / guidance / seed / temporal-window ablations
    "sweep": [["--experiment", "sr2x_ref", "--configs", "steppe-200M-1step_hff-off", "steppe-200M-1step_hff0.3",
               "steppe-200M-1step_hff0.6", "steppe-200M-1step_hff1.0", "steppe-200M-1step_g2"],
              ["--experiment", "sr2x_ref", "--clips", "spin", "closeup", "--configs", "steppe-200M-1step_seed1",
               "steppe-200M-1step_win4"]],
    # 2x resolution + 2x frame rate in one pass
    "demo": [["--experiment", "st2x_native", "--configs", "steppe-200M-1step"]],
    # bf16 vs fp32 VAE on one clip
    "precision": [["--experiment", "sr2x_ref", "--clips", "closeup", "--configs", "steppe-200M-1step",
                   "--vae-dtype", "float32", "--suffix", "@fp32vae"]],
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # no `choices`: some Python versions check the (list) default against them as one value and always reject it
    parser.add_argument("stages", nargs="*", default=[], metavar="stage", help="all | " + " | ".join(STAGES))
    args, passthrough = parser.parse_known_args()
    unknown = [s for s in args.stages if s != "all" and s not in STAGES]
    if unknown:
        parser.error(f"unknown stage(s) {', '.join(unknown)}; choose from all, {', '.join(STAGES)}")
    stages = list(STAGES) if not args.stages or "all" in args.stages else args.stages
    os.environ.setdefault("HF_HUB_OFFLINE", "0")
    for stage in stages:
        for run_args in STAGES[stage]:
            command = [sys.executable, str(HERE / "run.py"), *run_args, *passthrough]
            print(f"== {stage}: {' '.join(command[2:])}", flush=True)
            result = subprocess.run(command, cwd=HERE)
            if result.returncode:
                return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
