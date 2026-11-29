#!/usr/bin/env bash
# Reproduces every Steppe-Wan2.1 run of the report card, in priority order. CPU-only timings: ~4.5 h on 4 cores.
#   ./run_all.sh            all stages
#   ./run_all.sh native     one stage: native | ref | vfi | sweep | demo | precision
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
run() { uv run --no-sync python run.py "$@"; }
stage=${1:-all}

if [[ $stage == all || $stage == native ]]; then  # 640x480 -> 1280x960, the real use case
  run --experiment sr2x_native --configs steppe-200M-1step steppe-20M-1step wanvae-roundtrip
fi
if [[ $stage == all || $stage == ref ]]; then     # 320x240 -> 640x480 vs the original frames
  run --experiment sr2x_ref --configs steppe-200M-1step steppe-20M-1step wanvae-roundtrip wanvae-floor steppe-200M-base
fi
if [[ $stage == all || $stage == vfi ]]; then     # 12.5 fps -> 25 fps vs the dropped frames
  run --experiment vfi2x_ref --configs steppe-200M-1step steppe-20M-1step wanvae-floor
fi
if [[ $stage == all || $stage == sweep ]]; then   # hff / guidance / seed / temporal-window ablations
  run --experiment sr2x_ref --configs steppe-200M-1step_hff-off steppe-200M-1step_hff0.3 steppe-200M-1step_hff0.6 \
      steppe-200M-1step_hff1.0 steppe-200M-1step_g2
  run --experiment sr2x_ref --clips spin closeup --configs steppe-200M-1step_seed1 steppe-200M-1step_win4
fi
if [[ $stage == all || $stage == demo ]]; then    # 2x resolution + 2x frame rate in one pass
  run --experiment st2x_native --configs steppe-200M-1step
fi
if [[ $stage == all || $stage == precision ]]; then  # bf16 vs fp32 VAE on one clip
  run --experiment sr2x_ref --clips closeup --configs steppe-200M-1step --vae-dtype float32 --suffix @fp32vae
fi
