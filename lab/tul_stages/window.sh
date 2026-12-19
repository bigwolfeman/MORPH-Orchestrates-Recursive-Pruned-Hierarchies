#!/usr/bin/env bash
# Local RTX 5090. Units end at the common 12k evaluation boundary.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
out="$PWD/ignored/experiment-artifacts/2026-12-18-tul-two-learned-stages"
script="$PWD/lab/tul_stages/window.sh"
py="$HOME/11-DiffusionBlocks-Testing/.venv/bin/python"
pc="$HOME/clones/parcae/parcae-wt-pcalm"
pinned="$HOME/.codex/worktrees/tul-dec15-detail/parcae"
results="$pc/docs/experiments/results"
active="$results/2026-12-17-match-mixed-training-with-all-records-active"
boundaries="$results/2026-12-17-train-two-level-token-boundaries"
base="$results/2026-12-16-train-eight-token-unpacking"
export PYTHONPATH="$PWD:$pinned:$pc:$active:$boundaries:$base"
export PYTHONDONTWRITEBYTECODE=1
unit=tul-stages-window1
attempts=${TUL_ATTEMPTS:-/mnt/old-home/morph-scratch/tul-stages-2026-12-18}
case "${1:-}" in
    status)
        /usr/bin/python -B -m lab.tul_stages.status
        ;;
    pause|stop)
        # PAUSE allows a checkpoint. STOP takes the emergency path.
        touch "$out/${1^^}"
        ;;
    start|resume|follow)
        [[ -f "$out/mixed/summary.json" && -x "$py" && -d "$attempts" && -w "$attempts" ]]
        if systemctl --user is-active --quiet "$unit"; then
            echo "Window supervisor is already running" >&2
            exit 1
        fi
        if [[ "$1" = resume ]]; then
            for flag in STOP PAUSE; do
                if [[ -e "$out/$flag" ]]; then
                    mv -n "$out/$flag" "$out/$flag.$(date +%s%N)"
                fi
            done
        fi
        [[ ! -e "$out/PAUSE" && ! -e "$out/STOP" ]]
        mode=run
        if [[ "$1" = follow ]]; then
            mode=follow
        fi
        systemd-run --user --unit="$unit" --collect --working-directory="$PWD" \
          --property=TimeoutStopSec=12s --property=KillMode=control-group \
          --property=Nice=15 --property=CPUWeight=10 \
          --property="StandardOutput=append:$out/queue.log" \
          --property="StandardError=append:$out/queue.log" \
          --setenv="TUL_PYTHON=$py" --setenv="TUL_ATTEMPTS=$attempts" --setenv=OMP_NUM_THREADS=1 \
          --setenv=CUBLAS_WORKSPACE_CONFIG=:4096:8 \
          --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
          --setenv=NUMEXPR_NUM_THREADS=1 --setenv=TORCHINDUCTOR_COMPILE_THREADS=1 \
          --setenv=WANDB_MODE=offline --setenv=HF_HUB_OFFLINE=1 \
          --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --setenv=HYDRA_FULL_ERROR=1 \
          /usr/bin/taskset -c 0 /usr/bin/bash "$script" supervised "$mode"
        ;;
    supervised)
        if [[ "$2" = follow ]]; then
            # An independently launched Flat14 unit holds the lease on the first night.
            # Once it exits, insist on a verified result before starting the pair.
            /usr/bin/python -Bu -m lab.tul_stages.status --wait-flat
        else
            /usr/bin/python -Bu -m lab.tul_stages.queue flat
        fi
        if [[ ! -e "$out/STOP" && ! -e "$out/PAUSE" ]]; then
            /usr/bin/python -Bu -m lab.tul_stages.status --require-flat
            /usr/bin/python -Bu -m lab.tul_stages.queue primary
        fi
        ;;
    *)
        echo "usage: bash lab/tul_stages/window.sh start|status|pause|stop|resume" >&2
        exit 2
        ;;
esac
