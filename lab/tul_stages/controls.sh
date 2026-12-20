#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
py="$HOME/11-DiffusionBlocks-Testing/.venv/bin/python"
pc="$HOME/clones/parcae/parcae-wt-pcalm"
pinned="$HOME/.codex/worktrees/tul-dec15-detail/parcae"
results="$pc/docs/experiments/results"
active="$results/2026-12-17-match-mixed-training-with-all-records-active"
boundaries="$results/2026-12-17-train-two-level-token-boundaries"
base="$results/2026-12-16-train-eight-token-unpacking"
export PYTHONPATH="$PWD:$pinned:$pc:$active:$boundaries:$base"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export WANDB_MODE=offline HF_HUB_OFFLINE=1 HYDRA_FULL_ERROR=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Window 2. Keep the original study index and write new tensors on the runs volume.
deadline=${1:?absolute Unix deadline required}
root=${TUL_AM_RUNS:?set the fast output root}
export TUL_ATTEMPTS="$root/controls" TUL_PYTHON="$py"
mkdir -p "$TUL_ATTEMPTS"
study="$PWD/ignored/experiment-artifacts/2026-12-18-tul-two-learned-stages"
[[ "$deadline" =~ ^[0-9]+$ && -s "$study/mixed/summary.json" ]]
remaining=$((deadline-$(date +%s)))
(( remaining>300 ))
[[ ! -e "$root/STOP" && ! -e "$root/PAUSE" && ! -e "$study/STOP" && ! -e "$study/PAUSE" ]]
# The original supervisor holds the global lease and already owns the
# worker monitor. Give it time to publish a timed checkpoint.
taskset -c 0 nice -n 15 /usr/bin/python -Bu -m lab.tul_stages.queue controls --until 12000 &
worker=$!
while kill -0 "$worker" 2>/dev/null; do
    if [[ -e "$root/STOP" ]]; then
        touch "$study/STOP"
        break
    fi
    if [[ -e "$root/PAUSE" ]] || (( $(date +%s) >= deadline-180 )); then
        touch "$study/PAUSE"
        break
    fi
    sleep 5
done
wait "$worker"
