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
# Usage: bash lab/tul_forecast/credit.sh EPOCH_DEADLINE [SEALED_RESUME_PATH]
# Both the worker and the outer watchdog have absolute cutoffs.
deadline=${1:?need an absolute end time in Unix seconds}
remaining=$((deadline - $(date +%s)))
((remaining > 150))
root=/mnt/old-home/morph-scratch/tul-credit-2026-12-19
mkdir -p "$root"
resume=${2:-null}
exec 9>"$HOME/morph-scratch/gpu.lock"
flock -n 9
while true; do
    out=$(mktemp -d "$root/$(date +%Y%m%d-%H%M%S)-XXXXXXXX")
    echo "$out"
    remaining=$((deadline - $(date +%s)))
    ((remaining > 90))
    rc=0
    timeout --kill-after=5s "$((remaining-8))s" taskset -c 0 nice -n 15 \
      "$py" -Bu -m lab.tul_forecast.credit "out=$out" "resume=$resume" \
      "stop_at=$((deadline-75))" > "$out/console.log" 2>&1 || rc=$?
    tail -10 "$out/console.log"
    if (( rc != 75 )); then exit "$rc"; fi
    resume="$out/step12004.pt"
    [[ -f "$resume" && -f "$out/witness.digest.json" ]]
done
