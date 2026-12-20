#!/usr/bin/env bash
# The Python worker takes the shared GPU lock and returns 75 for the cold replay.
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
export RAYON_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
deadline=${1:?provide an absolute end time in Unix seconds}
root=${2:?provide an absolute storage directory}
resume=${3:-null}
[[ "$deadline" =~ ^[0-9]+$ && "$root" == /* ]]
mkdir -p "$root"
while true; do
    if [[ "$resume" != null ]]; then
        [[ "$resume" == /* && -f "$resume" && -f "${resume%.pt}.digest.json" ]]
    fi
    remaining=$((deadline-$(date +%s)))
    margin=${TUL_SAVE_SECONDS:-120}
    (( remaining > margin+15 ))
    [[ ! -e "$root/PAUSE" && ! -e "$root/STOP" ]]
    out=$(mktemp -d "$root/readout-$(date +%Y%m%d-%H%M%S)-XXXXXXXX")
    echo "$out"
    rc=0
    timeout --kill-after=5s "$((remaining-8))s" taskset -c 0 nice -n 15 \
        "$py" -Bu -m lab.tul_readout.train "out=$out" "resume=$resume" \
        "stop_at=$((deadline-margin))" > "$out/console.log" 2>&1 || rc=$?
    tail -18 "$out/console.log"
    if (( rc != 75 )); then exit "$rc"; fi
    resume="$out/step32.pt"
    [[ -f "$resume" && -f "$out/witness.digest.json" ]]
done
