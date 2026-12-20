#!/usr/bin/env bash
# The training process owns the GPU lock. The data builder is CPU only.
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
mode=${1:?use data, flat14 or twice_learned}
deadline=${2:?provide the hard stop in Unix seconds}
data=${3:?provide an absolute data directory}
[[ "$deadline" =~ ^[0-9]+$ && "$data" == /* ]]
root=$(dirname "$data")
[[ ! -e "$root/PAUSE" && ! -e "$root/STOP" ]]
case "$mode" in
  data)
    remaining=$((deadline-$(date +%s)))
    (( remaining > 30 ))
    [[ ! -e "$data" ]]
    mkdir -p "$data"
    export CUDA_VISIBLE_DEVICES=""
    timeout --kill-after=5s "$((remaining-8))s" taskset -c 0 nice -n 15 "$py" -Bu \
      -m lab.tul_capacity.data "out=$data" "stop_at=$((deadline-12))" 2>&1 | tee "$data/console.log"
    ;;
  flat14|twice_learned)
    length=${4:?use 1024 or 4096}
    resume=${5:-null}
    [[ -f "$data/summary.json" && ( "$length" == 1024 || "$length" == 4096 ) ]]
    if [[ "$resume" != null ]]; then
      [[ "$resume" == /* && -f "$resume" && -f "${resume%.pt}.digest.json" ]]
    fi
    while true; do
      remaining=$((deadline-$(date +%s)))
      margin=${TUL_CAPACITY_SAVE_SECONDS:-120}
      (( remaining > margin+15 ))
      [[ ! -e "$root/PAUSE" && ! -e "$root/STOP" ]]
      out=$(mktemp -d "$root/$mode-$length-$(date +%Y%m%d-%H%M%S)-XXXXXXXX")
      echo "$out"
      rc=0
      timeout --kill-after=5s "$((remaining-8))s" taskset -c 0 nice -n 15 "$py" -Bu \
        -m lab.tul_capacity.train "data=$data" "key=$mode" "length=$length" "out=$out" \
        "resume=$resume" "stop_at=$((deadline-margin))" > "$out/console.log" 2>&1 || rc=$?
      tail -15 "$out/console.log"
      if (( rc != 75 )); then exit "$rc"; fi
      resume="$out/step12004.pt"
      [[ -f "$resume" && -f "$out/witness.digest.json" ]]
    done
    ;;
  *) echo "usage: bash lab/tul_capacity/window.sh data|flat14|twice_learned deadline data_dir [width] [resume.pt]" >&2; exit 2;;
esac
