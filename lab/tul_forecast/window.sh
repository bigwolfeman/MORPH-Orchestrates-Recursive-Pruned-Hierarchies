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
# Gate continuation or quality evaluation under the same exclusive GPU lease.
mode=${1:?use gate or evaluate}
deadline=${2:?supply an absolute end time in Unix seconds}
[[ "$deadline" =~ ^[0-9]+$ ]]
remaining=$((deadline - $(date +%s)))
((remaining > 30))
exec 9>"$HOME/morph-scratch/gpu.lock"
flock -n 9
case "$mode" in
   evaluate|eval_gate|eval_local|eval_factorial|eval_reset)
       if [[ "$mode" = evaluate ]]; then mode=eval_credit; fi
       checkpoint=$(realpath -e "${3:?supply a sealed credit checkpoint}")
       [[ -f "${checkpoint%.pt}.digest.json" ]]
       out=$(mktemp -d "$(dirname "$checkpoint")/eval-$(basename "$checkpoint" .pt)-XXXXXXXX")
       echo "$out"
       timeout --kill-after=5s "$((remaining-8))s" taskset -c 0 nice -n 15 \
         "$py" -Bu -m "lab.tul_forecast.$mode" "out=$out" "checkpoint=$checkpoint" \
         2>&1 | tee "$out/console.log"
       ;;
   gate|fast|local|factorial|reset)
       module=lab.tul_forecast.window_train
       root=/mnt/old-home/morph-scratch/tul-$mode-2026-12-19
       if [[ "$mode" = gate ]]; then module=lab.tul_forecast.gate; fi
       if [[ "$mode" = factorial || "$mode" = reset ]]; then
           root="${TUL_AM_RUNS:-$PWD/ignored/experiment-artifacts/2026-12-20-tul}/$mode"
       fi
       mkdir -p "$root"
       [[ ! -e "$root/PAUSE" ]]
       resume=${3:-null}
       while true; do
           remaining=$((deadline - $(date +%s)))
           ((remaining > 90))
           out=$(mktemp -d "$root/$(date +%Y%m%d-%H%M%S)-XXXXXXXX")
           echo "$out"
           rc=0
           timeout --kill-after=5s "$((remaining-8))s" taskset -c 0 nice -n 15 \
             "$py" -Bu -m "$module" --config-name "$mode" "out=$out" "resume=$resume" \
             "stop_at=$((deadline-${TUL_SAVE_SECONDS:-75}))" > "$out/console.log" 2>&1 || rc=$?
           tail -14 "$out/console.log"
           if ((rc != 75)); then exit "$rc"; fi
           resume="$out/step12004.pt"
           [[ -f "$resume" && -f "$out/witness.digest.json" ]]
       done
       ;;
   *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
