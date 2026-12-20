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
mode=${1:?use parents or capacity}
deadline=${2:?pass an absolute Unix deadline}
root=${TUL_AM_RUNS:-$PWD/ignored/experiment-artifacts/2026-12-20-tul}
args=("mode=$mode")
case "$mode" in
  parents)
    label=parents
    if [[ -n "${3:-}" ]]; then
        [[ -f "$3" && -f "${3%.pt}.digest.json" ]]
        args+=("controls=$3")
        label=controls
    fi
    ;;
  capacity)
    key=${3:?expected flat14 or twice_learned}
    width=${4:?training context}
    prefix=${5:?prompt length}
    trial=${6:?directory of completed capacity scoring}
    checkpoint=$(/usr/bin/python -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$trial/summary.json")
    args+=("capacity_trial=$trial")
    [[ -f "$checkpoint" && -f "${checkpoint%.pt}.digest.json" ]]
    args+=("capacity_data=$root/capacity/data" "capacity_key=$key" "capacity_width=$width"
           "capacity_checkpoint=$checkpoint" "prefix=$prefix" 'outputs=[256]')
    label=$key-$width-$prefix
    ;;
  *) echo "Unknown timing case: $mode" >&2; exit 2 ;;
esac
[[ "$deadline" =~ ^[0-9]+$ && ! -e "$root/PAUSE" && ! -e "$root/STOP" ]]
remaining=$((deadline-$(date +%s)))
((remaining>120))
mkdir -p "$root/timing"
exec 9>"$HOME/morph-scratch/gpu.lock"
flock -n 9
for attempt in 1 2; do
    [[ ! -e "$root/STOP" && ! -e "$root/PAUSE" ]]
    remaining=$((deadline-$(date +%s)))
    ((remaining>120))
    out=$(mktemp -d "$root/timing/$label-$(date +%Y%m%d-%H%M%S)-XXXXXXXX")
    echo "$out"
    rc=0
    timeout --kill-after=5s "$((remaining-8))s" taskset -c 0 nice -n 15 \
      "$py" -Bu -m lab.tul_latency.measure "out=$out" "${args[@]}" \
      > "$out/console.log" 2>&1 || rc=$?
    tail -12 "$out/console.log"
    if (( rc!=75 )); then exit "$rc"; fi
    [[ -s "$out/insufficient.json" ]]
done
exit 75
