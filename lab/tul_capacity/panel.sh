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
# Run only missing trials. Select restart states by sealed cursor, never quality.
deadline=${1:?absolute Unix deadline required}
root=${TUL_AM_RUNS:-$PWD/ignored/experiment-artifacts/2026-12-20-tul}
dir="$root/capacity"
[[ "$deadline" =~ ^[0-9]+$ && -s "$dir/data/summary.json" ]]
export TUL_CAPACITY_SAVE_SECONDS=${TUL_CAPACITY_SAVE_SECONDS:-240}
check_time() {
    [[ ! -e "$root/STOP" && ! -e "$root/PAUSE" && ! -e "$dir/PAUSE" && ! -e "$dir/STOP" ]]
    ((deadline-$(date +%s)>TUL_CAPACITY_SAVE_SECONDS+30))
}
# Resolve using the latest committed digest for this arm, even if
# a later attempt was interrupted before its first checkpoint.
latest() {
    /usr/bin/python -B - "$dir" "$1" "$2" <<'PY'
from pathlib import Path
import json,sys
root,key,width=sys.argv[1:]
done=[]
sealed=[]
for d in sorted(Path(root).glob(f"{key}-{width}-*/")):
    report=d/'summary.json'
    if report.is_file() and json.loads(report.read_text())['complete']:
        done.append(str(d))
    for meta in d.glob('step*.digest.json'):
        ck=meta.with_suffix('').with_suffix('.pt')
        if not ck.is_file():
            raise FileNotFoundError(ck)
        sealed.append((json.loads(meta.read_text())['step'], (d/'witness.digest.json').is_file(),str(ck)))
if done:
    print('done',done[-1])
elif sealed:
    print('resume',max(sealed)[-1])
else:
    print('new null')
PY
}
runs=()
for key in flat14 twice_learned; do
    for width in 1024 4096; do
        check_time
        result=$(latest "$key" "$width")
        read -r state path <<< "$result"
        if [[ "$state" != done ]]; then
            echo "Starting $key $width $state $(date -Is)"
            bash lab/tul_capacity/window.sh "$key" "$deadline" "$dir/data" "$width" "$path"
            result=$(latest "$key" "$width")
            read -r state path <<< "$result"
            if [[ "$state" != done ]]; then
                echo "No completed trial for $key at $width" >&2
                exit 76
            fi
        fi
        runs+=("$path")
    done
done
report="$dir/training-$(date +%s%N).json"
taskset -c 0 nice -n 15 "$py" -Bu -m lab.tul_capacity.compare --out "$report" "${runs[@]}"
echo "Training report $report"
for run in "${runs[@]}"; do
    entry=$(basename "$run")
    key=${entry%%-*}
    rest=${entry#*-}
    width=${rest%%-*}
    for prefix in 768 3840; do
        if [[ "$prefix" = 3840 && "$width" = 1024 ]]; then continue; fi
        check_time
        bash lab/tul_latency/window.sh capacity "$deadline" "$key" "$width" "$prefix" "$run"
    done
done
echo "Capacity panel complete $(date -Is)"
