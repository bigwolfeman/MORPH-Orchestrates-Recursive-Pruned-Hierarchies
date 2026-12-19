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
root="$PWD/ignored/experiment-artifacts/2026-12-19-tul-forecast-smoke"
mkdir -p "$root"
out=$(mktemp -d "$root/$(date +%Y%m%d-%H%M%S)-XXXXXXXX")
echo "$out"
exec > >(tee "$out/console.log") 2>&1
exec flock -n "$HOME/morph-scratch/gpu.lock" taskset -c 0 nice -n 15 \
    "$py" -Bu -m lab.tul_forecast.smoke "out=$out"
