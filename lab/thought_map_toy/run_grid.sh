#!/usr/bin/env bash
# Run Hydra override lines one after another on one GPU; skip finished runs (runs/<slug>/results.json exists).
# usage: PY=/path/to/python ./run_grid.sh [grid.txt]      one override string per line, '#' comments allowed
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
GRID=${1:-grid.txt}
while IFS= read -r line; do
  line="${line%%#*}"
  [ -z "${line// /}" ] && continue
  slug=$(echo "$line" | tr -c 'A-Za-z0-9._=\n-' '_' | tr -s '_')
  if [ -f "runs/$slug/results.json" ]; then echo "skip  $slug"; continue; fi
  echo "run   $slug"
  # shellcheck disable=SC2086
  $PY toy_train.py $line "hydra.run.dir=runs/$slug" || echo "FAILED $slug"
done < "$GRID"
