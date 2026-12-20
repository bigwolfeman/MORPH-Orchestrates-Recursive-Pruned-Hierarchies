#!/usr/bin/env bash
# Handoff after a successful reset evaluation. A hard service deadline
# surrounds the queue. All GPU workers also take the same exclusive lock.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
parent=${1:?supply the active reset supervisor}
attempt=${2:?supply the current reset attempt}
deadline=${3:?absolute Unix deadline}
root=${TUL_AM_RUNS:?supply the fast window output path}
study="$PWD/ignored/experiment-artifacts/2026-12-18-tul-two-learned-stages"
[[ "$parent" =~ ^tul-am-follow-[0-9]+$ && "$deadline" =~ ^[0-9]+$ ]]
[[ "$attempt" == "$root"/reset/* && -f "$root/capacity/data/summary.json" ]]
can_start() {
    if [[ -e "$root/STOP" || -e "$root/PAUSE" || -e "$study/STOP" || -e "$study/PAUSE" ]]; then
        echo "Operator stop or pause detected"
        exit 76
    fi
    if (( $(date +%s) + $1 >= deadline )); then
        echo "End of window at $(date -Is)"
        exit 0
    fi
}
while systemctl --user is-active --quiet "$parent.service"; do
    can_start 180
    sleep 15
done
can_start 600
test -s "$attempt/summary.json"
grep -q '"complete": true' "$attempt/summary.json"
grep -q '"complete": true' "$attempt"/eval-step15000-*/summary.json
echo "Starting capacity $(date -Is)"
bash lab/tul_capacity/panel.sh "$deadline"
can_start 600
echo "Starting controls $(date -Is)"
bash lab/tul_stages/controls.sh "$deadline"
can_start 600
# Use an actual completed control pair, never a partial checkpoint.
control=$(/usr/bin/python -B - "$root/controls" <<'PY'
from pathlib import Path
import json,sys
for path in sorted(Path(sys.argv[1]).glob("controls-det-*/summary.json"),reverse=True):
    x=json.loads(path.read_text())
    if x["complete"] and x["step"]==12000:
        print(x["checkpoint"])
        break
else:
    raise RuntimeError("missing completed 12k controls")
PY
)
echo "Starting matched 12k timing $(date -Is)"
bash lab/tul_latency/window.sh parents "$deadline" "$control"
can_start 900
echo "Starting readout $(date -Is)"
bash lab/tul_readout/window.sh "$deadline" "$root/readout"
