#!/usr/bin/env bash
# Start the next phase only after the preceding worker exited and sealed its outputs.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
parent=${1:?pass the running factorial systemd service}
checkpoint=$(realpath -m "${2:?pass the exact expected step15000.pt}")
deadline=${3:?pass the absolute GPU deadline}
root=${TUL_AM_RUNS:?pass the experiment output root}
window=lab/tul_forecast/window.sh
[[ "$parent" =~ ^tul-am-factorial-[0-9]+$ && "$deadline" =~ ^[0-9]+$ ]]
[[ "$checkpoint" = "$root"/factorial/*/step15000.pt ]]
check_window() {
    [[ ! -e "$root/PAUSE" && ! -e "$root/STOP" ]]
    (( deadline - $(date +%s) > "$1" ))
}
while systemctl --user is-active --quiet "$parent.service"; do
    check_window 60
    sleep 10
done
check_window 600
[[ -s "$checkpoint" && -s "${checkpoint%.pt}.digest.json" ]]
grep -q '"complete": true' "$(dirname "$checkpoint")/summary.json"
echo "Scoring factorial $(date -Is)"
bash "$window" eval_factorial "$deadline" "$checkpoint"
check_window 900
echo "Starting reset $(date -Is)"
log="$root/reset-launch-$(date +%s%N).log"
bash "$window" reset "$deadline" | tee "$log"
attempt=$(grep -F "$root/reset/" "$log" |grep -E '^/.*/[0-9]{8}-[0-9]{6}-[[:alnum:]]+$' |tail -1)
[[ -s "$attempt/summary.json" ]]
if grep -q '"complete": true' "$attempt/summary.json"; then
    check_window 600
    echo "Scoring reset $(date -Is)"
    bash "$window" eval_reset "$deadline" "$attempt/step15000.pt"
else
    echo "Reset training paused. Keep $attempt/summary.json"
fi
echo "Follow-up finished $(date -Is)"
