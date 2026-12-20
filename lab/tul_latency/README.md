# Live TUL graph timing

The [two-stage comparison](../../docs/experiments/planned/2026-12-18-tul-two-learned-stages.md)
and [capacity trial](../../docs/experiments/successes/2026-12-18-tul-4k-context.md)
pay for live decisions, sampling and final writes. This code times
those operations after prefill. A request also records time to first
word and total wall time. The TUL prefill uses the stage cache in
eager mode. Flat14 uses a captured request. Report that distinction
when comparing total times.

[StageGraph](stage_graph.py) captures separate steps and dispatches
them using current decisions. The prompt census bounds dimensions
using the input prompts and their prefix draws. The bank covers the
reachable continuation lengths. It cannot see the answer, the
sampled continuation or a future decision. The 128-output stage path
reserves space for 256 outputs and shares captures with that path.
Time after prefill includes gaps while the host reads decisions.
Report setup separately. The underlying graph executable also uses
driver memory outside PyTorch statistics.

Use a Unix deadline. The [launcher](window.sh) takes the GPU lock,
pins one CPU, logs offline W&B and stores private outputs under
`TUL_AM_RUNS/timing`. Pass the four capacity trial directories to
the capacity comparator. The [panel launcher](../tul_capacity/panel.sh)
handles the training, cold restart, comparison and isolated timings.

```bash
bash lab/tul_latency/window.sh parents "$deadline" "$controls_checkpoint"
bash lab/tul_capacity/panel.sh "$deadline"
bash lab/tul_latency/window.sh capacity "$deadline" twice_learned 4096 3840 "$trial_dir"
```

Omitting the control path times just the earlier three models and
labels the timing provisional. Each completed panel must reproduce
all eager samples and action histories. A stop or pause flag in the
output root interrupts a run. The summary excludes a whole matched
round for a prompt if any member overlaps a detected resume within
one second. Fewer than eight usable prompts triggers one new
attempt. An incomplete panel cannot support a speed comparison.
