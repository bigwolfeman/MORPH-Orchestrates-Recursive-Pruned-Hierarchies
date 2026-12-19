# Two learned stages, local 5090

The [plan](../../docs/experiments/planned/2026-12-18-tul-two-learned-stages.md)
defines the measurements and decisions. This launcher owns the first
training window. It stops after the step 12,000 quality evaluation of
Twice Learned TUL and Learned Revision TUL. Flat14 runs first and has
its own 12,000-step gate. Timing, 4K context, control arms and readout
experiments have separate budgets. No automatic job advances into them.

## Operate the window

Run these commands at the MORPH root. The systemd user service keeps
running when the shell closes. It is transient and does not automatically
restart after a reboot. The next invocation finds the latest sealed step
on BigAssDrive.

| Command | Effect |
|---|---|
| `bash lab/tul_stages/window.sh status` | Read the most recent updates, held-out scores and checkpoint markers. |
| `bash lab/tul_stages/window.sh pause` | Request a save at the next update. During evaluation this can wait until scoring ends. |
| `bash lab/tul_stages/window.sh stop` | Emergency stop. The supervisor terminates its own worker without waiting for another save. |
| `bash lab/tul_stages/window.sh resume` | After the supervisor exits, archive stop markers and resume the first incomplete group. |
| `bash lab/tul_stages/window.sh start` | Launch the first window with a sealed dataset. Leave existing stop markers in place. |

The user service is `tul-stages-window1`. The initial Flat14 dispatcher
started separately as `tul-stages-flat-c`. The window supervisor waits
for its exclusive dispatch lock, then requires its completion record.
Subsequent invocations use the same dispatcher for both groups. Use
the stop marker to stop both. Check the actual worker log if a service
exits unexpectedly. A quiet GPU alone cannot identify a stopped run.

## Evidence and recovery

Local artifacts live under
`ignored/experiment-artifacts/2026-12-18-tul-two-learned-stages/`.
From December 19 the attempt directories in this index link to
`/mnt/old-home/morph-scratch/tul-stages-2026-12-18/` on the secondary
NVMe. Earlier attempts and the shared input stream remain on
BigAssDrive. Keep both volumes mounted for resume. The launcher
checks the destination before creating a new attempt. To change the
destination for future attempts, set `TUL_ATTEMPTS` to an existing
writable directory. This never moves an earlier checkpoint.

The stream preparation job uses `stream.yaml` and `stream.py`. The
trainer rejects altered arrays. Keep `mixed/` intact. The shared input
cursor identifies the next batch for both arms. The 48k optimizer
schedule spans all windows. `until` sets a stopping point only.

Each attempt has a unique directory. The existing `guard/` directory
holds worker logs, process metadata, monitor signals and exit status.
Only the earlier attempts have host samples. Wolfe controls pauses and
stops. The supervisor does not poll CPU load, other processes or GPU
power, and the training step has no artificial sleep. The GPU lock,
disk-space check and single CPU affinity remain in effect. A model
failure stops dispatch. The system Python runs the supervisor. The PyTorch
virtual environment runs the model with Hydra and offline W&B.

A checkpoint consists of `stepN.pt` and `stepN.digest.json`. A partial
write has no sealed digest and cannot become the resume cursor.
Restoration checks the digest, source fingerprint, stream identity,
optimizer state, earlier score archives and step. A mismatch stops
training. Never rename a partial write to a checkpoint.

Exit 75 after the reference update is deliberate. A fresh worker
replays step 33 from step 32. `replay.json` records the two measured
updates and state comparison. Count step 33 once. Exit 76 indicates
a clean operator pause. A successful worker needs exit zero and a
matching summary. A final summary links to earlier evaluation
directories, including those produced before any restarts. Validate
the completed model and all panel hashes with
`/usr/bin/python -m lab.tul_stages.status --verify flat` or
`/usr/bin/python -m lab.tul_stages.status --verify primary`.

The launcher uses deterministic operations and `-det-` attempt names.
It ignores the first series, which failed its step-33 replay. The
restart check hashes all parameters and optimizer tensors before the
update. It compares metrics and sampled state after the update.

Use `model.py` for the boundary policy, `ragged.py` for the variable
decoder, and `cache.py` for incremental inference. The CPU contract
tests in `test_model.py` and `check_cache.py` use the pinned mixed
parent. They do not establish trained GPU latency or bf16 parity.
