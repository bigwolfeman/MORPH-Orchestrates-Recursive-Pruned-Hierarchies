# Forecast and paired routing experiments

Run `bash lab/tul_forecast/smoke.sh` from the MORPH checkout on the
local 5090. The launcher uses the pinned Parcae checkout, the mixed
stream and the read-only 12k parent in [smoke.yaml](smoke.yaml).
It takes the shared GPU lock, creates a fresh output directory,
limits PyTorch memory and writes offline W&B records. It has no
resume or long-training mode. See the [functional checks](../../docs/experiments/successes/2026-12-19-tul-forecast-smoke.md)
and [training plan](../../docs/experiments/planned/2026-12-19-tul-forecast-training.md).

The decoder predicts a word, commits it, then decides what changes
before the next prediction. [forecast.py](forecast.py) implements
the live cache. The first eight words seed two full records. Later
prompt words go through the same recurrence as emitted words.

- Forecast-Aware TUL feeds the predicting state to the upper gate.
  Encoder Gate replaces that state with the mean local context.
- Commitment Residual TUL adds the observed minus expected embedding
  through a learned projection at a cheap correction. Hidden Correction
  uses the predicting state there instead.
- Persistent Forecast TUL changes the incoming decoder condition at
  a full revision. Subsequent corrections use this modified base until
  another full revision. The six cyclic passes remain intact.
- [paired.py](paired.py) changes the gradient estimator for learned
  boundaries. Both modes see two independent routes per source. Only
  future costs contribute. The other-row baseline excludes both
  copies of the current row. Inference uses the ordinary stage cache.

For forecast training, the detached cache pass records inputs and
actions on each actual prefix. The packed pass recomputes action
probabilities and trains the adapters, decoder, encoders and core.
Replaying individual rows is expensive. This implementation is a
reference for checking a batched trainer. [checks.py](checks.py)
also compares the packed gate probabilities with live probabilities,
mutates the suffix and tests the first affected prediction.

## Bounded training windows

The [registered comparisons](../../docs/experiments/planned/2026-12-19-tul-forecast-training.md)
reuse the 12k parent weights, optimizer moments and absolute schedule.
Use an absolute Unix deadline. The trainer starts a fresh attempt
directory, holding the shared GPU lock through the first cold replay.
These are separate commands. Set `deadline` and, for evaluation or
resume, `checkpoint` to the chosen sealed file.

```bash
bash lab/tul_forecast/credit.sh "$deadline"
bash lab/tul_forecast/credit.sh "$deadline" "$checkpoint"
bash lab/tul_forecast/window.sh evaluate "$deadline" "$checkpoint"
bash lab/tul_forecast/window.sh gate "$deadline"
bash lab/tul_forecast/window.sh gate "$deadline" "$checkpoint"
```

The training roots on the secondary NVMe are
`/mnt/old-home/morph-scratch/tul-credit-2026-12-19` and
`/mnt/old-home/morph-scratch/tul-gate-2026-12-19`. Use a new deadline
for each window. Allow time for compilation and the cold replay.
The timer starts a graceful save 75 seconds before the deadline and
enforces a hard cutoff independently. An interrupted write has no
digest. Use a sealed pair with its original replay and parity evidence.
Keep the original attempt directories at their recorded paths.
A `PAUSE` file in the respective root requests a checkpoint at the next
safe step. Move that file aside before a deliberate resume.

[credit.py](credit.py) runs both estimators on the same eight rows
and two tapes per row. The internal key `other_document` excludes
both routes of the current row. Adjacent web rows can share a source
document. A step scores 6,096 distinct web targets per arm twice.
`pair_tps` includes padding, both arms and both routes. Use
`web_targets` for exposure. The [evaluator](eval_credit.py) scores
one route per held-out window and tests the exchanged lower boundaries
for each arm. It records a partial flag for any checkpoint before 15k.

[gate.py](gate.py) adds the gate projection to Learned Revision.
[inherit.py](inherit.py) keeps the parent optimizer history, including
the stacked moments for matrices of equal shape. [batched.py](batched.py)
recomputes the entire route until the decisions agree with those used
to produce their forecasts. Each iteration preserves the same draws.
An earlier close can only affect later choices. Stop with an error
if a nonterminal route repeats or the causal horizon is exhausted.
Run the detached teacher eagerly in fp32. Recompute the gate in fp32
and require every sampled action to agree before the bf16 training
pass through the core and mouth. Encoder Gate
gets the local means directly. Record all extra passes in training.
The fp32 cache comparison runs on real web and synthetic rows before
the first update. A gate checkpoint has a different signature from a
paired-credit checkpoint. The credit evaluator accepts credit pairs only.

## Bounded bf16 and local corrections

Use the shared [window trainer](window_train.py) for new comparisons.
The original `gate` command remains available for the independent
fp32 continuation. The `fast` command starts from the original parent
or a bounded gate checkpoint. Keep the two checkpoint types separate.

```bash
bash lab/tul_forecast/window.sh fast "$deadline"
bash lab/tul_forecast/window.sh eval_gate "$deadline" "$gate_checkpoint"
bash lab/tul_forecast/window.sh local "$deadline"
bash lab/tul_forecast/window.sh eval_local "$deadline" "$local_checkpoint"
```

For a restart append the matching checkpoint path to the training
command. Outputs are under `/mnt/old-home/morph-scratch/` in
`tul-fast-2026-12-19` or `tul-local-2026-12-19`. Evaluation writes
a new directory next to its sealed input. Never choose a checkpoint
based on observed quality.

[Bounded replay](bounded.py) uses the current action tape for at most
four forecast iterations. When the fourth still changes a decision,
a fifth pass measures the disagreement on the fourth route. It has
no vote in that route. All passes count as work. The worker stops
if the residual exceeds 1% of eligible decisions in a batch.
The [numerical comparison](../../docs/experiments/successes/2026-12-19-tul-bf16-replay.md)
compares against fp32 directly on four batches. Subsequent training
logs the residual only. [Gate evaluation](eval_gate.py) uses the same
strict fp32 teacher for both arms.

[Local corrections](local.py) freeze routing, including the shared
embedding. The three models compare the exact embedding residual,
the predicting hidden state and the encoder mean. Corrections stop
at each full reset. Each training batch checks lower and upper masks
against its partners. The [local evaluator](eval_local.py) checks
the frozen weights against the parent before scoring.

## Table and encoder freezing, then reset feedback

The [four freeze settings](../../docs/experiments/successes/2026-12-20-tul-what-to-freeze.md)
all use the Encoder Correction input. Trainable groups differ, so
compare model tensors at initialization and check active optimizer
membership per arm. The [reset pair](reset_job.py) uses the same
frozen boundaries. Only the incoming gain changes. Run the two
comparisons separately under the GPU lock.

```bash
bash lab/tul_forecast/window.sh factorial "$deadline"
bash lab/tul_forecast/window.sh eval_factorial "$deadline" "$factorial_checkpoint"
bash lab/tul_forecast/window.sh reset "$deadline"
bash lab/tul_forecast/window.sh eval_reset "$deadline" "$reset_checkpoint"
```

Both training modes accept a sealed checkpoint as a third argument.
The default output root is `ignored/experiment-artifacts/2026-12-20-tul`
on BigAssDrive. Set `TUL_AM_RUNS` to change it. Set
`TUL_SAVE_SECONDS=300` for large checkpoints on this drive.
[follow.sh](follow.sh) can watch a running factorial systemd unit
and run its evaluation, the reset pair and reset evaluation in order.
It requires the unit name without suffix, the exact final checkpoint
path and the Unix deadline as arguments. Supply `TUL_AM_RUNS` and
run under a separate service with the same absolute cutoff. Any
failed evaluation or missing checkpoint blocks the following job.
