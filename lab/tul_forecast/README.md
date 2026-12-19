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
  future costs contribute. The other-document baseline excludes both
  copies of the current source. Inference uses the ordinary stage cache.

For forecast training, the detached cache pass records inputs and
actions on each actual prefix. The packed pass recomputes action
probabilities and trains the adapters, decoder, encoders and core.
Replaying individual rows is expensive. This implementation is a
reference for checking a batched trainer. [checks.py](checks.py)
also compares the packed gate probabilities with live probabilities,
mutates the suffix and tests the first affected prediction.
