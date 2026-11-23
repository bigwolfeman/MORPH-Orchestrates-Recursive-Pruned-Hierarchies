# Thought map toy, round 3: why is the learned fetch slow?

Status: planned

## Question

Round 2 (`successes/2026-11-23-thought-map-toy-shared-keys.md`): with one shared key and the two operand
positions GIVEN, the thought map is learned in 1,000 steps (1.000 / 0.996 / 0.975). With the positions LEARNED
and a write on EVERY token, the arm is at 0.51-0.58 / 0.43-0.47 / 0.41 after 15,000 steps. Web text gives no
clause positions. Which of the two changes costs the level, and does a cheap, general start signal repair it?

## Hypothesis

The cost is the search for the operand positions, not the write on every token. Reason: at the start both fetch
heads attend evenly, so write key = source key, the write `b (s - a) a^T` is zero, and the only way out is
through the product of two small attention projections (a second-order start). The write gate has a direct
(first-order) path and round 2 showed it opens alone. A learned score for each relative offset gives the fetch
the same kind of direct path. It is a general prior ("near tokens first"), not the operand positions.

## Arms (code `lab/thought_map_toy/`, all with one shared key, key size 32)

- learned positions, clause-end writes: the two fetch heads of round 2, but only the 8 clause-final tokens of a
  block write.
- given positions, every-token writes: every token t writes with write key K(x[t-3]) and source key K(x[t-1]);
  the gate must learn which tokens are clause ends (tokens 0 to 2 of a block cannot write).
- learned fetch with offset score: the round 2 "shared key, learned fetch" arm plus one learned score for each
  (head, offset t - j), start value 0, added to the fetch attention scores.
- learned fetch, long: the round 2 "shared key, learned fetch" arm, 45,000 steps.
- Control: the round 2 "shared key, learned fetch" runs (same code path, same config, 3 seeds, 15,000 steps).

## Predictions

Measure and anchors as round 2: held-out accuracy on written-register questions at 5 passes, 8 / 16 / 32
clauses, 2,000 documents each. "Above" means above by more than three binomial standard errors of the
difference, in at least 2 of 3 seeds (seed against the same seed).

Main prediction: "learned fetch with offset score" is above the round 2 "shared key, learned fetch" control on
every program length. Supported if above on all three. Not supported if above on none. Can't tell if on some.

Other predictions:
- "Given positions, every-token writes" is above "learned positions, clause-end writes" on every program length.
- "Learned fetch, long" at 45,000 steps is above its own level at 15,000 steps on every program length.

Readings with no prediction: the free-question level of every arm; write gate on program clause-final tokens
against other tokens; key overlap; the learned offset scores (do heads 1 and 2 put their mass on offsets 3 and
1?); the fetch attention mass on the two operand tokens at clause-final tokens.

Gates: finite loss; the free-question gate (1.0) is reported for each arm, as in round 2.

If supported, we do: the testbed thought-map arm gets one shared key, two fetch heads with an offset score, and
a read key from the same projection. If not supported, we do: read the split. If "given positions, every-token
writes" is at the fixed-fetch level, the fetch needs a stronger start (larger start values, a sharper score);
if it is not, the write on every token is the fault and the testbed writes once per span position class.

## Method

- Host: the 3070, at most 2 lanes. Config defaults of round 2 (d = 128, key size 32, batch 256, passes 1 to 5,
  free share 0.25, AdamW, eval every 1,000). 15,000 steps and 3 seeds for the three new arms; 45,000 steps and
  2 seeds for "learned fetch, long". Every value is in the Hydra config and in `results.json`.
- Scope: a toy. It says what the answer loss CAN learn here. It says nothing on web text.
