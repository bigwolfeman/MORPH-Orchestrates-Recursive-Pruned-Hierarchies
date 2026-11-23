# Thought map toy, round 3: why is the learned fetch slow?

Status: supported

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

## Results (2026-11-23, 11 runs, 3070)

Artifacts: `lab/experiments/results/2026-11-23-thought-map-toy-fetch-split/`. Accuracy on written-register
questions at 5 passes, 8 / 16 / 32 clauses. Three standard errors of a difference are about 0.047.

| Arm | seed 0 | seed 1 | seed 2 | free questions (range) |
|---|---|---|---|---|
| control: learned fetch, round 2 (15,000 steps) | 0.512 / 0.429 / 0.413 | 0.580 / 0.468 / 0.409 | 0.582 / 0.466 / 0.412 | 0.59 to 0.92 |
| given positions, every-token writes | 1.000 / 0.998 / 0.974 | 1.000 / 0.999 / 0.985 | 1.000 / 0.997 / 0.978 | 0.999 to 1.000 |
| learned positions, clause-end writes | 0.631 / 0.544 / 0.484 | 0.570 / 0.480 / 0.448 | 0.297 / 0.263 / 0.284 | 0.63 to 0.94 |
| learned fetch with offset score | 0.661 / 0.518 / 0.454 | 0.999 / 0.984 / 0.931 | 0.755 / 0.628 / 0.497 | 0.71 to 1.00 |
| learned fetch, long, at 15,000 steps | 0.527 / 0.427 / 0.419 | 0.116 / 0.117 / 0.128 | | |
| learned fetch, long, at 45,000 steps | 0.733 / 0.570 / 0.486 | 0.174 / 0.185 / 0.169 | | 0.73 to 0.89 |

Gates. Finite loss: pass. Free-question gate (1.0): pass for "given positions, every-token writes" and for
seed 1 of the offset-score arm; fail for every other run.

Readings.
- "Given positions, every-token writes" is at the fixed-fetch level of round 2 on all seeds (gate 0.94 to 0.96 on
  program clause-final tokens, 0.10 to 0.13 on all other tokens). A gate on every token is free.
- "Learned positions, clause-end writes" is at the learned-fetch level or below. The position search is the
  whole of the cost.
- Offset score: one seed is close to the full map (0.999 / 0.984 / 0.931), two seeds are at 0.66 to 0.76 on 8
  clauses and all three still rise slowly. The learned scores are not a clean answer. Seed 0 has its head-1 peak
  at offset 3 and its head-2 peak at offset 1 (the operand offsets) but only 0.15 and 0.25 of the attention
  mass on the operand tokens. Seed 1, the good seed, has flat scores and 0.62 and 0.54 of the mass on the
  operand tokens: it found the operands by content. Seed 2 has 0.0004 of head-1 mass on the X token and still
  reads 0.755, so there is more than one way to fetch a register's key (a later token's state also carries it).
- Long runs: seed 0 climbs to 0.733 at 45,000 steps and flattens there. Seed 1 stays at chance for 25,000 steps
  under the longer schedule and ends at 0.17. More steps do not make the arm sound.

## Verdict

Main prediction: **supported** by the stated rule (above the control on every length in 2 of 3 seeds; seed 0
misses on 32 clauses by 0.041 against a 0.047 line). The effect is real but the arm is not reliable: one seed
of three reaches the full map.

Other predictions. "Given positions, every-token writes" above "learned positions, clause-end writes" on every
length, 3 of 3 seeds: supported. "Learned fetch, long" above its own 15,000-step level on every length, 2 of 2
seeds: supported, but one seed is still near chance.

## Updated hypothesis

The split is clean. Writing on every token costs nothing. Finding the two operands costs everything, and it is
a seed lottery with two soft fetch heads, with or without the offset score, with or without more steps. The
start problem named in the plan is still the best account: both heads start even, so write key = source key and
the write is zero. The offset score gives a direct path but does not remove the symmetry.

Next (round 4): remove the symmetry in the design. A token's OWN key is one operand, and ONE fetch head finds
the other. The write is then non-zero from step 0 and the search is one head, not two. This is also the form
nearest to the pointer tables that already work on the testbed (a token links to one earlier token).
