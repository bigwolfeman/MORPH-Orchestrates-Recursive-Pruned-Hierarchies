# Thought map toy, round 4: the token's own key is one operand

Status: planned

## Question

Round 3 (`successes/2026-11-23-thought-map-toy-fetch-split.md`): a write gate on every token is free, and the
search for the two operands with two soft fetch heads is a seed lottery (one seed of three near the full map
with the offset score; none without it). Does the lottery end when the token's own key is one operand and one
fetch head finds the other?

## Hypothesis

With two fetch heads both operands start as the same even blend, so the write `b (s - a) a^T` starts at zero
and a seed must break the symmetry by chance. If the source key is the token's own key, s = K(x_t), and one
fetch head makes the write key a, the two differ from step 0, the gradient to the fetch head is first order,
and the search space is one head. In the register clause `X TAKES Y ,` the Y token is then the writer: its own
key is the source and the fetch must find X, two tokens back.

## Arms (code `lab/thought_map_toy/`, one shared key, key size 32, every token can write, learned gate)

- own source, one fetch: s_t = K(x_t); a_t = one block-local causal attention head over K(x_j), j < t (the
  token itself is not allowed, so a and s are different tokens).
- own source, one fetch, offset score: the same plus one learned score for each offset t - j (start value 0).
- Controls (already run, same config): "learned fetch with offset score" of round 3 (two heads), and "given
  positions, every-token writes" of round 3 (the level to reach).

## Predictions

Measure as rounds 2 and 3: accuracy on written-register questions at 5 passes, 8 / 16 / 32 clauses, 2,000
documents each. "Above" means above by more than three binomial standard errors of the difference.

Main prediction: "own source, one fetch, offset score" is above the MIDDLE seed of the round 3 two-head
offset-score arm (0.755 / 0.628 / 0.497) on every program length, in at least 2 of 3 seeds. Supported if so on
all three lengths. Not supported if on none. Can't tell if on some.

Other predictions:
- "Own source, one fetch" (no offset score) is above the round 2 learned-fetch control, seed against seed, on
  every program length in at least 2 of 3 seeds.
- The seed spread of "own source, one fetch, offset score" on 8 clauses is smaller than the spread of the round
  3 two-head offset-score arm (0.661 to 0.999).

Readings with no prediction: how many seeds pass the free-question gate; the fetch mass on the X token at the Y
token; the write gate at Y tokens against other tokens; the learned offset scores; key overlap.

Gates: finite loss; the free-question gate is reported for each arm.

If supported, we do: the testbed thought-map arm becomes "own key as source, one fetch head with an offset
score, one shared key, read key from the same projection", and that arm is built and CPU-tested for the 5090.
If not supported, we do: the soft fetch is the fault, not the symmetry; the next toy arm makes the fetch sharp
(a learned temperature, then a hard pick) before any testbed work.

## Method

- Host: the 3070, 2 lanes. Config defaults of round 2. 15,000 steps, eval every 1,000, 3 seeds for each arm.
- Scope: a toy. It says what the answer loss CAN learn here. It says nothing on web text.
