# Thought map toy, round 4: the token's own key is one operand

Status: supported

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

## Results (2026-11-23, 6 runs, 3070)

Artifacts: `lab/experiments/results/2026-11-23-thought-map-toy-own-key/`. Accuracy on written-register questions
at 5 passes, 8 / 16 / 32 clauses.

| Arm | seed 0 | seed 1 | seed 2 | free questions (range) |
|---|---|---|---|---|
| control: two heads with offset score (round 3) | 0.661 / 0.518 / 0.454 | 0.999 / 0.984 / 0.931 | 0.755 / 0.628 / 0.497 | 0.71 to 1.00 |
| level to reach: given positions, every-token writes (round 3) | 1.000 / 0.998 / 0.974 | 1.000 / 0.999 / 0.985 | 1.000 / 0.997 / 0.978 | 0.999 to 1.000 |
| own source, one fetch, offset score | 1.000 / 0.996 / 0.965 | 1.000 / 0.989 / 0.933 | 1.000 / 0.998 / 0.973 | 0.991 to 1.000 |
| own source, one fetch | 1.000 / 0.995 / 0.965 | 0.807 / 0.691 / 0.558 | 1.000 / 0.998 / 0.964 | 0.89 to 1.00 |

Gates. Finite loss: pass. Free-question gate: pass (0.99+) for all three offset-score seeds and for seeds 0 and 2
of the plain arm; seed 1 of the plain arm fails it (0.89 to 0.95).

Readings.
- Offset-score arm: fetch mass on the X token at the Y token 0.98 to 0.99 on all seeds; gate 0.93 to 0.96 at
  Y tokens against 0.11 to 0.35 on other tokens; key overlap 0.09 to 0.10; the offset score has its top value at
  offset 2 on all seeds (1.72, 1.63, 0.94). 8 clauses read 0.98 to 1.00 by step 3,000 to 5,000 (the given
  positions arm: step 1,000 to 4,000).
- Plain arm: seeds 0 and 2 find the same answer (fetch mass 0.997 to 0.999). Seed 1 puts 0.0 of its mass on
  the X token, reads 0.807 on 8 clauses and still rises at the end: it found another, worse route.
- Caveat: the offset scores have no weight decay here and 0.01 in the round 3 control. The plain arm has no
  offset score at all and is itself far above the two-head arms, so this cannot carry the result.

## Verdict

Main prediction: **supported**. "Own source, one fetch, offset score" is above the middle seed of the two-head
offset-score arm on every program length in 3 of 3 seeds.

Other predictions. The plain arm is above the round 2 learned-fetch control, seed against seed, on every length
in 3 of 3 seeds: supported. The 8-clause seed spread of the offset-score arm is 0.000 against 0.338: supported.

## Updated hypothesis

The seed lottery was the tie between two fetched operands. With the token's own key as one operand the answer
loss alone learns where to write (a gate on every token), what to fetch (one head), and the keys, and it
reaches the level of the arm that is told the positions. The offset score makes it 3 of 3 seeds; without it 2
of 3 in 15,000 steps.

Design for the testbed thought-map arm: one shared key projection; every token writes with its own key as the
source key and one fetched key as the write key (one span-local causal fetch head with a learned offset
score); a learned gate on every token; the read key from the same projection; key size at least 4 times the
number of live items.

Open, and not answered by a toy: web text has no "X TAKES Y" form. There the same write says "this token now
stands for what that earlier token stood for", a learned link in key space. If that helps web text is a 5090
question.
