# Thought map toy, round 8: is the dense-loss failure dilution?

Status: planned

## Question

Round 7 (running, `planned/2026-11-24-thought-map-toy-dense-objective.md`), first six runs: "running key, key
spread term, eight questions" learns the full map in 3 of 3 seeds (1.000 / 0.99 to 1.00 / 0.94 to 0.98), and
the same arm with a loss on every token is at chance in 3 of 3 seeds, with the map heads' share of the mixture
at 0.00 and the plain head's at 1.00. With the dense loss the 8 answers are about 5 % of the loss positions.
Is that dilution the cause (Wolfe's guess, 2026-11-24), or does the mixture gate learn "use the plain head" from
the other positions?

## Hypothesis

Dilution: the map's gradient comes only from the answer positions, and one mean over all positions makes it
about 20 times smaller than in the arm that works, while the other terms keep their size. If the answers are
given half of the loss again, the map starts as it does without the dense loss.

## Arms (round 7 code plus `loss.answer_share`, 3 seeds, 15,000 steps, key spread term lambda 1.0)

- answers half of the loss: eight questions, vocabulary head, dense loss, and
  `loss = 0.5 * mean CE of the 8 answers + 0.5 * mean CE of the other positions`.
  Base arms: running key with one decay; softmax read fetch.
- Controls (round 7, same code and seeds): the same arms with one mean over all positions, and with the answer
  loss only.

## Predictions

Measure and "above" as in round 7 (pairs from 2,000 documents for each length; three standard errors of the
difference with the count 2,000). Anchors: chance 0.125; the round 4 level.

Main prediction: "running key, answers half of the loss" is above its round 7 twin with one mean over all
positions (three seeds at chance: 0.116 to 0.128), middle seed against middle seed, on every program length.
Supported if so on all three lengths. Not supported if on none. Can't tell if on some.

Other prediction: "softmax read fetch, answers half of the loss" is above its round 7 twin with one mean in the
same sense (that twin is still running when this plan is filed; no number of it is known).

Readings with no prediction: how many seeds reach the round 4 level against the answers-only twin; the mixture
shares at the answer positions; the write gate, state gate and name shares; accuracy on the free questions.

Gates: finite loss; `answer_share` unset gives the round 7 loss (test).

If supported, we do: dilution is the cause. On the testbed the map's gradient needs its own weight or its own
target (the slot target), since there the map-dependent tokens are a far smaller share than 5 %.
If not supported, we do: the mixture is the cause; the next toy arm takes the map's read out of the output
mixture (the read enters the state that predicts, or has its own target).

## Method

- Host: the 5090 through the queue after the round 7 grid, 6 runs, from the scratch copy
  `/home/wolfe/morph-scratch/toy8` (the round 7 grid still runs from the repo folder); the code is committed
  when that grid ends.
- Scope: a toy.
