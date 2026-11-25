# Thought map toy, round 9: the map read as slot cells, and one softmax in place of the mixture

Status: not supported

## Question

Rounds 7 and 8: the map starts with eight answers for each document and dies when every token has a loss. The
loss weight repairs the mixture and not the write side. Lean (`lab/theory/energy_tul/store_designs/MAP-STARTUP.md`,
`grad_gate_one`, `grad_mix`, `resp_tendsto_zero`): in a mixture of a map head and a plain head, every gradient
that builds the map carries the map's share of p(answer), which goes to 0 with the mixture weight, and the
mixture weight grows only if the read key alone already beats the plain head. Lean item 2
(`single_key_collision`, `all_reads_determine`): one read with one fixed key cannot give a slot the block map;
R reads with R keys can. Does the map survive the loss on every token if (a) the heads add their scores in one
softmax, so no mixture weight stands in front of the map, and (b) the map is read into R slot cells with
learned queries and each token selects among the cells?

## Hypothesis

The mixture is the place where the other tokens vote the map out. With summed scores the map's gradient has no
mixture factor. Slot cells give the read keys that do not depend on the token states the dense loss shapes.

## Arms (round 8 code plus two switches; eight questions; key spread term lambda 1.0; 3 seeds; 15,000 steps)

Write side in every arm: the running key write. Two switches:
- combine: "mixture" (as filed) or "summed scores" (pointer and map head scores add for each candidate; one
  softmax over the vocabulary entries and the candidates; no mixture gate).
- read: "running key" (as filed) or "slot cells" (R = 8 learned queries read the joined map of the earlier
  blocks into 8 cells; a token's read is its softmax selection over the cells).

New arms: "running key, summed scores", "slot cells, mixture", "slot cells, summed scores". Each with the dense
loss (one mean over all positions) and with the answer loss alone.
Controls (filed, same seeds): "running key, mixture" with the dense loss (chance in 3 of 3) and with the answer
loss alone (full map in 3 of 3).

## Predictions

Measure, "above" and anchors as in round 7.

Main prediction: "slot cells, summed scores, dense loss" is above the control "running key, mixture, dense
loss", middle seed against middle seed, on every program length. Supported if so on all three lengths. Not
supported if on none. Can't tell if on some.

Other predictions:
- "Running key, summed scores, dense loss" is above the same control in the same sense.
- "Slot cells, mixture, dense loss" is above the same control in the same sense.

Readings with no prediction: the answer-loss twins of the new arms against the filed control (do the switches
cost anything where the map already works); how many seeds reach the round 4 level; write gate, state gate,
name shares; the cell selection (largest weight) and how well the 8 queries match the 8 name keys.

Gates: finite loss; with both switches at their old values the round 8 pinned losses hold (tests).

If supported, we do: the testbed test reads the map into the slot cells (R learned queries) and adds the map
scores inside the output softmax; the plan for that goes to Wolfe for the 5090.
If not supported, we do: read which of the two other predictions held. If none, the output head is not the
cause, and the next toy gives the slot its own decoder and target with no shared output head.

## Method

- Host: the 5090 through the queue, 18 runs of about 5 minutes. Built in a scratch copy, installed when no grid
  reads the repo folder.
- Scope: a toy. The slot cells here are a read of the map with learned queries. There is no slot loop.

## Results (2026-11-25)

18 runs, finite loss. Accuracy at 5 passes, 8 / 16 / 32 clauses. "chance" = 0.11 to 0.14 on all three lengths.
Artifacts: `results/2026-11-24-thought-map-toy-slot-cells/`.

| Read | Combine | Loss | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|
| Running key | mixture | dense (filed control) | chance | chance | chance |
| Running key | summed scores | dense | chance | chance | 0.999 / 0.983 / 0.932 |
| Slot cells | mixture | dense | chance | chance | chance |
| Slot cells | summed scores | dense | chance | chance | chance |
| Running key | mixture | answers (filed control) | 1.000 / 0.997 / 0.976 | 0.999 / 0.987 / 0.943 | 1.000 / 0.997 / 0.981 |
| Running key | summed scores | answers | chance | chance | chance |
| Slot cells | mixture | answers | chance | chance | chance |
| Slot cells | summed scores | answers | 0.173 / 0.164 / 0.177 | 0.138 / 0.143 / 0.136 | chance |

Readings:
- Slot cells: 0 of 12 runs learn the map, also with the answer loss alone, where the control learns it in 3 of
  3. The cell selection is hard (largest weight 0.86 to 1.00), and the 8 queries match the 8 name keys at 0.39
  to 0.42 in every run, with no run that moves. The write gate stays shut (0.00 to 0.07 in 11 of 12).
- Summed scores with the answer loss alone: chance in 3 of 3 where the mixture learns the map in 3 of 3. The
  write gate stays at 0.01.
- Summed scores with the dense loss: 1 of 3 (write gate 0.99 in that seed).

## Verdict

Main prediction: **not supported**. "Slot cells, summed scores, dense loss" is at chance in all three seeds.
- "Running key, summed scores, dense loss above the control": fails (middle seed at chance; 1 of 3 seeds learns).
- "Slot cells, mixture, dense loss above the control": fails.

## Updated hypothesis

Both switches cost more than they give.

Slot cells: my design error. The learned queries are free parameters with no tie to the key projection that
makes the write and source keys. Round 2 had already shown that the map needs ONE shared key for write, source
and read. The Lean result (R reads determine the map) is about what information is enough. It says nothing
about a read that training can find, and I read it as a design.

Summed scores: the Lean start-up result says the mixture weight taxes the map's gradient. Removing the mixture
did not help, and with the answer loss alone it broke the arm that worked. So the mixture is not only a tax. I
did not measure why; one candidate is that in a sum the plain head's scores are added to every candidate, so a
wrong plain score must be out-voted, where the mixture can route around it.

For the dense loss the count is now: one mean 0 of 3, answers as half of the loss 1 of 3, summed scores 1 of 3.
No change to the output head or the loss weight repairs it.

Next: the toy line pauses here. The open question moved to the objective (Wolfe, 2026-11-24): the loss on
copied tokens (testbed plan `2026-11-25-parcae-copy-loss-mask.md`, worktree `parcae-wt-copymask`) and a task
with checkable outcomes (`2026-11-24-parcae-exec-task-token-loop.md`, worktree `parcae-wt-exec`).
