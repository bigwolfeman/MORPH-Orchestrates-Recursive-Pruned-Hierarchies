# Agent Note: A silent step feeds the finished thought back in

Status: implemented

Parent design: [the TUL variable-length decode note](../../proposed/architecture/2026-11-25-tul-variable-length-decode-from-a-thought.md).
A silent step is part 3 of that design with a count of zero: "emit nothing, carry the thought forward and think
again".

## Problem

The first silent step on the chunk model (`model.silent.kind=positions`) put S copies of one learned vector after
every chunk. The backbone got more places and no more serial depth, and nothing of the finished thought went
through the model again. On the attention-only chunk model it bought no hop at any count: chain and alias at 8
hops and more read 0.311 at 0 silent steps and 0.293 at 4 (run `silent-attn-hops-20k-s1`).

Wolfe, 2026-12-05: "if full attention cant get more hops your design is broken." He is right. I had even written
a prediction that the attention arm would get nothing, which means the step was built so that the base model
could not use it.

## Decision

A silent step is one more pass of the full backbone, and its input is the finished state of the pass before.
`model.silent.kind=feedback`, in `lxtul/pcalm/silent.py::feedback_states` on the Parcae testbed (branch
`pcalm/ssm`, commit e37355e):

- Round 0 is the plain model. `h^0 = backbone([x_0 .. x_{C-1}])`.
- Round r runs the backbone on the pairs `[x_0, u_0, x_1, u_1, ...]`, with
  `u_i = silent_embedding + silent_in(h^{r-1}_i)`. The state of round r is the output at `u_i`.
- `silent_in` is a d x d linear map, the identity at init. The thought enters at full strength at its own place.
- Every round is in the graph. The mouth reads the state of round S. Training draws S from 0, 1, 2, 4 per step.
- 0 silent steps is the plain model bit for bit. State i reads no later chunk at any S, so generation equals
  teacher forcing.

Measured on the hop task (run `fb-attn-hops-20k-s1`, flat 14 blocks, attention only, one seed, chance 0.25):

| Chain and alias, hops | 0 silent | 1 | 2 | 4 | 8 (never trained) |
|---|---|---|---|---|---|
| 4 | 0.929 | 0.998 | 1.000 | 1.000 | 0.969 |
| 6 | 0.336 | 0.393 | 0.922 | 1.000 | 0.987 |
| 8 | 0.274 | 0.288 | 0.316 | 0.906 | 0.990 |
| 12 | 0.302 | 0.307 | 0.302 | 0.302 | 0.786 |
| 16 to 32 | chance | chance | chance | chance | chance |

8 hops and more, 4 silent steps against 0: +0.223, paired interval +0.181 to +0.262, 768 answers. The mouth has
no path around the thought: with the state of the chunk before, 1-hop accuracy is 0.000, and with the state of
another row it is 0.004, at every silent count. 37.7k tok/s and 16.5 GiB (the constant-step control: 46k tok/s,
10.9 GiB). The experiment record with every number is
`docs/experiments/successes/2026-12-05-silent-step-feeds-the-state-back.md` in the testbed worktree
`parcae-wt-pcalm`.

## Alternatives considered

- **Constant-input silent places** (`kind=positions`). Ran first. No hop on attention only, by construction. It
  did help the cell-on-top backbone at 6 and 8 hops, because the cell has its own recurrence. Kept in the code as
  the control.
- **Gated additive re-entry at the chunk's own place**, `x + gate * read(state)`. Tested twice before this note
  (testbed `failures/2026-12-04-silent-steps-on-the-hop-task.md`,
  `failures/2026-12-05-silent-steps-with-gradient-through-the-rounds.md`). No hop. The learned gate sat near
  0.12, so the input of round r was almost the input of round 0. The feedback step differs in two things: the
  thought has its own place, and it enters at full strength.
- **One sequence with an attention mask per round.** Not built. The stock attention block of the testbed ignores
  its mask argument (it always calls the causal flash kernel), so the pair order `[x_i, u_i]` gives the same
  causal rule with no kernel change.
- **The sequential form** (chunk i + 1 reads the finished silent state of chunk i). It solved 12 and 16 hops
  earlier at about 6.5 times the cost, and its text order equals the dependency order of the task. It was the
  fallback if this form failed. It is still the candidate for more than one hop per round.

## Consequences

- The silent count is a dial that works past its trained range. The model trained at up to 4 steps and used 8.
- **One round buys about one hop.** Solved hops are about 4 plus the silent count. The hypothesis said about 4
  hops per round. My reading, not a measurement: the rounds are parallel over the chunks, so news moves one chunk
  per round. Each round costs a full pass over 2 C places, so the price per hop is high.
- Cost per step is C + 2 C S backbone places, against C (1 + S) for the constant step.
- Seven backbones ran with this step (2026-12-06, one seed each). Longest chain solved at 0 / 1 / 2 / 4 / 8 silent
  steps: attention only, cell on top and Gated DeltaNet-2 on top 4 / 4 / 6 / 8 / 12; GRU and attention
  4 / 6 / 8 / 12 / 12; Gated DeltaNet-2 mouth on an attention backbone 4 / 6 / 8 / 8 / 12, with the best web CE
  (4.482 against 4.526); Gated DeltaNet-2 and attention 3 / 4 / 4 / 6 / 8. A recurrent block on top of the
  attention stack adds nothing, and the cell costs three quarters of the speed. Why the mouth changes the hop
  rate is not known.
- 14 Gated DeltaNet-2 blocks do not fit 4 rounds in the graph at 8 rows on the 5090. That arm trained at up to 2.
- Open, not answered here: a teacher for the count (part 4 of the parent design), the effect on web text beyond
  CE 4.544 to 4.526, and a second seed.
