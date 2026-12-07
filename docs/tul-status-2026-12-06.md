# TUL status, 2026-12-06

Three of the four parts of TUL now work in one model. The fourth, a teacher for the count, is open.

This is a status snapshot after the feedback silent step result. The definition of TUL and its four parts are in
[CLAUDE.md](../CLAUDE.md) ("WHAT TUL IS") and in the
[design note](../.agents/notes/proposed/architecture/2026-11-25-tul-variable-length-decode-from-a-thought.md).
The decision record for the silent step is
[2026-12-05-silent-step-feeds-the-thought-back.md](../.agents/notes/implemented/architecture/2026-12-05-silent-step-feeds-the-thought-back.md).
The numbers are filed in the Parcae testbed worktree `parcae-wt-pcalm`,
`docs/experiments/successes/2026-12-05-silent-step-feeds-the-state-back.md`.

## The four parts

```
TUL = a thought that decodes a variable number of tokens, zero included
│
├── 1. A thought            works
├── 2. A cheap mouth        works
├── 3. A count
│   ├── zero (stay silent)  works since 2026-12-06
│   └── how many tokens     a rule exists, not joined to this model
└── 4. A teacher for count  open
```

**1. The thought.** One vector per chunk of 4 tokens. The 14-block backbone makes it and runs once per chunk. It
is real: with the thought of the chunk before in its place, 1-hop accuracy falls from 1.00 to 0.000.

**2. The mouth.** Two small blocks turn the thought into 4 tokens. The expensive part runs once per 4 tokens. The
compute saving is here. The mouth has no path around the thought on any of the seven backbones tested.

**3. The count.**

- Zero. A silent step is "feed the finished thought back in and think again". It buys hops on the attention-only
  model: 4 hops with no silent step, 8 with 4, 12 with 8. The model never trained at 8, so the count is a dial at
  inference. This is the first time "emit nothing and think again" did measured work in this design.
- How many tokens. Chunks are fixed at 4 in this model. An earlier filed test showed that the mouth's own entropy
  says where a new thought pays (`successes/2026-12-05-stop-the-chunk-when-unsure.md` in the testbed). That rule
  and the silent step are not in one model yet.

**4. The teacher.** Nothing tells the model when to be silent. The count is set by hand. On web text one silent
step is worth 0.018 nats and more steps are worth nothing, so web text alone does not pay for silence yet.
Wolfe's call stands: the decision is learned in RL.

The model can be silent and get better answers from it. It cannot choose to be silent. The goal is the choice.

## Seven backbones with the feedback step

Hop task, 20,000 steps, one seed each. Longest chain (chain and alias) solved at 0.75 or better, by silent steps.

| Arm | 0 | 1 | 2 | 4 | 8 (not trained) | tok/s |
|---|---|---|---|---|---|---|
| Attention only | 4 | 4 | 6 | 8 | 12 | 37.7k |
| Cell on top | 4 | 4 | 6 | 8 | 12 | 9.7k |
| Gated DeltaNet-2 on top | 4 | 4 | 6 | 8 | 12 | 27.9k |
| Gated DeltaNet-2 and attention, 7 + 7 | 3 | 4 | 4 | 6 | 8 | 30.2k |
| GRU and attention, 7 + 7 | 4 | 6 | 8 | 12 | 12 | 21.4k |
| Gated DeltaNet-2 mouth, attention backbone | 4 | 6 | 8 | 8 | 12 | 34.6k |
| Gated DeltaNet-2 only, trained to 2 steps | 4 | 6 | 8 | 6 | 6 | 31.3k |

The Gated DeltaNet-2 mouth is the arm to carry forward: about 2 hops per silent step, the best web CE (4.482
against 4.526), 8 % slower than attention only. Wolfe does not want the GRU as the design. A recurrent block on
top of the attention stack adds nothing.

## Weak points

- Silence is expensive. A silent step costs about two normal thoughts and buys one hop on attention. The Gated
  DeltaNet-2 mouth gets two, on one seed, and there is no mechanism yet for why a mouth changes the hop rate.
- The proof is on a synthetic task. Hop chains need serial steps by construction. Web text has not shown the need.
- Silence was taught late. Every run added silent steps in a second stage on the hop task. No model has had them
  from step 0 on web text.
- The rounds are parallel over the chunks. This is not the sequential thought that solved 16 hops earlier.
- The 7 + 7 Gated DeltaNet-2 mix is weak and 14 Gated DeltaNet-2 blocks alone are not. Not explained.

## Next steps, in order

1. Second seed of the Gated DeltaNet-2 mouth and of attention only, about 3 GPU hours. It says if the base gets 1
   or 2 hops per step. Needs Wolfe's word (no second seeds without it).
2. Silent steps from step 0 on web text, on the winning base. Can text pay for silence when the model grows up
   with it? This step decides the most. If yes, the teacher problem gets much easier. If no, RL carries all of it.
3. Join the two counts: variable chunk length by mouth entropy plus silent steps, one number per thought, zero
   included.
4. The teacher, in RL, with the mouth's entropy as the first signal to try.

Also open: the sequential form at the silent place, for more hops per round.
