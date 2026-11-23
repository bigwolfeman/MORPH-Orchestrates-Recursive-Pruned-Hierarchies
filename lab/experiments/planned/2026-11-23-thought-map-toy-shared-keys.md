# Thought map toy, round 2: a first step in the task, and one key for each item

Status: planned

## Question

When the toy task has a first step (some questions need no program), does one shared key projection for write
key, source key and read key let plain answer cross-entropy learn a thought map that answers program questions?

Round 1 (`failures/2026-11-23-thought-map-toy-registers.md`) left every learned arm at chance, the open view
included. The training path is sound (a plain lookup reaches 1.0). The task gave no first step, and the keys of
the thought-map arm were three untied layers.

## Hypothesis

I think the shared-key arm learns the map at 8 clauses and I am unsure at 32. Because: a question on an unwritten
register trains the read key to carry the name (the map is near the identity there). With ONE projection, the
same layer then gives the write key and the source key of a clause for free, so the loss only has to open the
gate on program clauses. With three projections, the loss must discover the agreement of three layers with no
signal for each one alone (`DECISION-TABLE.md`, exactness needs a_x = s_x = q_x).

## Task change (all arms)

`data.free_share` = 0.25: for that share of training rows the question asks a register the program did NOT write
(answer = its own entry value, walk 0), when the row has one. The other rows ask a written register as before.
This is a mix of question types, not a depth schedule. Evaluation keeps the round 1 sets (written registers
only), and adds one free-question set for each length.

## Arms (code `lab/thought_map_toy/`)

- separate keys: the round 1 thought-map arm, unchanged (three projections on each token).
- shared key, fixed fetch: ONE projection K. A write happens only on a clause-final token; its write key is
  K(state of the token 3 back), its source key is K(state of the token 1 back), the read key is K(answer state).
  The gate is learned from the clause-final state (it must stay shut on default and entry clauses).
- shared key, learned fetch: ONE projection K. Each token makes its write key and source key as an attention
  mix (block-local, causal, two heads) of K(states). No clause position is given. The gate is learned on every
  token.
- simplex key, fixed fetch: as "shared key, fixed fetch", but a key is a softmax over m codes and the write is
  the row-stochastic form `(1 - b a_i) e_i + b a_i s` (`simplexWrite_rowStochastic`).
- join off: "shared key, fixed fetch" with the join off.
- no map, open view, oracle keys: as round 1.

## Predictions

The measure is held-out accuracy on written-register questions at 5 passes for each program length (2,000
documents each). Anchors: no thought 0.125; value note 0.2895 / 0.2832 / 0.2573 at 8 / 16 / 32 clauses; full
map 1. "Above" means above by more than three binomial standard errors, in at least 2 of 3 seeds.

Main prediction: the "shared key, fixed fetch" arm is above the value line on every program length. Supported if
above on all three. Not supported if above on none. Can't tell if above on some.

Other predictions:
- The "shared key, fixed fetch" arm is above the "separate keys" arm on every program length.
- The "shared key, learned fetch" arm is above the value line on every program length.

Readings with no prediction: the simplex arm; the open-view level; accuracy by passes against the scan's reach;
walk split at 8 clauses; gate on program clause-final tokens against other tokens; key overlap; join off;
key size 8 and 16 on the "shared key, fixed fetch" arm (the formal pass asked for the tight sizes).

Gates: oracle keys read 1.0; finite loss; every learned arm reads 1.0 on the free-question set (the first step
was learned; an arm that fails this gate did not get the chance the round is built to give, and is reported so).

If supported, we do: port the shared key to the testbed thought-map arm (with the skipped-span fix) before any
5090 run; the learned-fetch result says if the testbed can keep "write from any token". If not supported, we do:
read the free-question gate, the gates and the overlap. If the first step was learned and the map was not, the
answer loss does not open a write gate alone, and the next arm lets the loop states write the map.

## Method

- Host: the 3070. Config defaults of round 1 (d = 128, key size 32, batch 256, passes drawn from 1 to 5, AdamW,
  15,000 steps, eval every 1,000). Every value is in the Hydra config and in `results.json`.
- 3 seeds for: separate keys, shared key fixed fetch, shared key learned fetch, simplex key. 2 seeds for: join
  off, no map, open view. 1 seed each for key size 8 and 16.
- At most 2 lanes side by side (round 1 lost one run to memory with 3).
- Scope: a toy. It says what the answer loss CAN learn here. It says nothing on web text.
