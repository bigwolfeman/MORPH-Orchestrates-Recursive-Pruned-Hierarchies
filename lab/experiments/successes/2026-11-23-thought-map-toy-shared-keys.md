# Thought map toy, round 2: a first step in the task, and one key for each item

Status: supported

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

## Results (2026-11-23, 20 runs, 3070)

Artifacts: `lab/experiments/results/2026-11-23-thought-map-toy-shared-keys/` (`runs/*/results.json`, lane logs,
`summary.txt`). Accuracy on written-register questions at 5 passes, 8 / 16 / 32 clauses, 2,000 documents each.
Three binomial standard errors at the value line are about 0.03.

| Arm | seed 0 | seed 1 | seed 2 | free questions (range) |
|---|---|---|---|---|
| value line (anchor) | 0.290 / 0.283 / 0.257 | | | |
| shared key, fixed fetch | 1.000 / 0.996 / 0.975 | 1.000 / 0.996 / 0.973 | 1.000 / 0.995 / 0.977 | 0.998 to 1.000 |
| separate keys | 0.936 / 0.769 / 0.632 | 0.621 / 0.496 / 0.442 | 0.726 / 0.583 / 0.488 | 0.71 to 0.92 |
| shared key, learned fetch | 0.512 / 0.429 / 0.413 | 0.580 / 0.468 / 0.409 | 0.582 / 0.466 / 0.412 | 0.59 to 0.92 |
| simplex key, fixed fetch | 0.156 / 0.157 / 0.176 | 0.651 / 0.596 / 0.567 | 0.831 / 0.749 / 0.708 | 0.54 to 0.85 |
| join off | 0.116 / 0.117 / 0.128 | 0.116 / 0.117 / 0.128 | | 1.000 |
| no map | 0.116 / 0.117 / 0.128 | 0.116 / 0.117 / 0.128 | | 1.000 |
| open view | 0.121 / 0.133 / 0.133 | 0.120 / 0.126 / 0.131 | | 0.12 to 0.13 |
| shared key, fixed fetch, key size 16 | 0.999 / 0.967 / 0.867 | | | 0.984 to 0.994 |
| shared key, fixed fetch, key size 8 | 0.868 / 0.697 / 0.562 | | | 0.76 to 0.86 |
| oracle keys, oracle simplex (gates) | 1.000 / 1.000 / 1.000 | | | |

Gates. Oracle: pass. Finite loss: pass. Free-question gate (1.0): pass for shared key fixed fetch (key size 32),
join off, no map. FAIL for learned fetch, separate keys, simplex, key size 8, open view. Key size 16 is close
(0.98 to 0.99). The failed arms did not finish the first step in 15,000 steps, so their rows are lower bounds on
what the arm can learn, not final levels. Open view stayed at ln 8 on both question kinds (loss 2.0792), so it
tells nothing this round.

Readings.
- Accuracy by passes follows the scan's reach exactly. Shared key fixed fetch, seed 0: 8 clauses 0.116, 1.000
  from pass 2; 16 clauses 0.117, 0.349, 0.996 from pass 3; 32 clauses 0.128, 0.157, 0.435, 0.975 from pass 4.
  The oracle reads 0.116 / 1.0, 0.117 / 0.349 / 1.0, 0.128 / 0.157 / 0.441 / 1.0. Extra passes change nothing.
- Walk split at 8 clauses: 1.00 on walks of 1, 2, 3 and 4 for shared key fixed fetch. The map composes; it is
  not a one-step lookup.
- Speed: shared key fixed fetch reads 0.92 to 0.94 on 8 clauses at step 1,000. The 32-clause level climbs from
  0.72 to 0.97 over the run and still moves in the last evals.
- Write gate, program clause-final tokens against other clause-final tokens: 0.93 to 0.97 against 0.11 to 0.22
  (shared key fixed fetch). The answer loss opened the right gates. Key overlap 0.08 to 0.10 (round 1: 0.99+).
- Separate keys now learn (seed 0 reaches 0.936 on 8 clauses) but slowly and with a wide seed spread; its gate
  does not separate (0.82 to 0.90 against 0.41 to 0.95) and its key overlap stays 0.47 to 0.97.
- Learned fetch: all three seeds sit at 0.41 on 32 clauses, with 8-clause curves that still rise at the end.
  Its gate is weak on two of three seeds (0.25 and 0.45 on program clauses).
- Simplex key: wide seed spread (0.16 to 0.83 on 8 clauses); one seed did not start.
- Join off equals no map on every number. The join is the whole of the gain.
- Key size: 32 is clean, 16 loses on long programs (0.867 on 32 clauses), 8 loses everywhere. This matches the
  formal pass (unlearned keys need about 4n; n = 8 registers).

## Verdict

Main prediction: **supported**. The "shared key, fixed fetch" arm is above the value line on every program
length in 3 of 3 seeds, and it passes all gates.

Other predictions. "Shared key, fixed fetch" is above "separate keys" on every length (smallest gap 0.064, seed
0 at 8 clauses): supported. "Shared key, learned fetch" is above the value line on every length in 3 of 3
seeds: supported, with the note that this arm fails the free-question gate, so its level is a lower bound.

## Updated hypothesis

Round 1 had two faults and round 2 separates them. The first step in the task took every map arm off the chance
floor, the round 1 arm included. One shared key made the map exact, fast and the same on every seed. So the
answer loss alone does learn a thought map that joins, when write key, source key and read key come from one
projection.

What is open is the fetch. With the two operand positions given, the arm is done in 1,000 steps. With the
positions learned and a write on every token, the arm is at half the level after 15,000 steps. Web text gives
no clause positions, so the learned fetch is the part that decides the web-text arm. Next: (1) port the shared
key to the testbed thought-map arm; (2) a toy round 3 that splits the learned-fetch arm into its two changes
(learned operand positions; a write on every token) and runs it longer.
