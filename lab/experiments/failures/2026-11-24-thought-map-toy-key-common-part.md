# Thought map toy, round 6: remove the common part of the keys

Status: failure

## Question

Round 5 (`failures/2026-11-24-thought-map-toy-running-key.md`): with the answer 3 tokens after the asked name,
every arm fails in most seeds, and each failure has key overlap near 1 with a shut write gate. Is the cause the
part that all keys share (the fixed words around the name), and does the map come back when that part is
removed, by a spread term on the keys the map uses or by a key geometry that has no mean?

## Hypothesis

A key taken as a blend of tokens holds a part that is the same for every sample (the fixed words) and a part
that depends on the name. The map needs only the second part. While the first part is most of the key, every
question reads the map with nearly the same key, the map output does not depend on the question, and the loss
gives the key projection no reason to keep names apart. Remove the common part and the round 4 behaviour
returns. Two ways to remove it:

- key spread term (SADL score, Wolfe 2026-11-24, as on the testbed): `lambda * (1 - F)` on the RAW keys the map
  uses, `F = logdet(I + 9 Sigma / e) / (m log(1 + 9 k / m))`, Sigma the centered batch covariance, e the
  uncentered energy per dimension. A shared part raises e and not Sigma, so it lowers F.
- centered keys (a geometry change, no loss term): each kind of key (write key, source key, read key) has its
  batch mean subtracted before the L2 step (a running mean at eval), so the common part is gone by construction.

## Arms (all on `data.ask_tail = 3`, round 5 code, 3 seeds, 15,000 steps)

Three base arms from round 5: own-state read, softmax read fetch, running key with one decay. Each gets three
treatments:

- key spread term: lambda 1.0, one term for each kind of key (write key, source key, read key), mean of the three.
  The prelude states are detached for this term, so it moves only the key projection, the fetch heads and the
  state gate.
- key and gate spread terms: the same plus the testbed's gate hinges on the write-gate logits
  (`relu(1 - std) + relu(b0 - mean)`); for the running key also on the state-gate logits.
- centered keys: no added loss.

Control: the round 5 runs of the same three base arms (no treatment), already filed.

## Predictions

Measure as round 5: accuracy on written-register questions at 5 passes, 8 / 16 / 32 clauses, 2,000 documents
each. "Above" means above by more than three binomial standard errors of the difference. Fixed anchor: the
round 4 level, as defined in round 5.

Main prediction: "own-state read, key spread term" is above the round 5 "own-state read", middle seed against
middle seed (round 5 middle seed 0.146 / 0.126 / 0.114), on every program length. Supported if so on all
three lengths. Not supported if on none. Can't tell if on some.

Other predictions:
- "Own-state read, centered keys" is above the round 5 "own-state read" in the same sense.
- In every run with the key spread term, key overlap at 8 clauses is below the lowest overlap of the collapsed
  round 5 runs (0.96).

Readings with no prediction: which base arm and treatment reach the round 4 level and in how many seeds; the
gate term against the key term alone; the state gate on names against other tokens; the name's share of the
running state; the read fetch weight on the asked name; the free-question gate; the spread score F.

Gates: finite loss; with every new switch off, the round 5 arms give the round 5 step-0 loss.

If supported, we do: take the treatment and base arm with the most seeds at the round 4 level to the testbed
(the testbed's spread term moves from the raw token keys to the keys the map uses, or the keys are centered),
CPU-test it, and ask Wolfe for one 7,000-step run.
If not supported, we do: if overlap fell and the map still fails, the common part is not the cause; read the
gates next and change the gate. If overlap did not fall, the term does not reach the common part and the
centered-key arm is the reading that counts.

## Method

- Host: the 5090 through the queue, one run at a time (Wolfe's word, 2026-11-24). 27 runs.
- Scope: a toy. It says what the answer loss CAN learn here. It says nothing on web text.
- Earlier geometry reading: softmax (simplex) keys in round 2 had a wide seed spread (0.16 to 0.83 on 8 clauses,
  `successes/2026-11-23-thought-map-toy-shared-keys.md`), so the sphere stays the base geometry here.

## Results (2026-11-24, 27 runs: 25 on the 5090, 2 on the 3070)

Method note (2026-11-24, during the run): the 3070 came back and took the softmax read fetch arm; it was about 4
times slower, so the 5090 ran 7 of those 9 runs (the two "key spread term" runs of seeds 0 and 1 are from the
3070). Artifacts: `lab/experiments/results/2026-11-24-thought-map-toy-key-common-part/`. Accuracy on
written-register questions at 5 passes, 8 / 16 / 32 clauses; chance 0.125; round 4 level 1.000 / 0.989 to
0.998 / 0.933 to 0.973.

| Base arm | Treatment | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| Own-state read | none (round 5) | 0.146 / 0.126 / 0.114 | 0.123 / 0.124 / 0.134 | 0.326 / 0.302 / 0.308 |
| Own-state read | key spread term | 0.122 / 0.128 / 0.118 | 0.123 / 0.124 / 0.134 | 0.843 / 0.698 / 0.615 |
| Own-state read | key and gate spread terms | 0.189 / 0.176 / 0.179 | 0.195 / 0.161 / 0.185 | 0.121 / 0.122 / 0.140 |
| Own-state read | centered keys | 0.136 / 0.134 / 0.136 | 0.150 / 0.127 / 0.130 | 0.120 / 0.119 / 0.116 |
| Softmax read fetch | none (round 5) | 0.547 / 0.445 / 0.404 | 0.123 / 0.120 / 0.113 | 0.829 / 0.708 / 0.593 |
| Softmax read fetch | key spread term | 0.972 / 0.896 / 0.780 | 0.116 / 0.118 / 0.127 | 1.000 / 0.992 / 0.949 |
| Softmax read fetch | key and gate spread terms | 0.992 / 0.973 / 0.918 | 0.257 / 0.220 / 0.202 | 1.000 / 0.989 / 0.952 |
| Softmax read fetch | centered keys | 0.163 / 0.141 / 0.153 | 0.125 / 0.141 / 0.125 | 0.076 / 0.084 / 0.077 |
| Running key | none (round 5) | 0.960 / 0.870 / 0.770 | chance | chance |
| Running key | key spread term | chance | chance | chance |
| Running key | key and gate spread terms | chance | 0.159 / 0.163 / 0.148 | chance |
| Running key | centered keys | chance | chance | 0.143 / 0.141 / 0.151 |

Readings (8 clauses):

- Spread score F of the read keys. Own-state read with the spread term: 0.04, 0.001 in the two seeds at chance,
  0.61 in the seed that works; F of the write and source keys is 0.94 to 0.996 in all three. The prelude is
  detached for the term, and in this arm nothing else can put the name into the read key.
- Softmax read fetch with a spread term: the read head's weight on the asked name is 0.97 to 1.000 in 6 of 6
  runs (untreated: 0.99, 0.14, 0.99); F of the read keys 0.75 to 0.96. Four of the six runs are at 0.97 or more
  on 8 clauses; two of them are at the round 4 level on all three lengths (seed 2 of each treatment). In the
  seed that fails (seed 1) the read is on the name and the write side did not start (write gate 0.014, write
  fetch on its source 0.43); the gate hinges move that seed to 0.26 with the write gate at 0.71.
- Running key with a spread term: the read state is 0.92 to 0.998 the asked name and F of the read keys is 0.76
  to 0.96, but the state gate is open on every program token (0.90 to 1.00), the X name's share of the write
  state is 0.00 to 0.13, and the write gate stays shut (0.01 to 0.09). The term rewards variety, and the most
  varied state is the key of the last token.
- Centered keys: F below 0.14 for every kind of key in all 9 runs; no run above 0.17.
- Key overlap in the 18 runs with a spread term: 0.11 to 0.72.

## Verdict

Main prediction: **not supported**. "Own-state read, key spread term" has its middle seed at chance (0.123 /
0.124 / 0.134 against 0.146 / 0.126 / 0.114).
- "Own-state read, centered keys above the control": fails.
- "Key overlap below 0.96 in every run with the key spread term": holds (0.11 to 0.72).

## Updated hypothesis

The main prediction was on the wrong base arm: with the prelude detached, the spread term cannot reach the read
key of the own-state read. Where the term can reach the read (a fetch head or a gate), it repairs the read in
every run. So the common part of the read key is a real cause, the SADL score on the keys the map USES removes
it, and centering does not (it leaves noise where the name should be). It is not the only cause: the running
key shows a repaired read with a write side that never starts, and one softmax seed shows the same.

The recipe this round gives: softmax read fetch, key spread term on the write, source and read keys the map
uses, gate hinges on. The softmax fetch is the better base than the running key under this term.

Next: round 7 (`planned/2026-11-24-thought-map-toy-dense-objective.md`, running) tests if a denser objective
starts the write side in the seeds and arms where it does not. For the testbed, the spread term moves from the
raw token keys to the fetched keys (the testbed read fetch gives the name a weight near 0 with the term on the
raw keys).
