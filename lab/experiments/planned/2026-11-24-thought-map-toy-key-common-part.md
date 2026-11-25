# Thought map toy, round 6: remove the common part of the keys

Status: planned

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
