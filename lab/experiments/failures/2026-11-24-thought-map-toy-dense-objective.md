# Thought map toy, round 7: many reads and a loss on every token

Status: not supported

## Question

Rounds 5 and 6: with the answer 3 tokens after the asked name the map does not start. The key spread term
repairs the keys and, for the running key, the read (the read state is 0.92 to 0.998 the asked name), and the
write gate still stays shut. One answer token for each document trains the whole chain. Wolfe (2026-11-24): the
map was designed for TUL and may need the TUL objective to wake up. Does the map start when the objective is
closer to a language-model objective: many reads for each document, and a loss on every token?

## Hypothesis

The write gate, the write key, the read key and the map heads are each useless until the others work, and the
plain pointer head answers the easy questions alone. With one answer the map's first gradient is one weak
signal for each document. Eight answers give eight read positions and eight chances for each document. A loss
on every token trains the prelude states of every token for prediction, which gives the gates and keys states
that already tell names from other words.

## Arms (round 7 code, all with the asked name 3 tokens before the answer position, 3 seeds, 15,000 steps)

Base arms: own-state read, softmax read fetch, running key with one decay. Each with and without the key
spread term (lambda 1.0, no gate hinges). Objectives:

- eight questions: the last block asks all 8 registers (`X ASK HAD ,`, the answer is the label at the clause's
  last token and is not in the sequence). Loss = mean over the 8 answers.
- eight questions and dense loss: the same, plus a vocabulary head in the mixture and a next-token loss on every
  token of blocks 1 and later (TUL style: one mean over all positions; the answers are 8 of them).

Controls (filed): the one-question twins of rounds 5 and 6.

## Predictions

Measure: accuracy on written-register questions at 5 passes, 8 / 16 / 32 clauses. With eight questions it is
over all (document, question) pairs whose register the program wrote, from 2,000 documents for each length.
"Above" means above by more than three binomial standard errors of the difference, where the count is the
number of documents (2,000), not pairs, since the 8 answers of a document are not independent. Fixed anchors:
chance 0.125; the round 4 level (1.000 / 0.989 to 0.998 / 0.933 to 0.973).

Main prediction: "running key, key spread term, eight questions and dense loss" is above its one-question twin
(round 6, all three seeds at chance: 0.116 / 0.117 / 0.128), middle seed against middle seed, on every program
length. Supported if so on all three lengths. Not supported if on none. Can't tell if on some.

Other predictions:
- "Running key, key spread term, eight questions" (no dense loss) is above the same twin in the same sense.
- For each base arm with the key spread term, the middle seed with the dense loss is at or above the middle seed
  without it on every length.

Readings with no prediction: which arms reach the round 4 level and in how many seeds; the arms without the
spread term; the mixture shares of the map heads, the plain head and the vocabulary head at the answer
positions; the write gate, the state gate, the name shares, key overlap, the spread scores; free-question
accuracy.

Gates: finite loss; with the new switches off the round 6 arms give their pinned step-0 loss; `forward_all`
equals the old forward at the answer position (tests).

If supported, we do: the objective is the lever. The testbed test is the slot-target design (the map read feeds
the slot state, the span decoder is the target), with the key spread term on the keys the map uses.
If not supported, we do: a denser objective of this kind does not wake the map in the toy; the testbed
slot-target test still runs (it changes where the map's read goes, which this toy cannot test), and the toy
moves to the rotation write.

## Method

- Hosts: the 5090 through the queue, one run at a time, and the 3070 in 2 lanes for the own-state read arm (it is
  about 4 times slower). 36 runs.
- Scope: a toy. It says what this objective CAN teach here. It says nothing on web text.

## Results (2026-11-24)

36 runs, all with a finite loss. Accuracy at 5 passes, 8 / 16 / 32 clauses. "chance" = 0.11 to 0.14 on all three
lengths. Artifacts: `results/2026-11-24-thought-map-toy-dense-objective/` (the own-state read runs are from the
3070).

| Base arm | Key spread term | Objective | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|
| Running key | on | eight questions | 1.000 / 0.997 / 0.976 | 0.999 / 0.987 / 0.943 | 1.000 / 0.997 / 0.981 |
| Running key | on | eight questions, dense | chance | chance | chance |
| Running key | off | eight questions | 1.000 / 0.996 / 0.972 | 0.308 / 0.282 / 0.283 | 1.000 / 0.999 / 0.988 |
| Running key | off | eight questions, dense | 0.389 / 0.377 / 0.391 | chance | 0.374 / 0.382 / 0.381 |
| Softmax read fetch | on | eight questions | chance | chance | chance |
| Softmax read fetch | on | eight questions, dense | chance | chance | chance |
| Softmax read fetch | off | eight questions | chance | chance | 0.830 / 0.721 / 0.615 |
| Softmax read fetch | off | eight questions, dense | 0.406 / 0.389 / 0.395 | chance | 0.311 / 0.292 / 0.267 |
| Own-state read | on | eight questions | chance | chance | chance |
| Own-state read | on | eight questions, dense | chance | chance | chance |
| Own-state read | off | eight questions | chance | chance | chance |
| Own-state read | off | eight questions, dense | 0.962 / 0.870 / 0.761 | chance | 0.362 / 0.366 / 0.359 |

Readings:
- Running key, key spread term, eight questions: map share of the mixture 1.00, write gate on the writer token
  0.94 to 0.97, the X name's share of the write state 0.79 to 0.85. It is the first arm that learns the full map
  on the look-back task in 3 of 3 seeds. Without the spread term it does so in 2 of 3.
- Dense loss with the key spread term, running key and softmax read fetch: the plain head's share at the answer
  positions is 1.00 and the map heads' share is 0.00 in 6 of 6 runs. The vocabulary head's share there is 0.00.
- Dense loss without the spread term: the map heads keep the mixture (0.72 to 1.00 in 8 of 9 runs) and five runs
  stop at 0.27 to 0.41. I did not split that level by walk length, so I do not know if it is the one-step
  questions.
- Softmax read fetch with eight questions: 1 of 6 runs above chance. With one question and the spread term it
  reached the full map in 2 of 3 seeds (round 6).

## Verdict

Main prediction: **not supported**. "Running key, key spread term, eight questions and dense loss" is at chance
in all three seeds, as its one-question twin.
- "Running key, key spread term, eight questions is above the twin": holds on every length (middle seed 1.000 /
  0.997 / 0.976 against chance).
- "With the spread term, the dense loss is at or above no dense loss": fails for the running key (chance against
  the full map). For the other two base arms both sides are at chance, which says nothing.

## Updated hypothesis

Many reads for each document start the map. A loss on every token stops it. The two halves of the hypothesis
split: the eight answers are the lever, and the dense loss is a cost, not a help. With the dense loss and the
spread term the mixture gives the answer positions to the plain head. Round 8
(`failures/2026-11-24-thought-map-toy-answer-share.md`) tests if that is dilution.

My error in the plan: I put the dense loss in the main prediction as a help with no reason beyond "it is closer
to TUL". Wolfe's later point is the better reading: by "the TUL objective" he means the slot target, and this
toy has no slot.

Next: round 8, then the slot-target toy (one slot for each block that must predict the next block).
