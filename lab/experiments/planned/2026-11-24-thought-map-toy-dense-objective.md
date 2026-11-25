# Thought map toy, round 7: many reads and a loss on every token

Status: planned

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
