# Thought map toy, round 5: a running key in place of the softmax fetch

Status: failure

## Question

On the Parcae testbed the thought map stays unused in every arm (`parcae-wt-thoughtmap`,
`docs/experiments/failures/2026-11-24-parcae-thought-map-spread-terms.md`). The read fetch, a softmax over earlier
tokens, gives the register name a weight of 0.0000004, and the write fetch reads 0.04 to 0.19 on its source. The
toy never tested a read that must look back: its question token is the register name. Wolfe (2026-11-24): the
fetch should be a state-space recurrence with a decay term and a gate that writes against it, not a pointing
attention. Does a running key learn the full map when the read must look back, and does it do so where the
softmax read fetch does not?

## Hypothesis

A softmax fetch gets gradient in proportion to the weight it has now, so a search that starts far from its
target stops. A running key `r_t = decay * (1 - g_t) * r_(t-1) + g_t * key(x_t)` has no competition between
tokens: each token's gate is a local decision and the token n back keeps a weight of order `decay^n` from
step 0. With ONE scalar decay and a scalar gate the state is a positive blend of earlier keys, so after L2
normalisation a state that holds one name IS that name's key and the map algebra is unchanged. With a different
decay for each key direction the stored key bends with its age, so the write key (age 2) and the read key
(age 3) of the same name differ; that arm should be worse.

## Data change

`data.ask_tail: 3`. The question block becomes `PAD x 27, ASK, X, HAD, WAS, PERIOD`; the answer position is the
last token, 3 tokens after the asked name. `ask_tail: 0` reproduces the old batches bit for bit.

## Arms (code `lab/thought_map_toy/`, one shared key, k = 32, every token can write, all on `ask_tail = 3`)

- own-state read (control): round 4's "own source, one fetch, offset score" unchanged. The read key is the key of
  the answer token's own state, so the 2-layer prelude must carry the name forward.
- softmax read fetch: the same, and the read key comes from a second fetch head (own offset score) over the
  earlier tokens of the question block.
- running key, one decay: no fetch heads. `r_t` as above inside each block (state 0 at the block start), scalar
  gate `g_t = sigmoid(linear(x_t))` (start 0.12), fixed decay 0.917 (half-life 8 tokens). Write at token t:
  source = own key, write key = l2(r_(t-1)), write gate = the learned scalar gate of round 4. Read key =
  l2(r at the answer token), own token included.
- running key, spread decays: the same with one fixed decay for each key direction, half-lives log-spaced from
  1 to 16 tokens.
- running key, size-scaled write: "one decay" with the write gate multiplied by `tanh(|r_(t-1)|)`, so a drained
  state writes weakly.

## Predictions

Measure as rounds 2 to 4: accuracy on written-register questions at 5 passes, 8 / 16 / 32 clauses, 2,000
documents each. Fixed anchor: the three seeds of round 4's offset-score arm on the old data
(`successes/2026-11-23-thought-map-toy-own-key.md`: 1.000 / 0.989 to 0.998 / 0.933 to 0.973). "At the round 4
level" means at or above the lowest of those three seeds less three binomial standard errors, on every length.

Main prediction: "running key, one decay" is at the round 4 level in at least 2 of 3 seeds. Supported if so.
Not supported if no seed is at that level on any length. Can't tell for anything between.

Other predictions:
- "Softmax read fetch" is below "running key, one decay" on every program length, middle seed against middle
  seed, by more than three standard errors of the difference.
- "Running key, spread decays" is below "running key, one decay" in the same sense.

Readings with no prediction: the control and the size-scaled arm against the others; the share of the running
state that comes from the X name at the Y token and from the asked name at the answer token (anchors 0 and 1);
the state gate on name tokens against other tokens; the write gate at Y tokens against other tokens; key
overlap; the free-question gate.

Gates: finite loss; `ask_tail = 0` batches equal the old batches; the oracle arms still read 1.0.

If supported, we do: build the running key in the testbed (write key and read key both from it, spread terms
on), CPU-test it, and ask Wolfe for one 7,000-step run on the 5090 against the matched control in hand.
If not supported, we do: read the state shares first. A state that does not hold the name is a gate fault and
the next arm changes the gate; a state that holds the name with a wrong answer is a map fault and the
running key is not the fix.

## Method

- Host: the 3070, 2 lanes. Round 4 config defaults, 15,000 steps, eval every 1,000, 3 seeds for each arm (15 runs).
- Scope: a toy. It says what the answer loss CAN learn here. It says nothing on web text.

## Results (2026-11-24, 15 runs, 5090 through the queue; the 3070 was off the network)

Method note (2026-11-24, before any run): the host changed to the 5090 on Wolfe's word, one run at a time.
Artifacts: `lab/experiments/results/2026-11-24-thought-map-toy-running-key/`. Accuracy on written-register
questions at 5 passes, 8 / 16 / 32 clauses; chance 0.125; round 4 level 1.000 / 0.989 to 0.998 / 0.933 to 0.973.

| Arm | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Own-state read (control) | 0.146 / 0.126 / 0.114 | 0.123 / 0.124 / 0.134 | 0.326 / 0.302 / 0.308 |
| Softmax read fetch | 0.547 / 0.445 / 0.404 | 0.123 / 0.120 / 0.113 | 0.829 / 0.708 / 0.593 |
| Running key, one decay | 0.960 / 0.870 / 0.770 | 0.116 / 0.117 / 0.128 | 0.116 / 0.117 / 0.128 |
| Running key, spread decays | 0.127 / 0.125 / 0.134 | 0.123 / 0.124 / 0.134 | 0.116 / 0.117 / 0.128 |
| Running key, size-scaled write | 0.116 / 0.117 / 0.128 | 0.116 / 0.117 / 0.128 | 0.116 / 0.117 / 0.128 |

Readings (8 clauses):

- Key overlap is 0.96 to 0.999 in the 11 runs at chance, and 0.13 to 0.54 in the 4 runs above chance. In the
  runs at chance the write gate is shut (0.01 to 0.21).
- Running key: the state gate is never selective (name / other 0.99 / 0.95, 0.36 / 0.35, 0.73 / 0.70 for the
  one-decay seeds). In the one seed that works the gate is fully open, the state is the key of the previous
  token, the X name holds 0.03 of the state at the writer, and the prelude carries the name.
- Softmax read fetch: the read head finds the asked name in 2 of 3 seeds (weight 0.989, 0.994). Those two
  seeds are the ones above chance.
- The control, which read 1.000 / 0.99 / 0.93 to 0.97 in 3 of 3 seeds with the question on the name token,
  reads chance in 2 seeds and 0.33 in one with the answer 3 tokens after the name.
- Free-question accuracy at 5 passes: 1.000 in the collapsed running-key runs (the plain head answers them),
  0.93 to 0.97 in the runs that work.
- All gates pass (finite loss; the tail-0 and oracle checks are tests).

## Verdict

Main prediction: **not supported**. No seed of "running key, one decay" is at the round 4 level on any length.
- "Softmax read fetch below running key": fails, the order is the reverse (middle seed 0.547 / 0.445 / 0.404
  against 0.116 / 0.117 / 0.128).
- "Spread decays below one decay": fails as a difference; both middle seeds are at chance.

## Updated hypothesis

The look-back alone breaks the toy: the round 4 arm goes from 3 of 3 seeds at the full map to none. So the toy
now shows the testbed fault, and the fault is not the form of the fetch. What goes with failure in every arm is
key collapse (overlap near 1) with a shut write gate. A read key taken 3 tokens after the name starts as a
blend that the constant tokens `ASK HAD WAS PERIOD` dominate, so every question reads the map with nearly the
same key, the map output does not depend on the question, and the loss has no reason to keep keys apart. The
running key adds the same common part to the write key. The gate would have to shut on the constant tokens to
remove it, and no arm learned that.

Next test (to plan): the spread term on the keys the map uses (the write key and the read key, centered over
the batch), on this look-back data, for the control, the softmax read fetch and the running key. The centered
score removes the common part by construction, and on the testbed it moved key overlap from 0.8 to 0.17.
