# Does variable grouping lose the history or the question?

Status: supported

## Question

Which part of the learned schedule accounts for the loss of edited
answers? Does forcing the original grouping on earlier facts recover
more answers than forcing it around the question?

## Hypothesis

Integrated TUL lost 21.39 points against Broad TUL. The cost for an
early answer was 26.37 points, versus 16.41 points for a late one.
A single split tends to land at four. Across many earlier facts even
a moderate rate of shifts can damage an ordered chain. I expect the
damage to accumulate in the history. The query may also benefit from
seeing an intact four-token question.

## Predictions

1. Main. With Integrated TUL weights fixed, the earlier-history repair
   improves edited accuracy at least ten points more than the local
   question repair. The numerical anchor is zero difference in correct
   answers on exactly the same 1,024 targets. Ten points is roughly half
   the deficit in the matched training comparison. The directional test
   is the 95% interval for the paired difference against zero.
2. Replacing all variable splits recovers at least half the original
   21.39-point deficit. The anchor for this recovery is the separately
   trained Broad TUL on these exact edited fixtures.
3. The earlier-history advantage has the same sign in Token H-Net TUL,
   whose corresponding gap to Contextual TUL was 21.29 points. Compare
   with the independently trained Random Boundary TUL and Integrated
   Duplex TUL as descriptive checks.

## Method

This is a surgical use of frozen checkpoints. Training the competing
architectures came first. Reuse the same mixed models, seeds, data and
stored per-document random draws. No controller update, selection of
examples, retraining or change to the publication count is allowed.

Take each question's start from its fixture. Use the eight-token span
containing that start as the first local span. Earlier spans are the
history. Through the answer, apply each of four choices. Keep all
original actions, force earlier spans to split at four, force local
spans to split at four, or force all spans to split at four. An offset
two answer may occur in the next span after the question. Include it in
the local part. Right padding and later spans cannot affect that answer.
The policy observes the token stream independently of the selected
boundaries. Require identical draws and exact replay of the original
answer IDs' correctness and loss. Require exact original split choices
outside the intervention. Require the same active count, all six passes,
no suffix effects and identical results for unchanged actions.

Use the full 256 documents per family, both worlds and both heads, with
the original whole-vocabulary greedy scoring. For the primary statistic
subtract edited accuracy on local repair from edited accuracy on history
repair. Resample entire documents with their two answers within family
10,000 times, using the original validation seed. Report percentile
95% intervals, clean scores, both offsets, answer loss and how many
decisions actually changed. Use matched fp32 score arithmetic on bf16
model outputs. Record full Hydra settings and offline W&B under the
same 5090 lock, UPS limits and December 18 cutoff.

If the primary lower bound exceeds zero, protect the record representation
of earlier commitments before investing in a more sophisticated last-word
trigger. If the upper bound is below zero, prioritize the query intake
and the timing of its decoder condition. If unresolved, or if forcing all
splits fails to recover half the loss, design the next training comparison
around how boundaries change the learned representation. Do not repeat
this intervention on slightly different cuts. This test uses fixture
locations offline. It does not define a deployable policy or separate
pooling from timing inside each affected part.

## Results

Supported. On Integrated TUL the history-only repair beat the
question-only repair by 12.70 percentage points [9.77, 15.53].
The directional interval excludes zero. The point estimate exceeds
the ten-point prediction. Its lower bound does not exceed ten.

| Trained model | Original | Earlier facts fixed | Question region fixed | Both fixed |
|---|---:|---:|---:|---:|
| Integrated TUL | 66.50% | 79.88% | 67.19% | 81.15% |
| Token H-Net TUL | 64.65% | 80.08% | 65.62% | 81.54% |
| Random Boundary TUL | 33.50% | 67.58% | 34.86% | 69.14% |
| Integrated Duplex TUL | 64.94% | 80.37% | 66.31% | 81.54% |

Each entry is edited accuracy over 1,024 answers. Replacing all
variable splits on Integrated TUL recovered 14.65 points [11.72, 17.48],
about 68% of the 21.39-point gap to Broad TUL. The history-only
advantage was 14.45 points [11.62, 17.38] on Token H-Net TUL,
32.71 [29.10, 36.23] on Random Boundary TUL and 14.06 [11.13, 16.99]
on Integrated Duplex TUL. Both secondary predictions held.

Earlier repair changed 4.28 splits per edited Integrated TUL example
on average. Local repair changed 0.23. These counts compare the
selected positions in spans through the answer. They include a split
in the answer span even if it occurs too late to affect that answer.
The intervention sizes differ. This is an estimate of total recoverable
damage in each region. It does not rank individual boundaries.

The run `cd9q72gu` exited zero. The original score arrays reproduced
exactly. A separate audit checked 16 paired intervals, 48 edited
outcome metrics and four original accuracies against the [aggregate
file](../results/2026-12-18-tul-history-or-question/summary.json).
Recomputing the original fp32 loss averages in float64 moved a value
by at most 0.00000030 nats. See the [intervention code](../../../lab/tul_stores/locate.py).

## Verdict

Supported for the total effect of earlier facts under the trained
schedules. This is a downstream intervention on the same model and
documents. The answer positions were used offline. Neither the
question location nor the future actions are available to a live
decoder.

## Updated hypothesis

Separate the representation published for later use from the timing
of a decoder refresh. Preserve addressable evidence while allowing the
mouth to continue on an older thought. Check [longer training](../successes/2026-12-18-tul-longer-grouping.md)
before concluding the problem persists with additional adaptation.
