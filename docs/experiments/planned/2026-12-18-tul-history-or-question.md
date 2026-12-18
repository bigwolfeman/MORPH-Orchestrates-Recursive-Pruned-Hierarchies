# Does variable grouping lose the history or the question?

Status: planned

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
