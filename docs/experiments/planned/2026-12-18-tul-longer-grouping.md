# Does learned token grouping need more adaptation time?

Status: planned

## Question

Does the learned split recover held-out reasoning relative to fixed
grouping as both models get up to four times the continuation budget?
Does it do so while still choosing different boundaries?

## Hypothesis

In the first [storage wave](../failures/2026-12-17-tul-context-and-storage.md)
Token H-Net TUL trailed Contextual TUL by 21.29 points on edited
questions. The mean training loss gap fell from about 0.201 in the
first 500 updates to 0.017 in the last 500. The fraction of four-token
splits rose from 73% to 85%. Wolfe expects longer training for a
two-tier H-Net. These two arms test one learned interior boundary
and a fixed outer close at eight. They cannot answer how a fully
learned two-tier hierarchy scales.

## Predictions

1. Main. At 12,000 cumulative continuation steps, the learned arm
   recovers at least ten points of edited accuracy relative to the
   fixed arm compared with the original 3,000-step gap. The anchor is
   zero change in the paired difference on the same documents. Ten
   points is about half the original gap. Use the paired change minus
   0.10 as the signed margin. A positive 95% lower bound supports,
   a negative upper bound opposes, otherwise classify as unresolved.
2. The web loss gap falls below 0.025 nats/token from 0.04684 at
   3,000 steps. A smaller training loss alone cannot support this.
3. The learned policy selects four for at least 90% of web decisions
   at 12,000 steps. Report the full split distribution by domain. If
   it approaches 100%, interpret recovery as evidence for the fixed
   schedule in this model until a variable policy beats it under
   equal work. If the gain survives with more than 10% of web cases
   away from four, retain the learned encoder for further scaling.

If the primary gain is absent, change the representation of a variable
record before spending another multiple of the training budget on it.
If the gain is present with continued variation, train an independently
learned second tier. Intermediate readings are descriptive. Never
promote an intermediate reading to the primary target after seeing it.

## Method

Load the final Contextual TUL and Token H-Net TUL weights from the
first storage pair. Their optimizer states were not in the final
checkpoint. Restart both optimizers identically. Use one 9,000-step
schedule with the same peak rates, 128-step warmup and a linear
cooldown over its second half. The same seed-one mixed source must
replay the parent prefix hash and every previous continuation row
and length before writing the next 9,000 consecutive batches. Keep
the original data exclusion rules. Do not cycle the same saved 3,000
batches. Hash the continuation and compare exact prefixes with the
evaluation web prompts. The same source can naturally repeat text.

Train on the same batches and the same causal policy draws per pair,
on two CUDA streams under the GPU lock and UPS guard. Use bf16 with
the original 0.1 relative compiled-gradient check. Require nonzero
updates in each participating component. Keep Hydra settings and
offline W&B records for preparation, training and evaluation. Preserve
optimizer state between intermediate checkpoints. Stop ahead of the
15:30 Chicago deadline on December 18. If the budget ends early, file
the last completed matched evaluation and leave the primary unresolved.

At 6,000, 9,000 and 12,000 cumulative updates run the same held-out
web and edited and clean 16-hop panels with the same per-document
uniform draws. Report loss, accuracy by answer offset, realized split
frequencies, scored targets, train throughput and peak allocation.
Recompute the accuracy-gap change against the original 3,000-step
panel by resampling paired documents within family and the loss-gap
change by web window. Use 10,000 paired draws and percentile 95%
intervals. The learning curves guide interpretation, not stopping.
This is an extension of two completed models on one seed. It is not a
single uninterrupted 12,000-step training run.
