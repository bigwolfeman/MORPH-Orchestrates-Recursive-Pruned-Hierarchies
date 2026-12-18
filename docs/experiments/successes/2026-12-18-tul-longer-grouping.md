# Does learned token grouping need more adaptation time?

Status: supported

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

## Results

The gap on edited questions shrank by **15.23 percentage points**
[11.52, 18.95]. Subtracting the ten-point target leaves +5.23
[1.52, 8.95]. The learned arm still trailed the fixed arm by 6.05
points [3.61, 8.59] at the end. The intervals cover document
sampling within this training seed.

![Held-out curves for both models](../../figures/tul-learning-2026-12-18.png)

Each cell with two values lists Contextual TUL first and Token H-Net
TUL second. Offsets two and six refer to the answer position inside
the eight-token span. All reasoning cases use 16 hops.

| Total updates | Web nats per token | Clean accuracy, % | Edited accuracy, % | Edited at two, % | Edited at six, % |
|---:|---:|---:|---:|---:|---:|
| 3,000 | 4.62092 / 4.66776 | 86.62 / 65.33 | 85.94 / 64.65 | 84.18 / 57.23 | 87.70 / 72.07 |
| 6,000 | 4.67882 / 4.72042 | 89.16 / 77.25 | 89.65 / 79.39 | 87.11 / 73.63 | 92.19 / 85.16 |
| 9,000 | 4.60631 / 4.64421 | 89.45 / 82.91 | 89.84 / 82.52 | 86.72 / 77.34 | 92.97 / 87.70 |
| 12,000 | 4.49817 / 4.53328 | 92.48 / 86.52 | 91.60 / 85.55 | 88.48 / 79.10 | 94.73 / 91.99 |

The web gap shrank by 0.01173 nats [0.00753, 0.01582]. The remaining
0.03511 [0.03139, 0.03891] missed the 0.025 target. Both models
lost ground on web text after restarting their optimizers. Both
eventually beat their own 3,000-step losses.

### What the learned policy did

Percent of decisions by interior split. Every span also ends at
eight. A close at six leaves two tokens before the next close.
The fixed model always chose four. Web counts cover the 8,192 scored
spans. Each reasoning panel includes 36,352 fully decidable spans
before the answer across both queried heads. We exclude the initial
fixed span on those questions. Head traces share documents and draws.

| Updates | Panel | Two | Three | Four | Five | Six |
|---:|---|---:|---:|---:|---:|---:|
| 3,000 | Web | 6.95 | 12.59 | 64.88 | 10.88 | 4.71 |
| 6,000 | Web | 4.72 | 8.22 | 63.32 | 13.60 | 10.14 |
| 9,000 | Web | 3.86 | 6.58 | 59.85 | 14.81 | 14.90 |
| 12,000 | Web | 3.71 | 6.19 | 58.35 | 15.33 | 16.42 |
| 3,000 | Clean | 1.46 | 8.59 | 87.61 | 1.44 | 0.90 |
| 6,000 | Clean | 0.75 | 8.08 | 88.74 | 1.46 | 0.98 |
| 9,000 | Clean | 0.57 | 6.27 | 90.22 | 1.47 | 1.47 |
| 12,000 | Clean | 0.54 | 5.96 | 90.55 | 1.41 | 1.53 |
| 3,000 | Edited | 1.46 | 8.56 | 87.63 | 1.45 | 0.90 |
| 6,000 | Edited | 0.75 | 8.07 | 88.74 | 1.46 | 0.98 |
| 9,000 | Edited | 0.57 | 6.31 | 90.19 | 1.46 | 1.47 |
| 12,000 | Edited | 0.53 | 5.97 | 90.56 | 1.41 | 1.53 |

The third prediction missed. The four-token fraction on web text fell
6.53 points [-7.45, -5.59]. The 85% rate in the original rationale
came from mixed training. The original policy on the held-out web
panel chose four on 64.88% of spans. On edited questions the same
fraction rose from 87.63% to 90.56%. These are different input
distributions. These measurements cannot establish that each specific
choice helped the recipient document.

### Exposure and checks

[Stream preparation](../../../lab/tul_long/stream.py), offline W&B
`pfnpntp5`, reproduced the parent digest and all 24,000 prior rows.
The next 72,000 rows contained zero exact matches to the tested prompt
prefixes. The [paired training job](../../../lab/tul_long/train.py)
`q8lboz2i` exited zero with 69,853,516 fresh targets per arm. Together
with 23,273,012 prior targets this gives 93,126,528 scored targets over
98,304,000 continuation positions per arm. Both start from an already
trained parent. The fresh pair processed 12,033 input positions per
second combined during training, including guard pauses inside those
steps. Peak training allocation was 11.47 GiB. The compiled gradient
errors were 0.01536 and 0.03031 against a 0.1 ceiling. All watched
components changed.

The [evaluation](../../../lab/tul_long/quality.py) used the original
held-out panels and draws at each checkpoint. The [audit](../../../lab/tul_long/audit.py)
checked the stream digest, score and decision archives, baseline,
target counts, split frequencies, accuracy, paired intervals and job
completion. It returned `Checked [6000, 9000, 12000] supported`.
The [summary](../results/2026-12-18-tul-longer-grouping/summary.json)
contains all counts, checkpoint comparisons and source digests. The
private runs live under `ignored/experiment-artifacts/2026-12-18-tul-longer-grouping/`.

## Verdict

Supported for the preregistered recovery of edited accuracy. Both
secondary predictions missed. Longer adaptation reduced the gap
while the learned schedule continued to vary. The models still execute
two six-pass records per complete span. No timing advantage follows
from these results.

## Updated hypothesis

The useful time between corrections may differ from the useful time
between full revisions. Keep the learned encoder. Test [two learned
stages](../planned/2026-12-18-tul-two-learned-stages.md) against each
single learned stage and a fixed pair. Measure how much the chosen
boundaries matter within a domain by exchanging realized traces
between paired web windows. Test each arm over the full training
budget. A stronger short-run baseline alone cannot answer the scaling
question.
