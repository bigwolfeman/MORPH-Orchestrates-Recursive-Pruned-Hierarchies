# Does the controller follow the words or the budget?

The [two-level model](tul-hierarchy-2026-12-17.md) does both. It uses
local token pairs to decide when to close a record. Yet the same words
almost never trigger a close late in the 128-token budget. When no
record closes, the second controller cannot send one through the loop.

## How much does content matter?

We froze the model that resets its decoder at full revisions. Each
prompt kept its text and random draws. In pairs of independent windows
we exchanged the grouping scores at the same token position, before
applying the quota. A separate comparison exchanged the promotion scores
at the same record number while leaving the grouping intact.

| Controller inputs | Loss, nats per token | Closes in the last 32 tokens | Full revisions there |
|---|---:|---:|---:|
| Intact | 3.83849 | 51 | 51 |
| Exchange grouping scores | 3.89797 | 59 | 53 |
| Exchange promotion scores | 3.84521 | 51 | 43 |
| Constant grouping score | 3.95140 | 424 | 424 |
| Constant promotion score | 3.84793 | 51 | 47 |
| Both constant | 3.96146 | 424 | 424 |
| Trained fixed midpoint | 3.72015 | 4,096 | 2,048 |

Swapping grouping scores increased loss by 0.05948 nats per token.
The paired 95% interval was 0.05162 to 0.06776. Swapping promotion
scores added 0.00672, interval 0.00404 to 0.00938. The difference
was 0.05276, interval 0.04452 to 0.06132. Changing the grouping
also changes the inputs to promotion, so these effects do not measure
the independent value of each layer.

The lower head compares the last two token embeddings. The upper head
compares two adjacent record representations before the cyclic loop.
Both heads influence predictions. This test cannot show that either
head identifies a sentence, a plan or a longer semantic unit.

We used the two mean logits from shard 76, +1.18340 and -2.54135, as
constants. The first increases the odds of a close and the second
reduces the odds of a full revision given a close. Even these constants
sent little work to the last quarter. A constant logit changes the
distribution of the decisions. The exchange is the stronger control.

## What if the same words arrive later in the budget?

Keep the 896 input tokens in order. Delay the first complete budget
after warmup by 0, 32, 64 or 96 tokens. Give the short edge intervals
proportional work. Keep the draw at every token the same. This puts
each position from 640 through 767 in all four budget quarters.

| Decision per token | First | Second | Third | Last |
|---|---:|---:|---:|---:|
| Close a record | 42.80% | 39.00% | 17.65% | 0.35% |
| Full revision | 11.50% | 21.21% | 16.80% | 0.34% |

A change in phase changed at least one of the four closure decisions
at 42.67% of positions. The first and last quarters differed by 42.45
percentage points, interval 41.89 to 42.92. Each **full sequence** used
223 records and 111 full revisions. Work on the common slice varied.
This measures how the budget controls routing. We did not compare
language quality at a shifted phase.

The original shard 76 replay reproduced all 917,504 routing flags
and all 65,536 scored losses exactly. Shard 77 provided 512 new
windows with 768 prompt tokens and 128 targets. The audit reproduced
nine comparisons with 10,000 bootstrap resamples of 256 window pairs.
The [aggregate scores](experiments/results/2026-12-17-separate-token-content-from-the-budget-clock/summary.json)
contain all four physical quarters under each phase.

The [viewer builder](figures/architecture/tul_trace.py) accepts either
a sample file or repeated timings, the StarCoder2 tokenizer and an
HTML output path. The local file
`ignored/experiment-artifacts/tul-overnight-2026-12-17/tul-clock-traces.html`
contains twelve unedited samples for each of five policies. The two
exchanges need donor text and only run under teacher forcing.

## A running budget

Give the grouping controller one credit per token. A close costs four.
Give the promotion controller one credit per close. A full revision
costs two. Each balance can borrow or save the cost of two events.
The controller keeps its balance across prefill and generation.
The rule still settles to an exact total at the known end of the row.

For credit c, limit B and event cost k, the acceptance odds are

```
exp(score) * (B + 1 + c) / ((k - 1) * (B + 1 - c))
```

The rule forces an action at the balance limit or when only one choice
can still meet the final count. At zero score and zero balance the
probabilities are one quarter and one half. During training, each
position defines a transition for every possible incoming balance.
A parallel prefix scan composes these maps. Incremental generation
uses only the current balance. Neither path looks ahead at the words.

A separate scalar implementation matched 73,248 CPU decisions and
forced-choice flags. The largest error in log probability or gradient
was below 4.1e-14. With the web parent and new heads, the CPU cache
matched all 128 tested greedy tokens and actions. This included a
prompt with 192 closes and 97 full revisions. The fixed prompt has
191 and 95. The comparison must count the whole request because the
new scheduler can borrow work across the prompt boundary.

## What changed after training?

We adapted the same web parent for 2,048 updates on the same 33,292,288
targets. Each controller learned from the following 32 token losses.
The test changed the budget rule and its limits together. It kept the
encoder, cyclic order, decoder, seed and update count fixed.

| Training and inference | Loss on shard 78 | First 32 | Last 32 | Closes per 128 | Full revisions per 128 |
|---|---:|---:|---:|---:|---:|
| Fixed midpoint | 3.63962 | 3.6431 | 3.6360 | 32.00 | 16.00 |
| Block quota | 3.76223 | 3.7105 | 3.8559 | 32.00 | 16.00 |
| Block weights with running budget | 3.76937 | 3.7690 | 3.7812 | 30.13 | 16.00 |
| Trained running budget | 3.67825 | 3.6686 | 3.7367 | 30.00 | 13.66 |

The running model saved 0.08398 nats per token against the block
model. The paired 95% interval was 0.07405 to 0.09450. The last
quarter gained 0.07739 more than the first, interval 0.05229 to
0.10261. Simply switching the block weights to the running schedule
gave no clear gain. The fixed midpoint still won by 0.03863 nats per
token, interval 0.03398 to 0.04343. These comparisons use 512 paired
windows and 10,000 bootstrap draws. All requests used the same total
work counts. Individual continuations did not.

### A controller can stop learning

A resume after a host-load stop failed a guard on the grouping head.
Its gradient was zero. The first resumed batch had 4,165 nonzero
incoming derivatives, but every raw score exceeded the upper clamp
of six. Even the lowest was 6.30. We left the rule in place. We
instrumented the restart to require the exact derivative through
the clamp, a live incoming signal and no unexplained zero gradients.

| Controller | Nonzero signals arriving | Passed through the clamp | Batches with no live gradient |
|---|---:|---:|---:|
| Grouping | 2,128,283 | 6,775 | 27 of 512 |
| Promotion | 1,630,261 | 1,630,261 | 0 of 512 |

Those are counts of positions in the last 512 updates. They do not
measure gradient magnitude. The observed derivatives matched the
analytical derivatives throughout. The audit cannot locate the first
batch on which the lower head saturated.

On held-out text **99.83% of grouping scores exceeded the cap**.
The grouping head nearly always wanted to spend. The budget then
decided when it could. Across full rows 93.61% of intervals between
closes were four tokens long. Only 27.43% of intervals between full
revisions were eight tokens long. Their fifth and 95th percentiles
were four and sixteen. The upper scores stayed inside the clamp.

The model recovered much of the fixed schedule's quality while the
lower policy lost most of its variation. The original block model's
content dependence cannot establish content dependence in these
new weights. We need a trained comparison with fixed grouping and
a learned promotion policy.

### What did 128 sampled tokens cost?

| Trained model | Whole request ms | First token ms | After prefill ms |
|---|---:|---:|---:|
| Fixed midpoint | 491.23 | 165.79 | 335.99 |
| Block quota | 548.79 | 200.87 | 350.47 |
| Running budget | 480.55 | 173.51 | 315.52 |

These are medians of per-prompt medians on the same twelve prompts,
batch one, eager cached generation on the 5090. The timing audit
kept 34 of 36 complete sets outside the one-second guard around
host pauses. All 108 requests repeated the same sampled IDs and
decisions for each prompt and model. The paired mean for running
minus fixed was -12.92 ms, interval -20.02 to -7.35.

In the sampled continuations the running model used 30 closes and
13 or 14 full revisions. The fixed model used 32 and 16. The running
model had already done more work at prefill. On the scored panel,
the final full revision came an average of 23.23 positions before
the last prediction. The short request may favor a scheduler that
already knows when it can stop.

The [aggregate results](experiments/results/2026-12-17-replenish-the-revision-budget/summary.json)
and [timing audit](experiments/results/2026-12-17-replenish-the-revision-budget/timing-audit.json)
include the full quarter breakdown and unfiltered times. The local
viewer at
`ignored/experiment-artifacts/tul-overnight-2026-12-17/tul-running-traces.html`
shows the two balances after each decision. The three policies
generate independently from the same prompt.

### Reproduction limits

The single training seed limits attribution. The CPU guard stopped
several runs. Training resumed from steps 512 and 1,536. Learning
rates and work counts matched the repeated intervals. The largest
difference between logged mean losses was 0.00132 nats per token.
The share of eight-token revision intervals differed by up to 4.55
percentage points on overlapping logs. The source of this numerical
drift is unresolved. The final model uses one complete checkpoint
lineage. On its GPU cache test, fp32 matched all 128 greedy tokens
and routing decisions. Bf16 changed one greedy choice and no decisions.

The Parcae checkout and model source are listed in the
[preceding report](tul-hierarchy-2026-12-17.md#reproduction).
The score exchange plan was `68106af` and its filing was `7eb0627`.
The running budget plan was `13673a2`, with amendments in
`061e081` and `64e8f1b`. Its filing was `e957353`. Raw data,
checkpoints and sampled text stay local.
