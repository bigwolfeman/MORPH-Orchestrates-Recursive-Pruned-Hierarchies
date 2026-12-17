# Does the controller follow the words or the budget?

The [two-level model](tul-hierarchy-2026-12-17.md) does both. It uses
local token pairs to decide when to close a record. Yet the same words
almost never trigger a close late in the 128-token budget. When no
record closes, the second controller cannot send one through the loop.

Two results change the next design. The [short-request speed gain](#does-the-speed-gain-survive-a-longer-request)
reverses at the same token inside a longer generation. In a separate
[matched mixed test](#does-an-eight-token-decoder-lose-long-hop-reasoning),
the eight-token decoder retained long-hop reasoning with every
four-token record active. Keep that comparison separate from the web
models. The running-budget model has no measured long-hop result.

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

## Does the speed gain survive a longer request?

No. Timing through token 128 changed direction when we generated 256
tokens. We tested both lengths on the same 12 prompts. Each sample
used the same random draws through token 128. We synchronized after
that token in both lengths. The long requests then produced all 128
additional tokens.

| Schedule and request length | Through 128, ms | Complete, ms | Full revisions through 128 |
|---|---:|---:|---:|
| Fixed 128 | 490.91 | 490.91 | 16 |
| Running 128 | 483.06 | 483.07 | 13 |
| Fixed 256 | 492.51 | 823.39 | 16 |
| Running 256 | 510.17 | 824.99 | 16 |

Table entries are medians of per-prompt medians. On the short
requests, the paired mean difference for running minus fixed was
-7.24 ms, interval -13.21 to -0.05. On the first 128 tokens of the long
requests it was **+17.33 ms**, interval 10.44 to 24.03. The complete
256-token comparison was unresolved at +2.99 ms, interval -3.29 to
9.71. We retained 29 of 36 timing sets and all twelve prompts.
Including the sets near supervisor pauses gave the same change in sign.

The first 128 outputs of the long running requests got 2.58 additional
full revisions on average, interval 2.33 to 2.83. With the same forced
words, loss on positions 97 through 128 fell by 0.08081 nats per token.
The interval was 0.07010 to 0.09184. At fixed timing the difference
was 0.00003 and its interval included zero. This comparison extended
the existing 512 windows on shard 78. It is a check on the endpoint,
not an independent panel.

| Loss, nats per token | Fixed | Running | Extra loss for running |
|---|---:|---:|---:|
| All 128 of a 128-token request | 3.63962 | 3.67825 | 0.03863 |
| First 128 of a 256-token request | 3.63975 | 3.65798 | 0.01823 |
| All 256 of a 256-token request | 3.64350 | 3.67275 | 0.02925 |

At the end of the long request the running model again ran short of
work. Loss on tokens 225 through 256 was 3.75720 against 3.65042
for fixed. The known end changes the computation before reaching it.

### When did the text change?

For all twelve running prompts, increasing the requested length changed
a routing decision before a token between 105 and 117. The first changed
token was between 106 and 127. On the fixed model every prompt kept
identical routing and token IDs through token 128. Each of the four
requests per prompt repeated identically across three trials.

In prompt 04 the first action changed before token 105. The first
different token followed at 106. The short request sampled "the" and
the long request sampled "measured". The example shows a branch caused
by a change in the allowed computation. It cannot tell us whether the
previous latent held multiple plans.

The side-by-side viewer is local at
`ignored/experiment-artifacts/tul-overnight-2026-12-17/tul-endpoint.html`.
To rebuild it, give [tul_endpoint.py](figures/architecture/tul_endpoint.py)
the local timings.json, StarCoder2 tokenizer.json and an HTML path.
The [paired audit](experiments/results/2026-12-17-continue-through-the-budget-end/timing-audit.json)
contains both timing panels, work counts and loss differences.

The first parity check tried to reuse a cache across precisions and
stopped. The rerun used separate caches. Across the four fp32 checks
all 768 tested actions and greedy tokens matched. Bf16 changed seven
greedy choices and no routing decisions. Parcae plan `5a47cf5` and
filing `5fdbd48` record the comparison.

### Design choice

Drop the terminal count constraint in the next streaming test. Carry
the running balance across calls and charge any net debt at the end
of measurement. Check that changing only the stop limit leaves earlier
decisions and words unchanged. Compare a fixed four-token grouping
with learned promotion against the fixed midpoint. Measure both cost
and quality with the same preceding state.

## Does an eight-token decoder lose long-hop reasoning?

It can retain it. The key comparison trained two schedules from the
same mixed parent on the same 3,000 further updates and 23,273,012
targets. Both reset the decoder every eight tokens and change its
condition after four. Both use four-token input records.

- **Temporary midpoint** leaves alternate records at their initial
  representation in history. It uses a six-pass temporary query at
  one midpoint in four and a one-pass correction at the others.
- **All active** gives every record six cyclic passes. Later records
  can read the earlier revisions in cyclic order.

The [earlier mixed control](tul-hierarchy-2026-12-17.md#can-extra-midpoint-work-preserve-long-hop-reasoning)
compared adapted weights against an original parent with a different
training history. Here the original parent is only a reference.
The two trained rows isolate the combined schedule change from extra
training and decoder cadence.

| Edited 16-hop accuracy | Chains at offset 2 | Aliases at offset 2 | Chains at offset 6 | Aliases at offset 6 |
|---|---:|---:|---:|---:|
| Original parent | 91.41% | 63.67% | 94.92% | 73.83% |
| Trained temporary midpoint | 25.39% | 26.17% | 23.44% | 25.39% |
| Trained all active | **95.70%** | **77.73%** | **95.31%** | **85.16%** |

The edit changes the second link. The model chooses greedily from
the whole vocabulary. Each cell has 256 answers, two per document.
Offset two is the primary comparison. The question receives six
passes and the mouth starts at the same position in both trained
models. At offset six the answer can also depend on the current
midpoint readout.

At offset two, all active saved 1.89488 nats per answer, paired 95%
interval 1.68167 to 2.10655. Accuracy increased by 60.94 percentage
points, interval 56.64 to 65.23. We averaged the two answers per
document, gave both families equal weight and resampled within family
10,000 times. Offset six gained 65.82 points, interval 61.52 to 70.12.

| Matched mixed model | Web loss | Request ms | After prefill ms | Cache bytes |
|---|---:|---:|---:|---:|
| Temporary midpoint | 4.65427 | 467.74 | 324.34 | 7,344,743 |
| All active | 4.62145 | 492.21 | 372.10 | 12,846,679 |

The web loss change was only 0.03282 nats per token despite the large
difference in reasoning. Compare within the mixed study, which uses
different weights and data from the web scheduler tests above.

All active cost an extra 26.15 ms per request, interval 24.27 to
28.33. After prefill it cost 48.68 ms more. Its first token arrived
21.47 ms earlier. These are paired mean differences over the prompt
medians. The audit kept 34 of 36 sets and all twelve prompts. The
[full scores](experiments/results/2026-12-17-match-mixed-training-with-all-records-active/summary.json)
and [timing audit](experiments/results/2026-12-17-match-mixed-training-with-all-records-active/timing-audit.json)
include the clean cases, unfiltered results and bootstrap intervals.

The original trained control reproduced its stored scores exactly.
The all-active training recovered from four host guard stops. All 33
overlapping log entries agreed on loss and learning rate. Each model
matched all 128 tested fp32 cache choices. Bf16 changed four greedy
choices on all active. Parcae plan `d440fe3` and filing `3935462`
record the run. The last complete all-active weights are local in
`ignored/experiment-artifacts/tul-overnight-2026-12-17/tul-policy-active5/final.pt`.

### Where to spend the next comparison

Preserve the full cyclic history as the reasoning reference. The
results rule out extra training and the eight-token reset alone as
explanations for the collapse. They cannot separate the extra passes,
the ranks of the records in the cycle, the gradients or which version
enters memory.

First hold the decoder condition and actual cyclic work fixed at the
point of a write. Vary only whether **later** reads see that revision
or its earlier representation. Score later edited answers, including
the first half of the next decoder span. This would test what future
predictions lose when a write is omitted. In parallel design work,
keep fixed input grouping and allow the decoder to choose when it
needs a new condition. Charge all history updates and compare against
ordinary autoregressive generation before claiming a compute win.
