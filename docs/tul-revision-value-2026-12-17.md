# When has a thought stopped helping?

After four committed tokens, measure how much more the decoder
would gain by revising. Separately measure how much later questions
would lose if they could no longer read that revision. The same
decision need not answer both questions.

[WhiteMatter](references/paper-notes/whitematter-2608-18486.md)
separates the output of the current position from its contribution
to the future cache. We borrowed its cyclic schedule. Our TUL loop
also carries each record's state from one pass to the next. We cannot
use the paper's prefill convergence criterion as a stopping rule.

The disagreement signal helps allocate readouts on web text. On
edited questions, it misses more than half the answers that need a
fresh condition. The current recommendation is to price a revision
over several future tokens and keep the full cyclic history.

![On web text the largest disagreement quartile benefits most. Edited answer accuracy rises sharply at passes five and six for both paths.](figures/tul-revision-value-2026-12-17.png)

## How valuable is a revision right now?

Use the frozen [all-active mixed checkpoint](tul-running-budget-2026-12-17.md#does-an-eight-token-decoder-lose-long-hop-reasoning).
Every eight-token span starts with the normal six-pass condition.
The small decoder sees four real tokens. At that point we can hold
the original condition or supply a revised condition. We score the
next four tokens under each choice. We keep the decoder's first four
predictions and the six public versions of every record unchanged.

| What the decoder receives after token four | Loss, nats per late token |
|---|---:|
| Initial thought again | 4.50106 |
| First pass | 4.52588 |
| Second pass | 4.41610 |
| Fifth pass | 4.40571 |
| Sixth pass | 4.40573 |

The first pass alone was worse than keeping the initial thought. The
second pass closed most of the gap. This model trained on the sixth
pass. The [earlier separately trained one-pass correction](tul-unpack-2026-12-16.md)
had different weights and a different read path.

### A decision before token five

Ask the old condition and the first pass to predict token five. Measure
the Jensen-Shannon divergence between those two distributions. Neither
sees token five. A separate score uses cosine distance between the two
decoder states immediately before the vocabulary projection.

We fixed the threshold at each span index using the median score on
128 calibration windows. The other 384 windows supplied 6,144 spans
on web shard 79. The comparison uses the exact expected loss of
randomly permuting the same decisions within each span index and
quartile of surprise on the four committed tokens. The random
comparator knows the number selected in each bin. The actual decision
uses only the current prefix and the previously fixed threshold.

| Signal and fallback | Policy loss | Matched random loss | Saving, paired 95% interval |
|---|---:|---:|---:|
| Distribution disagreement, hold | 4.44243 | 4.45381 | 0.01138 [0.00751, 0.01507] |
| Distribution disagreement, first pass | 4.45366 | 4.46508 | 0.01143 [0.00751, 0.01522] |
| Hidden-state distance, hold | 4.44187 | 4.45325 | 0.01138 [0.00766, 0.01491] |
| Hidden-state distance, first pass | 4.45468 | 4.46672 | 0.01204 [0.00775, 0.01635] |

The primary rule selected 3,055 of 6,144 revisions. Using the sixth
pass instead of holding saved 0.11792 nats per token on selected spans
and **0.07300 even on the spans it skipped**. Gains by disagreement
quartile were 0.07638, 0.06959, 0.08781 and 0.14909. High disagreement
helps prioritize. Low disagreement does not certify that a revision
has no value. These data only cover one possible decision point.

The hidden-state comparison avoids a second full-vocabulary projection.
It still needs a first-pass candidate and a second decoder evaluation.
We did not measure a speedup. All branches ran with every record active.

## What needs to survive in memory?

Separate two paths on the edited 16-hop tasks. At offset two the
answer arrives before the current midpoint. At offset six the
midpoint input contains the question. We run both interventions
without changing the order, the number of passes or the observed words.

- Change only the condition the decoder receives at the midpoint.
  Keep all six versions available for later cyclic queries.
- Preserve the original midpoint condition, but let later queries
  see only earlier keys and values at midpoint records. Continue
  the local recurrence, and let changed reads propagate forward.

| Edited greedy accuracy | Chains at offset 2 | Aliases at offset 2 | Chains at offset 6 | Aliases at offset 6 |
|---|---:|---:|---:|---:|
| Six passes throughout | 95.70% | 77.73% | 95.31% | 85.16% |
| Hold midpoint condition | 95.70% | 77.73% | 0.39% | 0.00% |
| First-pass condition | 95.70% | 77.73% | 0.78% | 1.17% |
| First-pass public memory | 23.83% | 24.22% | 95.31% | 83.98% |

Keeping only the first public version increased offset-two answer
loss by 4.88260 nats, interval 4.50533 to 5.25481. Accuracy fell
62.70 percentage points, interval 58.01 to 67.19. On web text, late
loss moved from 4.40573 to 4.40818. A small change in web loss can
hide a large failure on an ordered task.

The offset-six memory branch deliberately restores the intact
midpoint condition, including what it read from the original history.
Its high accuracy is a control. It cannot establish that the earlier
memory was dispensable. These interventions affect all eligible
midpoints, so they also cannot identify which single record to skip.

## At what pass can we stop?

The follow-up measured every intervening depth on the same weights and
fixtures. Each column below pools the two equally sized families. The
columns have different answer positions. Compare each against its own
six-pass result. The pass number describes what a reader can see.
All six passes still ran.

| Last pass available | Later read, offset 2 | Immediate readout, offset 6 |
|---|---:|---:|
| One | 24.02% | 0.98% |
| Two | 24.80% | 19.73% |
| Three | 25.39% | 23.83% |
| Four | 39.26% | 26.17% |
| Five | 71.09% | 73.44% |
| Six | 86.72% | 90.23% |

Even the fifth to sixth pass mattered. Holding publication at five
increased answer loss by 1.08133 nats, interval 0.82918 to 1.34483.
Holding the immediate readout at five increased answer loss by
1.16662 nats, interval 0.90165 to 1.44109. The small fifth-to-sixth
difference on web text gives a poor guide to the consequence of
making this change on a chain.

## The next word can hide the decision

We applied both thresholds from the web calibration windows to the
question-bearing midpoint. Each uses the absolute span index modulo
sixteen. There was no fit on reasoning examples.

| Rule at offset six | Full readouts selected | Correct edited answers |
|---|---:|---:|
| Always hold | 0/512 | 1/512 |
| Next-token disagreement | 221/512 | 195/512 |
| Hidden-state distance | 512/512 | 462/512 |
| Always revise | 512/512 | 462/512 |

The distribution rule missed 267 of the 461 targets that the full
condition got right and holding got wrong. Its accuracy was 38.09%
against 90.23% for the full condition. The gap was 52.15 percentage
points, interval 46.48 to 57.62. Hidden-state distance called for
revision on every question. It does not yet distinguish which
questions can use a shorter computation.

A concrete feature of these fixtures suggests a reason to look beyond
the next token. The two tokens before every answer are **" It"** and
**" is"**. In both families the probe asks whether two distributions
agree about the first of those tokens. The answer that distinguishes
the two edited worlds comes two tokens later.

```text
Read the question    Choose a condition    Predict " It"    Predict " is"    Predict the answer
                            ↑                    ↑                                   ↑
                         decision           cue examines                         task scored
```

The [delay study](tul-readout-policy-2026-12-17.md#why-waiting-can-hurt)
tested this explanation. The first word is constant across examples,
yet the old condition often assigns it very low probability. A rule
that compares hold with pass one can miss the value of pass six.

## Small changes to the next wave

1. Keep every cyclic write available. Use the current and the corrected
   decoder states to estimate the benefit of revising over the next
   few commitments. Price the extra computation against holding or
   making a cheap correction. Do not let the stopping length decide.
2. Before training a controller, vary how far the decisive word lies
   beyond the decision. Use the same facts and include similar prompts
   with a predictable answer. Compare against position, surprise and
   the question format. A useful signal needs to rank decisions within
   a task, not just recognize a question.
3. Keep publication as a separate experiment. A candidate may stop
   feeding revisions to the decoder while still owing the next query
   a useful state. Test a cheaper approximation with the later-answer
   intervention before claiming that it saves work. Charge any delayed
   write, extra readout and silent hop.

We have measured the value of a revision at a fixed midpoint. We have
not learned a variable thought lifetime, demonstrated semantic planning
or reduced end-to-end generation cost in these tests.

## Evidence

The [midpoint results](experiments/results/2026-12-17-when-does-a-thought-need-revision/summary.json)
include the two decision rules and held-out quartiles.
The [depth results](experiments/results/2026-12-17-when-can-a-midpoint-stop/summary.json)
include individual families, clean and edited worlds and paired
intervals. To rebuild the figure, give
[plot_tul_revision_value.py](figures/architecture/plot_tul_revision_value.py)
those two JSON files in that order, then a PNG output path.

The local Parcae checkout and pinned model source are listed in the
[earlier reproduction notes](tul-hierarchy-2026-12-17.md#reproduction).
The first plan and filing are `9251ea7` and `9e72fc1`. The follow-up
plan and filing are `305e3d5` and `767082d`. Both used the same
seed-one all-active checkpoint on one 5090. This is a transfer check
on existing reasoning fixtures, not replication across training seeds.

The cache check reproduced 128 fp32 greedy tokens and differed on two
bf16 tokens. Intermediate incremental decoder conditions matched within
1.50e-7. The checks changed unseen suffixes and verified actual versions
in the public memory. Separate audits reconstructed the five principal
midpoint comparisons and all 52 depth intervals. Web intervals resample
complete windows. Reasoning intervals resample documents within family
after averaging both affected questions. Each uses 10,000 draws.
Private inputs, 24 web samples and raw score arrays remain local.
