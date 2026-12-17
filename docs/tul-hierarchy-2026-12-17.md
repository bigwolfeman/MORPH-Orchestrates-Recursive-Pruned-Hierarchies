# What should a learned token boundary change?

Let the decoder keep its recent words until a full cyclic revision
provides a new state. With that rule, learned grouping beat random
grouping on held-out text. Resetting every eight outputs reversed the
result. Fixed four-token records still won on loss and request time.

The two learned decisions are **when to close a record** and **which
records to revise in depth**. Closing a record can correct the next
prediction without clearing the decoder. A full revision also changes
what later loops can retrieve. The experiment fixes the number of
each kind of event. It does not show that the model learned sentence
or paragraph boundaries.

The [next comparison](tul-running-budget-2026-12-17.md) tests the same words under four budget phases, then replaces the block quota.

## When should the decoder reset?

Studies F, H and I crossed two ways to place boundaries with two ways
to reset the small token decoder, called the mouth. Each model trained
under its own schedule. The fixed reference closes every four tokens,
corrects once at the midpoint and does a full revision every eight.
All five used the same web parent, seed one, 2,048 updates and
33,292,288 scored training targets. Each 128-token continuation used
32 records and 16 full revisions of six cyclic passes each.

Study I scored the same 65,536 targets in 512 disjoint windows of web
shard 76. Lower loss is better. The first position is the first token
of each original eight-token span, even when the reset moved.

| Selection | Decoder reset | Loss, nats per token | First position | Request, ms | After prefill, ms |
|---|---|---:|---:|---:|---:|
| Fixed midpoint | Every eight, also a full revision | 3.66428 | 3.578 | 487.00 | 335.46 |
| Learned | Every eight | 4.23343 | 6.227 | 506.01 | 348.54 |
| Random | Every eight | 4.20210 | 6.406 | 502.92 | 344.28 |
| Learned | At full revision | 3.79085 | 3.810 | 540.03 | 348.42 |
| Random | At full revision | 3.81601 | 3.830 | 510.39 | 342.94 |

I predicted that random placement would beat learned placement with
resets at full revisions. It lost by 0.02516 nats per token, paired
95% interval 0.01691 to 0.03369. With periodic resets, learned placement
lost by 0.03133, interval 0.01825 to 0.04401.

Moving the reset saved 0.44258 for learned routing and 0.38609 for
random routing. The random arms made identical routing decisions
on every scored window. This isolates the effect of training and using
a different reset rule under the same grouping. The learned arms
could also change their grouping. The best learned model still lost
to the fixed midpoint by 0.12657, interval 0.11464 to 0.13895.

![Loss at each original position and full revisions by quarter. Periodic resets show a large spike at position one. The learned controllers spend almost nothing at the end.](figures/tul-hierarchy-2026-12-17.png)

### Where the advantage disappears

The learned model with resets at revisions used only 41 of 8,192 full
revisions in the last 32 tokens. Its base probability already accounted
for the remaining budget. Learned scores could still exhaust it early.

| Outputs | Mean full revisions per window | Learned loss | Random loss | Fixed loss |
|---|---:|---:|---:|---:|
| 1 to 32 | 3.71 | 3.747 | 3.823 | 3.678 |
| 33 to 64 | 6.78 | 3.723 | 3.819 | 3.658 |
| 65 to 96 | 5.43 | 3.805 | 3.809 | 3.661 |
| 97 to 128 | 0.08 | 3.888 | 3.813 | 3.660 |

The counts are for learned placement. Both variable schedules reset at
full revisions. This breakdown describes the observed losses. We did
not measure latency within each quarter or establish that reallocating
work alone would improve the last quarter.

Study F first exposed the problem on shard 74. With periodic resets,
only 27.61% of the learned decoder resets coincided with a record.
The decoder could forget recent words before the loop received them.
Learned loss was 4.24551 against 4.19891 for random and 3.67511 for
fixed. A power guard stopped the random arm. It resumed at step 1,536.
Routing statistics matched on all 22 overlapping log rows. The largest
loss difference was 0.0000685. Its source remains unresolved.

On shard 75, study H reduced learned loss from 4.20090 to 3.73765 by
training with resets at full revisions. At the first old position the
gain was 2.44324. Does the decoder still use the latent after the first
few words? Exchanging only the current condition with another prompt
raised loss by 0.48356 on 971 eligible late predictions across twelve
prompts. The paired interval was 0.37599 to 0.63678. The original
decoder history stayed intact for subsequent predictions. This shows
continued use of the latent. It does not establish advance planning.

### What generation cost

One RTX 5090 generated 128 tokens after a 768-token prompt at batch
one. Eager execution included routing, cache writes and replay of the
unfinished decoder interval during prefill. The audit retained 30 of
36 complete five-model timing sets over all twelve prompts. It excluded
sets within one second of supervisor pauses. Each time in the table is
the median repeat per prompt, then the median across prompts.

The learned model with aligned resets took 196.40 ms to the first
token against 162.75 ms for fixed. It also took longer after prefill.
These comparisons do not establish a speed gain against a conventional
autoregressive model. All 180 sampled runs repeated the same tokens and
decisions for each prompt and model. In a separate cache check, fp32
matched all 640 greedy choices and routing decisions. Bf16 changed
four choices and no routing decisions.

The [score summary](experiments/results/2026-12-17-cross-learned-boundaries-and-reset-timing/summary.json)
and [timing audit](experiments/results/2026-12-17-cross-learned-boundaries-and-reset-timing/timing-audit.json)
contain the aggregate data. Rebuild the figure with
[plot_tul_hierarchy.py](figures/architecture/plot_tul_hierarchy.py)
using the summary and an output PNG path. The private local viewer at
`ignored/experiment-artifacts/tul-overnight-2026-12-17/tul-token-traces.html`
shows all 60 sampled continuations. Compare the same prompt across
models. These are separate generations. They do not branch from one
shared latent. To rebuild it, give [tul_trace.py](figures/architecture/tul_trace.py)
the local study I timings.json, StarCoder2 tokenizer.json and an HTML path.

## What to test next

An early decision can remove a later option in the same 128-token
budget. The policy sees at most 32 future losses when it learns from
that decision. Compare the current return with one extending at least
to the end of the budget block. Hold the grouping encoder, reset rule,
training stream and counts fixed. Check whole-window loss and request
cost against the midpoint. Check whether the late deficit follows the
quota boundary when the same text starts at a different block phase.
A policy that follows the quota clock can imitate a hierarchy.

The mixed reasoning experiment below uses a different design. Keep a
matched control that publishes all cyclic updates before testing how
many of those updates the model can skip.

## How the experiments led here

## When does a correction help?

All five continuations used the same 240.4M base, seed one and
33,292,288 scored training targets. The placement policy adds a small
controller. On 512 shard 71 windows, each model scored the same 65,536
targets. One correction occurred per eight outputs.

| After which token? | Loss, nats per token | Eager request, ms | After prefill, ms |
|---|---:|---:|---:|
| Two | 3.76308 | 444.52 | 299.14 |
| Four | 3.74343 | 445.63 | 298.12 |
| Six | 3.76851 | 443.34 | 297.99 |
| Uniform draw | 3.76811 | 444.55 | 300.22 |
| Learned | 3.74381 | 447.20 | 301.08 |

Learned timing saved 0.02430 nats per token against trained random
placement. The paired 95% interval was 0.01906 to 0.02973. Against the
trained midpoint, savings were -0.00038 with an interval of -0.00611 to
0.00539. The primary comparison is unresolved.

The RTX 5090 sampled 128 tokens after 768 input tokens at batch one.
The audit kept 30 of 36 complete sets across twelve prompts outside
supervisor pauses. Each column uses the median trial per prompt and
then the median prompt. The paired mean request cost for learned timing
minus midpoint was 3.82 ms, interval -2.14 to 9.70. The eager implementation
checks for corrections at all three positions even for fixed schedules.
Use the [earlier graph benchmark](tul-unpack-2026-12-16.md) for the
optimized fixed path. These figures do not establish a speed gain.

## What did the controller learn?

On shard 72 we evaluated all three correction times on the same learned
weights. If the first opportunity has probability p and the second has
conditional probability q, the path weights are p, (1-p)q and
(1-p)(1-q). Weighting each path's loss removes sampling noise. This works
here because the chosen timing leaves the next span's public memory
unchanged. It would be invalid for a choice that changed later writes.

| Change only the controller's inputs | Extra loss | Paired 95% interval |
|---|---:|---:|
| Exchange initial latent states | 0.00162 | 0.00103 to 0.00223 |
| Exchange recent token pairs | 0.02018 | 0.01789 to 0.02244 |
| Exchange both | 0.02223 | 0.02003 to 0.02440 |

The decoder saw the real words and states in every condition. We used
2,048 distinct prompts, 262,144 targets and 64 blocks of paired donors.
Swapping both inputs can destroy useful lexical information. Swapping
only one can create an unlikely combination. The stricter comparison
held the first two tokens and offset fixed. Only 312 spans matched,
covering 33 different pairs. Its interval crossed zero. We cannot yet
say whether two uses of the same phrase get meaningfully different timing.

On these windows the learned model scored 3.69220. Forcing it to
correct after four raised loss to 3.69951. A model trained to correct
after four scored 3.68769. The paired advantage for the trained
midpoint was 0.00233 to 0.00659 nats per token. This explains why a
disruptive timing intervention alone is weak evidence for a new design.

## What if work can move between spans?

The shared policy could spend zero through three corrections per span,
with sixteen available for 128 tokens. It beat the corresponding trained
random policy by 0.00980 nats per token. It lost to one learned correction
per span by 0.02053, interval 0.01501 to 0.02611.

| Corrections in eight tokens | Shared learned spans | Random spans |
|---|---:|---:|
| Zero | 3,404 | 2,627 |
| One | 2,097 | 3,426 |
| Two | 1,978 | 1,651 |
| Three | 713 | 488 |

Only 2.76% of learned corrections fell in the final quarter, against
25.11% for random placement. The controller had no input for remaining
budget. The quota forced it to decline 8,901 of 24,576 opportunities.
It forced the random model to decline 1,979. These counts diagnose
early spending. They cannot establish which change would repair it.

## Can extra midpoint work preserve long-hop reasoning?

Study C kept four-token records. Every other record stored only a
prelude. Once per four spans a temporary midpoint query used six
cyclic passes. The other midpoint queries used one. The six-pass
result changed the current condition but left the same prelude for
later queries. The three continuations used an identical mixed stream
for 3,000 additional updates and 23,273,012 scored targets.

| Model | Edited 16-hop chains | Edited aliases |
|---|---:|---:|
| Original parent, all records active | 93.16% | 68.75% |
| Fixed depth placement | 24.41% | 25.78% |
| Uniform placement | 24.22% | 25.39% |
| Learned placement | 24.02% | 26.37% |

The task changes the second link. Guessing among four terminal answers
gives 25%. Full-vocabulary greedy decoding can do worse. Uniform minus
learned answer loss was 0.00556, interval -0.02923 to 0.03992. On web
text, the controller placed 99.41% of deep midpoint queries at the last
opportunity, where the quota can force a choice.

Study G crossed the frozen weights and the active history schedule.
At answer offset two the mouth starts at the same position and both
models see the same question. Changing the active positions still
changes cyclic group ranks and which versions the model can read.

| Weights and inference schedule | Edited chains | Edited aliases |
|---|---:|---:|
| Parent, all active | 91.41% | 63.67% |
| Parent, every other record active | 20.70% | 17.58% |
| Adapted, all active | 0.39% | 0.00% |
| Adapted, every other record active | 24.61% | 24.22% |

Activating all records saved 6.564 nats per answer on the parent and
cost 5.526 on the adapted weights. Restoring the schedule at inference
did not restore reasoning. The parent lacks the extra training, so this
comparison cannot isolate the effect of passive records. Train a control
on the same additional mixed stream with every record active and the
same decoder reset schedule. The [matched all-active continuation](tul-running-budget-2026-12-17.md#does-an-eight-token-decoder-lose-long-hop-reasoning)
has since retained ordered reasoning with the same decoder timing.
Studies F, H and I used web text only.
Their reasoning performance remains unknown.

## Two decisions that affect future context

[H-Net](references.md#h-net) makes the selected records the inputs to
another model. In TUL the higher level is the existing cyclic computation.
The original [timing test](tul-policy-2026-12-16.md) left the published
history fixed. In the new prototype each decision has a lasting effect.

1. Close a record after an observed token. Map all tokens since the
   previous boundary to four ordered embedding averages. At length four
   this is the original projection. Short records repeat tokens.
2. Decide whether this record joins the sequence that receives six
   cyclic passes. Other records publish their prelude and produce a
   temporary one-pass correction. The next full revision reads earlier
   records at the version permitted by the cyclic order.
3. Keep the current condition between events. The mouth sees no direct
   external history. Study F keeps the eight-token reset.
   Studies H and I also test resetting only at a full revision.
   A boundary at t can first affect token t+1.

An independent serial CPU implementation agreed with packed execution
on all 304 greedy choices across two nonuniform layouts. The fixed
path also matched. Maximum absolute logit error was below 0.00006.
Eleven checks changed unseen tokens without moving earlier predictions.
The projection, loop, history read and mouth received nonzero gradients.

### Which change mattered after the mouth reset?

On the frozen midpoint model we moved one four-plus-four split to
two-plus-six or six-plus-two. Separately, we left the words grouped
the same and gave the earlier record the six passes instead of the
later record. Each comparison kept the number of writes and passes
constant. We tested 512 shard 73 windows at four cyclic alignments.

| Change in loss, nats per token | Tokens 1 to 8 | 9 to 16 | 17 to 32 |
|---|---:|---:|---:|
| Move the split, both directions averaged | +0.21894 | +0.37587 | +0.00975 |
| Move the full revision | +0.00018 | +0.00089 | +0.00310 |

The prediction was wrong. Moving the split cost more on the following
span by 0.37498 nats per token, interval 0.35873 to 0.39203.
Changing which record got the full revision still had a detectable
cost at 17 to 32, interval 0.00154 to 0.00468. The model learned four
exact token positions. The split intervention changed pooling, token
positions and update time together. It cannot rule out training a
model with variable segments.

## How the controller trains

The joint policy uses a cheap score on consecutive token embeddings.
At a selected end, a second score compares consecutive prelude states.
Each score shifts the log odds of accepting an event. The base rate
is the remaining quota divided by the remaining opportunities. A
128-position block holds 32 records and 16 full revisions, adjusted at
the initial context boundary. The model can place consecutive events
and skip many positions. Block quotas still constrain the policy.

Train the network on the selected token losses. Train the two controller
heads by policy gradient using up to 32 subsequent token losses each.
The truncated return ignores later effects. Compare against a retrained
random policy with the same counts and a trained fixed reference.
Check total calendar time including the policy, gathering and cache
writes. The two-stage controller has no extra silent steps.

## Reproduction

The experiment repository is the local Parcae checkout at
`/home/wolfe/clones/parcae/parcae-wt-pcalm`. The model source is pinned
to `90bc236a`. The tables below point to Parcae commits. Under
`docs/experiments/results`, use the file stem as the directory name.
The quality directory links the raw arrays in MORPH's private
`ignored/experiment-artifacts` tree.

| Study | Plan | Filing | Stem |
|---|---|---|---|
| A | `67e83db` | `401641d` | `2026-12-16-learn-when-to-correct` |
| B | `f2aee7f` | `f96aabf` | `2026-12-16-share-corrections-across-spans` |
| C | `f8f5c1a` | `581c1c1` | `2026-12-16-route-full-revisions` |
| D | `c590161` | `99eaefd` | `2026-12-17-does-context-set-the-correction-boundary` |
| E | `b4745bb` | `5832cd1` | `2026-12-17-which-boundaries-survive-the-mouth` |
| F | `fd55d6e` | `848b675` | `2026-12-17-train-two-level-token-boundaries` |
| G | `971a853` | `8d498ab` | `2026-12-17-restore-cyclic-history-for-the-same-answer` |
| H | `cc8dcc8` | `ac5cf73` | `2026-12-17-reset-the-mouth-at-learned-revisions` |
| I | `960af3c` | `0c2f00b` | `2026-12-17-cross-learned-boundaries-and-reset-timing` |

Parcae commit `b264178` links the filed studies and records the local
volume overrides in study I's REPLAY.md. The archived scores include
a digest for each study. Raw token IDs and checkpoints stay local.

All intervals are paired percentile intervals from 10,000 draws.
They measure differences among evaluated windows or prompts on a
single training seed. They cannot establish a scaling law or predict
performance on larger models.
