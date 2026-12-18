# How TUL stores a thought

We tested whether a learned boundary becomes more useful
when several states survive between decisions. The key comparison is
Integrated TUL against Token H-Net TUL. Both get the same opportunity
to group committed tokens. Only Integrated TUL keeps a broad second
store of completed revisions.

## The result

At 3,000 updates the auxiliary store did not rescue variable grouping. Changing the
split cost about 21 accuracy points across three different storage
designs. The learned schedule still beat random placement by 31.15
points. It used the original four-token split more often during mixed training.
This experiment changed which words the model grouped and when it
used them. It cannot tell which change caused the damage.

![Three trained comparisons show similar accuracy losses with learned boundaries](figures/tul-grouping-2026-12-18.png)

Economical TUL was faster. It saved 122.75 ms after prefill for 128
new tokens but scored only 21.68% on edited questions. All-active
TUL scored 88.48%. See the [full table and uncertainty](experiments/failures/2026-12-17-tul-context-and-storage.md#all-trained-arms).

The [sample reader builder](figures/architecture/tul_compare.py)
takes the storage artifact directory, the StarCoder2 tokenizer JSON
and the destination HTML file. It checks that all sessions used the
same prompts and that warm repeats returned identical tokens and
boundaries before rendering the local samples.

## What changed

The last [readout policy](tul-readout-policy-2026-12-17.md) could skip
the decoder read after paying for all six passes. This wave moves the
grouping decision ahead of the loop. It also tests whether the model
can use earlier revisions without merging them all into one vector.

```text
observed BPE tokens
        |
cheap recurrent encoder ------> close a record when allowed
        |                                 |
ordered contextual embeddings ---> record projection
                                          |
                            six passes over cyclic history
                                          |
                           completed state + optional store read
                                          |
                           token detail attention and coda
                                          |
                            decoder receives a condition
                                          |
                                next committed token
```

The encoder receives each committed token. The decoder has no direct
path to the store or the encoder. One group can close after token two,
another after token six. The learned control has a fixed second close
at eight. This keeps active records comparable. Only Economical TUL
cuts their number. Every published record still receives six passes.

## The four comparisons to read first

| Comparison | What it changes |
|---|---|
| Integrated TUL vs Token H-Net TUL | Can 32 persistent slots per head protect useful information across variable splits? |
| Broad TUL vs Contextual TUL | Does the same store help even with fixed grouping? |
| Token H-Net TUL vs Random Boundary TUL | Is a contextual policy worth more than the same event count with random placement? |
| Economical TUL vs All-active TUL | What quality and time do we trade when half the active records disappear? |

For the interaction, take the loss cost of learned grouping without
the store and subtract the same cost with it. A positive difference
means the extra memory reduced the grouping penalty. It could do so
even if fixed grouping remains best. Inspect the absolute losses too.

## What each store remembers

**Continuous TUL** carries a single recurrent vector with learned gates.
It is a low-capacity comparison. Coconut feeds hidden representations
back as model inputs. This arm instead reads an accumulated state
before the coda. It does not reproduce Coconut or CODI.

**Raven TUL** and **Broad TUL** use four and 32 key-value slots per head.
Each record selects two for decay and update. Unselected slots retain
their contents. The [Raven paper](references/memory/raven/raven.pdf),
section 4.1, defines those updates. The [authors' implementation](https://github.com/goombalab/raven)
also describes the sparse write rule. Reads still score the full
bank, so two writes do not imply identical total work at both widths.

**Usage-Pruned TUL** additionally clears up to four live slots per
head with the lowest accumulated read mass every 16 records. This is
our intervention. A rarely read fact might be essential on the next
question. Count edited answers and compare them with Broad TUL.

**Duplex Shared TUL** and **Duplex Axial TUL** keep two ordered
streams. One carries contextual records and the other carries completed
thoughts. A new query can see only events strictly earlier than itself.
[Multi-Stream LLMs](https://arxiv.org/html/2605.12460v1#A2.SS5.SSS2)
uses shared rotary positions as the default and evaluates two-dimensional
alternatives. We compare shared positions with separate time and lane
axes. Integrated Duplex TUL adds learned grouping to the axial version.

Time establishes which entries are visible. RoPE supplies position
information within that mask. The WhiteMatter loop has an additional
constraint on which pass a reader may see. The original cyclic cache
still enforces that rule. This wave reads only completed states into the
additional bank. Both lanes emit at the same record boundaries. The
module supports missing events, but these trained arms do not exercise
asynchronous scheduling or parallel physical execution of the lanes.

## How to read the results

Compare the mean loss on the last 128 tokens of web windows and the
whole-vocabulary accuracy on edited 16-hop chain and alias questions.
Use both answer offsets. Earlier [history interventions](tul-revision-value-2026-12-17.md)
showed that small web differences can hide large reasoning failures.
Then inspect actual generation time, including the encoder, routing and
attention. A system that does less cyclic work may still take longer.

The [experiment record](experiments/failures/2026-12-17-tul-context-and-storage.md)
owns the forecasts, gate and controls. The [lab instructions](../lab/tul_stores/README.md)
identify the model checkout and reproduction steps. A completed all-active
continuation anchors the comparison. The trained controllers all share
one parent and one training seed. Training loss in the live report is
a progress check. It cannot rank the final models.

## Where the accuracy went

On the same Integrated TUL weights, restoring the four-token split
on earlier facts raised edited accuracy from 66.50% to 79.88%.
Restoring it only in the question region reached 67.19%. Restoring
it everywhere reached 81.15%, still below the 87.89% of Broad TUL
trained with fixed grouping.

The [history comparison](experiments/successes/2026-12-18-tul-history-or-question.md)
holds the question, words, random draws and weights constant. It changes
many more splits in the history than in the question region. Earlier
facts account for more recoverable damage in aggregate. It remains
possible for an individual question boundary to matter a great deal.

[Deferred publication](tul-deferred-publication-2026-12-18.md) tests a
different design. It preserves each four-token record and lets the
decoder choose whether the loop needs to run before the next word.

## How much did training time matter?

At 12,000 continuation updates Token H-Net TUL reached 85.55% on
edited questions. That almost matches the 85.94% fixed model at
3,000 updates. The fixed model kept learning too. It reached 91.60%.
The gap shrank from 21.29 points to 6.05, a recovery of 15.23 points
with a paired 95% interval of 11.52 to 18.95. This was one seed.
We restarted both optimizers at 3,000 updates.

![Edited accuracy recovers while the learned schedules differ by panel](figures/tul-learning-2026-12-18.png)

On web text the model chose a split after five or six tokens on
31.75% of spans at 12,000 updates, up from 15.59%. It chose four
on 90.56% of edited question spans. The model adapted differently
across the two panels. Its web loss remained 0.03511 nats above the
fixed model. See the [learning curves and split distributions](experiments/successes/2026-12-18-tul-longer-grouping.md).

I would keep the learned grouping arm in the [two-stage comparison](experiments/planned/2026-12-18-tul-two-learned-stages.md).
The next question is whether we can let local commitments correct
the thought cheaply while a separate decision starts a full cyclic
revision. We still need to measure useful answers per unit of time.

## Decisions left open

A useful second store would justify testing how much of the original
cyclic history it can replace. Changing the cache and the segmentation
at the same time would make a long-hop failure difficult to diagnose.
A later comparison can allow either stream to skip an event, carry the
decoder across boundaries, or spend a silent revision. Those are still
open questions. This study does not measure unconstrained thought life.
