# TUL overnight results, December 14, 2026

The [December 15 follow-up](tul-flat14-2026-12-15.md) completes the cached Flat14 comparison proposed below.

**Keep cyclic revision. Test four sequential passes against a cached token model.**
On the local RTX 5090 the four-pass decoder finished the long request about 15% sooner
than the original six-pass cyclic loop with the same incremental token decoder.
It kept most of the measured long-chain behavior. The remaining quality cost depends
on the task. The comparison against conventional autoregressive generation is still open.

The [December 13 handoff](tul-handoff-2026-12-13.md) gives the original design.
The code and experiment records are local Parcae commits. The tables below distinguish
the original mixed checkpoint used for timing from the six new training runs.
No new training is needed to reproduce the cached decoder comparisons.

## What to implement next

Use the normed blind model with four-token chunks, four prelude blocks, six shared core
blocks and four coda blocks. Keep the Gated DeltaNet-2 token decoder and its four-token
context. The implementation does the following.

1. Process the prompt except its last chunk with six passes over 16 cyclic groups.
   Earlier chunks can revise the facts later chunks read.
2. Keep the prompt's key and value tables after passes 2, 4, 5 and 6.
3. Apply four passes to the final prompt chunk. Each pass reads its corresponding
   retained prompt version. On later chunks, it also reads the same pass of each
   earlier generated chunk. Retain all four histories of newly generated content.
4. Start the token decoder with the revised thought. Keep its recurrent state and
   convolution history until it emits four tokens. Then reset it for the next thought.

For a memory-constrained request, the compact variant retains only the sixth prompt
version and reads it four times. It keeps distinct histories for the generated chunks.
Even when the old prompt no longer changes, new content still needs revision.

This is a fixed-count inference experiment. The model still makes four sequential
token choices per thought. The larger TUL design still needs variable emission,
including silence. ACT remains parked. See the [cost decision](../.agents/notes/proposed/testing/2026-12-13-tul-cost-per-emitted-token.md)
and the [state breadth decision](../.agents/notes/proposed/architecture/2026-12-13-tul-breadth-and-temporal-abstraction.md).

## Why the split matters

Three sequential passes reduced time after prefill on all twelve paired long requests.
But processing 768 input tokens sequentially cost about 125 ms more than cyclic prefill.
The shorter decode lost the whole-request comparison. At 128 input tokens it won.
Switching schedules at the last prompt chunk keeps the parallel prompt computation.

Each timing block below measured the original mixed weights on twelve 768-token
prompts with 128 emitted tokens, batch one, bf16 and temperature one. Each block
has its own six-pass reference. Compare rows within a block.

| Trial | Reading | Median request | Output tokens/s | Cache MiB |
| --- | --- | ---: | ---: | ---: |
| Four passes | Cyclic six | 478.06 ms | 268 | 12.03 |
| Four passes | Retain 2,4,6 | 368.71 ms | 347 | 3.32 |
| Four passes | Retain 2,4,5,6 | 405.81 ms | 315 | 4.19 |
| Compact | Cyclic six | 472.61 ms | 271 | 12.03 |
| Compact | Four copies of pass six | 403.77 ms | 317 | 4.19 |
| Compact | One copy of pass six | 405.34 ms | 316 | 2.08 |

The four-pass transition took about 3 ms longer to emit its first token. The compact
transition took about 5 ms longer. Batch-one timed peak allocation was about 2.02 GiB
across live decoders. The cache figure counts each arm's persistent tensors and excludes
weights and temporary allocations. The six-pass implementation keeps a working table
for the cyclic version selection. The compact path copies a short tail each pass.
It may be a poor choice for a short prompt followed by a long continuation.

Caching the mouth separately saved 28.4% of post-prefill time on the web checkpoint
with the backbone already cached. That is a different comparison. Do not add its
percentage to the schedule saving.

## Which answers changed?

The audit asked the same 3,072 head-first questions per length across three existing
document panels. The values below are greedy accuracy after the two gold answer-prefix
tokens. Web CE is token cross-entropy in nats on 60,544 held-out targets after 768-token
prompts. These scores use the actual cached bf16 path.

| Reading | 12 hops | 16 hops | Web CE |
| --- | ---: | ---: | ---: |
| Cyclic six | 95.96% | 91.05% | 4.43936 |
| Retain 2,4,5,6 | 95.38% | 91.31% | 4.43951 |
| Compact | 94.69% | 91.05% | 4.43938 |

The four-version arm lost 0.59 percentage points at 12 hops, paired 95% interval
0.13 to 1.07 points lost. Compact lost 1.27 points, interval 0.75 to 1.82 lost.
At 16 hops both intervals crossed zero. A tie in rounded accuracy cannot establish
equivalent quality. The pooled audit reused panels after earlier experiments.

The strongest evidence for revision comes from the fixed-work control. On its own
16-hop panel, four sequential reads of the sixth version scored 90.23%. Reading
versions 2,4,5,6 scored 90.82%. Reading the same four versions in reverse scored
25.98%. Repeating version five scored 76.86%. The benefit of retaining several
different versions over the final one remains unresolved. The experiment changed
the order of all four reads together, so it cannot isolate the last read.

## What the training runs changed

**State count.** The four matched web runs used 7,000 updates each and the same
initial weights and input token stream. All retained the ordinary attention table.
The learned replacement rule used states up to 95 chunks old, with 9.31% of read
weight reaching beyond 16 chunks. It scored 3.80485 nats/token on the full web
sweep versus 3.80317 for oldest, 3.80276 for random and 3.80424 for one state.
The primary interval crossed zero. Replaying another document's replacement
choices raised loss slightly. Learned lifetimes affected output, but a scaling law
for state count remains unproven.

**Order.** Two 20,000-step mixed-stage runs changed the order of chain and alias
facts. On shuffled four-hop questions, shuffled training scored 98.24%. At eight
hops it scored 24.80% while selecting one of the four terminal words 99.41% of
the time. Mixed ordering scored 89.75% at four and 25.20% at eight. It recovered
some head-first behavior but fell from the original 96.29% to 48.05% on head-first
12-hop questions. Evaluate terminal selection separately from binding the right
terminal to the question. The head-first results above cannot be generalized to
arbitrary fact order.

## Local evidence and next decision

The six training runs counted 786,432,000 input token positions including padding.
Training used one seed and one local GPU. W&B stayed offline. Two unsuccessful jobs
have preserved outputs. One passed sample length and temperatures in the wrong order.
The other passed the training config where the evaluation config belonged. Both were
corrected and rerun. The experimental decoders live in Parcae and have not been made
the MORPH default.

The local checkout for the decoder is `/home/wolfe/.codex/worktrees/tul-dec14-hybrid/parcae`,
branch `codex/tul-dec14-hybrid`, revision 801526a. Use `lxtul/pcalm/hybrid_cache.py`
for four versions and `lxtul/pcalm/compact_cache.py` for the shared prompt.
The other code branches are `codex/tul-dec14-store` at eb7e5d8 and
`codex/tul-dec14-ordermix` at 64ad51c.

The following commits on `pcalm/base` contain the plans, verdicts, raw file locations,
analysis scripts and intervals under `/home/wolfe/clones/parcae/parcae-wt-pcalm/docs/experiments`. The results
directory uses the same filename without the extension. A failure filing also covers
an inconclusive primary test.

| Commit | Trial | Filing |
| --- | --- | --- |
| 7df2719 | Shuffled training | `successes/2026-12-14-shuffled-training-on-the-cyclic-loop.md` |
| 56ad345 | Train both orders | `successes/2026-12-14-can-both-fact-orders-share-one-loop.md` |
| 15afbc6 | State replacement | `failures/2026-12-13-persistent-states-at-fixed-active-work.md` |
| f6f4a6b | Cache the mouth | `successes/2026-12-14-incremental-mouth-with-cyclic-cache.md` |
| dc0fcf0 | Fewer passes | `successes/2026-12-14-pass-count-on-the-same-mixed-checkpoint.md` |
| cb8b365 | Include prefill | `successes/2026-12-14-cost-of-three-sequential-passes.md` |
| 1509172 | Change schedule | `successes/2026-12-14-cyclic-prefill-with-three-sequential-reads.md` |
| 4985118 | Fourth read | `successes/2026-12-14-four-prompt-versions-on-fresh-chains.md` |
| 14156b6 | Hold work fixed | `failures/2026-12-14-do-four-reads-need-different-versions.md` |
| aeee84a | Share prompt storage | `successes/2026-12-14-one-physical-copy-of-the-revised-prompt.md` |

**Next test.** Compare both four-pass variants with a similarly cached token model
on the same prompts, continuation targets, vocabulary and sampling law. Report
time to first token, full request time, cache growth, energy and quality. Keep
the six-pass model as a control. Do this before scaling state count or training
a policy to choose when to emit.
