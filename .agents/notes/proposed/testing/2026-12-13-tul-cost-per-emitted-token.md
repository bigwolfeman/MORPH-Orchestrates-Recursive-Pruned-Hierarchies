# Agent Note: Measure TUL cost per emitted token before choosing the hierarchy

Status: proposed

## Problem

Wolfe's December 13 goal is a looped model that spends less compute decoding a thought into tokens than
ordinary autoregressive next-token prediction. The [TUL definition](../architecture/2026-11-25-tul-variable-length-decode-from-a-thought.md)
includes zero output. Charge every silent pass to the tokens the model eventually emits.

We have evidence for useful recurrence and separate evidence for cheaper training. We need one operating
point that gives both useful recurrence and cheap generation. A fast generator that loses the task does
not qualify. Training tokens per second cannot answer the generation question.

## Proposal

### December 18, prioritize sustained decoding and language quality

For the [next comparison](../../../../docs/experiments/planned/2026-12-18-tul-two-learned-stages.md)
rank models by web loss and milliseconds per generated token after
prefill. Include live routing, every decoder step, cache writes and
sampling. Record first-token and whole-request times for later work.
A faster first token cannot offset slower sustained generation.

Track web positions separately from synthetic rows. Increasing context
length can increase attention cost without increasing the number of
training tokens per update. For a future 4K comparison, first check
the full token-detail reader. A tiled reader must preserve each record's
causal end and the learned null key. The cyclic reader also needs the
correct version of earlier keys and values. A standard causal mask
alone cannot express both rules. The current loss already tiles the
vocabulary projection over positions. A replacement using MORPH's
[fused label log probabilities](../../../../morph/model/fused_ce.py)
must retain per-token losses for the boundary policy.

### December 18, train across interrupted sessions

The [restart check](../../../../docs/experiments/planned/2026-12-18-tul-two-learned-stages.md#december-18-interruption-check-before-the-first-update)
replays a real update in a fresh process. A weights-only snapshot loses
the optimizer history and can repeat warmup. Use sealed checkpoints
that include both arms, optimizer states, random state, data identity
and the next step. Keep interrupted attempts. As of December 18 at 23:16 Chicago, Wolfe
controls TUL pauses and stops. Retain the GPU lock. The [window
launcher](../../../../lab/tul_stages/README.md) has no automatic UPS
load checks or per-update delay. Emergency stops take precedence over
finishing the next save.

### December 19, separate restart storage from the experiment index

Flat14 stopped making useful progress writing the next checkpoint on
BigAssDrive. Replaying from the previous complete checkpoint preserves
the schedule. New [window attempts](../../../../lab/tul_stages/README.md)
write to the secondary NVMe. Link each attempt into the existing
index so the original manifests, score files and partial attempts can
stay where they are. For future restarts both disks must be mounted.
This keeps the writes off the main home dataset. Check space on the
actual destination before starting each worker.

### December 18, isolate the decoder's use of a thought

Measure the learned revision pair and the autoregressive control
first. Use the same 48k schedule across GPU windows so a pause does
not change the training treatment. The [4K capacity study](../../../../docs/experiments/planned/2026-12-18-tul-4k-context.md)
uses separate copies. Changing context in the middle of the learning
curves would also change which history each training example can see.

The [readout study](../../../../docs/experiments/planned/2026-12-18-tul-commitment-readout.md)
keeps the loop, resets and grouping fixed. Compare equally sized
selectors with and without access to the latest commitment. A wider
mouth would change the amount of computation at every word and leave
open whether the extra capacity or the choice among prepared details
helped. The position control isolates that choice. This comparison
still cannot establish how far ahead the original thought planned.

### December 17, requested length changes the work

The [longer request](../../../../docs/tul-running-budget-2026-12-17.md#does-the-speed-gain-survive-a-longer-request)
reverses the short-request time comparison at token 128. For the next
streaming controller, carry the balance across calls. Require identical
decisions on a shared prefix under different stopping limits. Measure
work to an interior token and the net balance as well as complete cost.

### December 18, compare live routing with a graphed token loop

The [Flat14 comparison](../../../../docs/experiments/successes/2026-12-18-tul-graph-versus-autoregressive.md)
uses fixed graphs for paths without a live decision. For Triggered TUL,
capture both paths and replay only the one requested by the score on
the words just emitted. Charge the device synchronization at each
branch. A full-request graph built from a saved schedule would exclude
that cost. Compare complete requests as well as time after prefill.

### December 18, separate total updates from serial work

[Deferred publication](../../../../docs/experiments/successes/2026-12-18-tul-deferred-publication.md)
keeps both four-token records. When the decoder holds its condition,
the next record can advance while the first is still in the loop.
Count calls and record updates separately. Charge the final held
midpoint. Compare both paths with the same weights and forced words,
then measure actual sampling on both paths.

This tests a different opportunity from deleting a public write.
A fast schedule that damages the next query's memory fails the
equivalence check even when it produces a plausible continuation.

### December 17, measure how much the decision can save

The [bypass comparison](../../../../docs/tul-readout-policy-2026-12-17.md#what-the-switch-costs)
skips actual decoder reads. Compare live routing with replay on identical
generated tokens to estimate the decision cost. Also compute and discard
the skipped outputs to isolate the read cost. A comparison against always
refreshing changes the words and answers a different question.

### December 17, spending across prefill and generation

Compare both the full request and an interior portion of a longer
generation. The [running budget](../../../../docs/tul-running-budget-2026-12-17.md)
carries credit across prefill. It can use more work in parallel on
the prompt and leave less for serial decoding. Report the counts on
each side. Inspect the fraction of free decisions and how often
gradients pass the score clamp before calling a schedule learned.

### December 17, shared budgets and conditional execution

Record forced accepts, forced rejections and spend by position.
Adjusting the base probability for remaining work still let the
[learned controller](../../../../docs/tul-hierarchy-2026-12-17.md#where-the-advantage-disappears)
spend nearly everything before the final quarter. Compare a longer
policy return under the same quota. Track both whole-window and late
loss. Shift the budget phase on the same text to distinguish a clock
effect from a preference for a particular passage.

Include the fixed midpoint in the same sampling code. Charge packing,
online decisions, cache updates and replay of the unfinished decoder
interval at prefill. Report time to first token and time after prefill
separately. Keep the optimized fixed path as a deployment comparison.

### December 16, learned correction timing

Use [three controlled comparisons](../../../../docs/tul-policy-2026-12-16.md)
to separate placement, allocation and depth. Compare trained schedules at
equal realized work. Intervene on the same weights to test whether the
chosen locations help. Include the cost of deciding and dispatching at
each opportunity. Keep the optimized fixed schedule as a deployment
reference even if the learned arm wins against fixed eager execution.

### December 16, latent thinking and decoding

Wolfe's correction concerns what a frozen intervention can establish.
Keep the cyclic and retrieval results. Use them to identify which
information the trained model uses. A checkpoint trained to refresh
every four tokens can fail when held longer simply because it never
learned to prepare a longer continuation. Test a proposed schedule
with a model trained under that schedule before rejecting it.

The main question is how much useful output one latent revision can
support. The fixed phase map remains a separate prompt experiment.
It does not have to finish before investigating latent decoding.

Carry the [one-pass correction](../../../../docs/tul-unpack-2026-12-16.md)
into the next mixed comparison along with Hold and Refresh. The
trained arms expose a quality and time tradeoff. The correction is
a candidate, and full revision remains the quality reference. The
branch comparison favors reacting to emitted tokens. A borrowed
condition probes dependence and cannot identify advance planning.

Keep the distinction between correcting a readout and publishing a
state. The correction currently leaves the passive prelude entry in
memory. Train on language and binding together. Move the question,
answer and affected facts through both halves and all cyclic groups.
If passive placements lose long hops, test publishing the correction
before adding depth. Do not infer that one pass suffices everywhere
from a readout test on completed six-pass writes.

The fixed eight-token schedule measures capacity. A count policy
still has to earn variable output, including silence. Charge every
silent revision to actual emissions. Compare the same trained model
on language, reasoning and cached sampled requests before claiming a
saving against autoregressive next-token prediction.

### December 16, which updates to run

Keep retrieval, local output and published state as separate decisions.
The [single-write tests](../../../../docs/tul-focus-2026-12-16.md#which-writes-affect-later-answers)
rule out retiring writes solely on first-token agreement in ordered
binding. The [actual partial sweeps](../../../../docs/tul-focus-2026-12-16.md#what-happens-when-we-skip-the-other-writes)
show why the final query alone is a weak scheduler. A selected state
can depend on an earlier update the query never reads directly.

Keep six full prompt passes for quality and the latest 16 for the
equal-work comparison on ordered facts. The [earlier-read study](../../../../docs/tul-focus-2026-12-16.md#can-earlier-reads-identify-useful-revisions)
supports accounting for dependencies when ranking updates. The
changed order lost the benefit of full revision. Do not use that
contrast to claim a general rule for state lifetimes.

The [donor test](../../../../docs/tul-focus-2026-12-16.md#does-the-rule-need-this-documents-earlier-reads)
leaves room for a fixed phase map. Test it on new documents against
recency and question alone before adding per-request attention
collection. Include a question swap to check whether a reusable cache
can avoid question-dependent updates. Charge matrix storage, selection
and the full decode path before claiming savings.

### December 16, when to read

Keep the resident projected reader at the tested length. The completed
[5090 comparison](../../../../docs/tul-focus-2026-12-16.md#what-ran-on-the-5090)
does not justify a second selection and stream. If storage limits
matter, compare one late lookup in a shared vocabulary table with
retained projections. Include setup, cache storage and end-to-end
sampling. Keep each thought's final choice fresh. Changing which
detail enters a later write is a separate training experiment.

### December 15 follow-up decision

The [reader and scheduling tests](../../../../docs/tul-wave-2026-12-15.md)
leave the original six passes and 16 groups as the prompt control.
Do not select a faster schedule on web loss alone. Require the same
ordered and shuffled binding panels and edited links at matched cost.
For the next comparison, continue from each model's own web weights
and measure whether the reader remains useful through mixed training.
Separate reader storage from total cache and measured wall time. A
policy that saves only final-query work leaves most prompt cost intact.

### December 15 initial plan

Keep the four-token loop and the six prompt revisions as the control. Use
[the direct Flat14 comparison](../../../../docs/tul-flat14-2026-12-15.md)
for the current latency and quality limits. Report eager and captured sampling
together. The order of the models on whole-request latency changes with the
execution path and output length. Work on two independent changes.

**Prompt cost.** At 768 input and 128 output tokens, recover at least the measured
23 ms deficit before paying for extra state. Recalculate the deficit in each session.
Keep all 96 cyclic group updates. First preserve the normal full-state API and
add a last-output prefill path for generation. In the hybrid decoder, older
chunks have already written every retained KV table before the blind coda.
Their final coda and normalization outputs are discarded. Skip only those
outputs. Keep the final prompt chunk's four passes and coda. Then profile
the six shared blocks on each group for fusion. Do not assume that skipping the
dead coda alone saves 23 ms. This is an estimate of the budget, not a prediction.
Compare eager and graph, preallocated, with and without the change. Require
per-version table identity, greedy and seeded sample identity, and full logits
on short and long prompts including a group wrap. Include graph setup costs
and repeat the same output lengths. Shortening the prompt schedule changes the
operator and needs the head-first controls.

**Detail in the thought.** Test a read from the existing token history once per
four emitted tokens. Use four queries of width 64 from the last revised state
before the blind coda. Project keys from each observed token's preceding three
embeddings and values from its own embedding. Cache the projections once. Use
a shared key and value across queries. The cache can contain only tokens already
consumed through the current input chunk. No gold target from the predicted
chunk may enter the read. A learned null entry permits no read. Project the
four weighted values back to width 1024, add through a learned gate, then apply
the usual coda. The mouth receives only the coda state and earlier outputs of
the same target chunk. This is one read per thought, with no new clock, direct
logit mixture or second recurrent stream. Keep the table of cyclic revisions.
This test cannot establish learned lifetimes or a scaling law for cell count.

For a clean test, use the same strict zero-context mouth on all newly trained
arms as in the [shared maps proposal](../architecture/2026-12-13-tul-shared-feed-forward-maps.md).
Include a dense control and a local-only control with the same projections and
attention work, masking older positions. Compare web loss at matched exposure
and graph time at matched request lengths. Break down the loss by repeated
pair, seen target in a new pair, and unseen target. Shuffle historical values
within each available prefix to check the role of the retrieved content.
Swap the final thought on paired histories to check dependence on the state.
Repeat the edited second-link and terminal tests. A web gain with lost relay
accuracy would not solve the joint problem. No training for either change has
been started.

### December 14 overnight decision

Use the incremental mouth for future comparisons. Keep the cyclic prefill and
same-pass decoder as separate choices. The six-pass cyclic reading processes a long
prompt efficiently, but three sequential passes can solve long head-first questions
that three cyclic passes miss. The faster post-prefill schedule gave up its savings
on the longer prompt. Include the prompt in every decision about cost.

The local code branch `codex/tul-dec14-decode` at ac71cd9 adds a preallocated KV cache
for each revision and an incremental GDN2 mouth. The latter restarts when the thought
changes. The decoder supports fixed four-token generation on the normed blind checkpoint.
It does not support a pointer, variable count, ACT or the experimental replacement store.
Check cached bf16 quality directly. Short fp32 checks passed, but reduced precision
changed a few fixed-prefix choices and some greedy continuations on mixed weights.

The local Parcae records are under
`/home/wolfe/clones/parcae/parcae-wt-pcalm/docs/experiments/successes/` on `pcalm/base`.

| Comparison | Filing | Commit |
| --- | --- | --- |
| Paired web loss and multi-hop answers | `2026-12-14-pass-count-on-the-same-mixed-checkpoint.md` | dc0fcf0 |
| Incremental mouth on the web checkpoint | `2026-12-14-incremental-mouth-with-cyclic-cache.md` | f6f4a6b |
| Whole request on mixed weights | `2026-12-14-cost-of-three-sequential-passes.md` | cb8b365 |

The [overnight handoff](../../../../docs/tul-overnight-2026-12-14.md) follows these
readings through to a working decoder. Use four sequential passes starting at the
last prompt chunk as the candidate for a direct cost comparison. Read prompt versions
2,4,5,6 for the quality candidate. The memory alternative shares version six across
the four passes. The two paths have distinct quality costs. Neither is a replacement
for the six-pass control. Both are in the local `codex/tul-dec14-hybrid` branch at
801526a. They share the incremental mouth and preserve the histories of newly
generated chunks. Keep this decision separate from
[learning state lifetimes](../architecture/2026-12-13-tul-breadth-and-temporal-abstraction.md).

Keep a matched cached token baseline as the next control before claiming that
TUL beats autoregressive next-token prediction. A shorter TUL request relative to the
same loop says nothing about that comparison. Preserve variable and zero-token outputs
as design goals. These runs measure the fixed four-token case only.

### Starting comparison on December 13

The December 10 normed blind loop has these readings. The web and mixed columns use different checkpoints.

| Schedule | Passes | Web CE after web training | 16-hop accuracy after mixed training |
|---|---:|---:|---:|
| 16 groups | 6 | 3.8047 | 0.903 |
| 16 groups | 3 | 3.8047 | 0.132 |
| One group per chunk | 6 | 3.8047 | 0.993 |
| One group per chunk | 3 | Missing | 0.931 |

Source files in `parcae-wt-pcalm/docs/experiments/results/2026-12-10-zero-start-normed-carry-loop-with-blind-prelude-and-coda/`
are `tables.txt` and `carry-probe-pass-grid.txt`. The latter reports web CE to four decimals.
The one-group-per-chunk setting uses 1024 requested groups, capped at the chunk count. These are old readings
on one seed. The 0.931 cell is known and cannot be a new prediction.

The cyclic training schedule sometimes reads the previous pass of an earlier chunk. During generation,
earlier chunks have finished. Cache each earlier chunk's state at each pass. Reading the same pass of
every earlier chunk gives the sequential schedule. This changes which computation the checkpoint performs.
Compare logits with the sequential reference. Using the final pass for every read gives a third model.
Sequential prefill can be costly. Include it in time to first token and total request time.

### Estimate the whole decoder first

In the archived model the mouth still samples four tokens in sequence. It processes four context tokens
under the new conditioning, a start position and three emitted tokens. `lxtul/pcalm/mouth.py:137-146,328-338`
runs lengths 5, 6, 7 and 8, or 26 positions per block. An incremental mouth needs eight. Separately,
`lxtul/pcalm/generate.py:65-101` replays the backbone prefix. The ordinary token sampler in
`lxtul/generate.py:128-139` replays its prefix too. None of those replay timings settles the cost question.

Approximate forward matrix multiply-accumulates per emitted token in units of width squared, d = 1024.
Use the historical context of four for every TUL row. Assume incremental caches on both sides.

| Model | Backbone and input | Mouth | Vocabulary | Total |
|---|---:|---:|---:|---:|
| Blind six passes | 139.50 | 51.63 | 48.02 | 239.14 |
| Blind three passes | 83.25 | 51.63 | 48.02 | 182.89 |
| Ordinary 14-block token model | 168.00 | 0 | 48.02 | 216.02 |

The blind estimate is `[8*12 + N*(6*12 + 3) + 2 + 10]/4`. It counts flat blocks, N core passes including
injection and writes, initial table and chunk input. The sequential schedule can omit the initial table.
Self-only attention has unit weight, so an optimized blind stack can skip its query and key projections.
The mouth costs `[8*2*12.15625 + 1 + 7 + 4]/4`. Each block has an 8-unit feed-forward network and 4.15625
units for six 640-wide projections and two factored gates. See `lxtul/pcalm/ssm.py:239-298` and
`mouth.py:80-104`. The vocabulary column uses 49169/d on both sides before padding. Totals use unrounded
columns. These counts exclude attention scores and value sums, recurrent updates, convolutions, memory
traffic and kernel launches. They explain why three passes are worth testing. They do not predict latency.

### Original experimental sequence

The first two questions now have filings above. The following text records the original design.
Question three remains open. Do not launch more jobs or add seeds without Wolfe's approval.

1. **Can we use three passes at decode?** On the archived normed blind weights, read both web and hop
   metrics on the *same mixed checkpoint* at each setting. Also read the web checkpoint for continuity.
   Pair three and six passes at 16 groups and sequentially. My main prediction is that the sequential
   reduction from six to three raises web CE less than the reduction from three to one on the mixed
   checkpoint. Use the paired difference of those two CE penalties. Report their absolute sizes as well.
   This tests diminishing returns. It cannot establish equivalent quality. Keep the full 1, 2, 3, 4, 6
   curve, both hop families, the other two synthetic tasks and continuations. If the web penalty remains
   large, locate it by token offset and copy status before shortening the default. If the curve flattens,
   benchmark the shallowest competitive reading. Keep six as the control.
2. **Where is decode time going?** Cross backbone replay or cache with mouth replay or cache on the same
   weights. I predict caching the mouth lowers batch-one decode time with the backbone already cached.
   Preserve both the fp32 mixer state and three prior convolution inputs per projected stream and block.
   Reset on each new thought condition. Use one sample at temperature one. Require per-offset logit parity
   and greedy continuation parity on fixed prefixes, including group wraps and resets. Compare fp32 first,
   then bf16 against measured numerical variation. If cache overhead dominates, profile the short sequence
   kernels. If the mouth alone exhausts the token model's budget, changing the parent cannot close the gap.
3. **Does unpacking pay?** My main prediction is lower warmed batch-one decode time per token for sequential
   three-pass TUL than for the ordinary cached 14-block token model. Compare with a cached, pointer-free
   Parcae token loop across depths for the loop decision. Include the shifted token loop as a hard control
   if its exact serial path matches its intended quality. It needs one core application per token.
   Score all models on identical continuations. Separate speed, quality and training cost. A timing win
   at worse quality is a tradeoff. If TUL already wins at comparable quality, spend the next training
   budget testing whether it learns that operating point. If it loses, choose the next change by the
   measured cost split.
4. **Which positions need repeated work?** Before designing a cheaper hierarchy, use the
   [prefix and question comparison](../architecture/2026-12-13-tul-shared-feed-forward-maps.md#experiments-in-order).
   Add one intervention on the same checkpoint. Preserve one address per earlier chunk and compare its
   prelude, first-pass and fully updated key/value entries with the same question budget. I expect the
   updated entries to win on long head-first chains. Test shuffled fact order separately. If the cheap
   entries retain the answers, prioritize cheap per-chunk writes with selective deep reads. If live updates
   matter, prioritize fewer passes with fresh reads or sharing work within a pass. An intervention on dense
   weights tests their dependence. Only a trained twin can reject an architecture that learns cheap writes.

### Common controls

- Use the 480 held-out rows. Intersect scored token indices, omitting the first four tokens and partial
  tails on both sides. Match tokenizer, positions, masks, sampling law and target prefixes. Keep the
  original sampled hop score for continuity. Add answer-token log loss and greedy accuracy for both models.
  Bootstrap paired rows within each family and hop bucket. A tie needs measured seed spread.
- Time 128 generated tokens at prompts of 128 and 768 tokens. Use batch one as primary, batch eight for
  throughput. Prespecify the 768-token prompt for the primary comparison. Alternate warmed runs on identical
  inputs. Include actual generation as well as fixed-token replay. Report median and tail latency, first
  token, each offset, prefill, whole request, peak GiB, cache bytes, executed operations and energy per
  emitted token where metering permits. Give both arms preallocated caches. Track training cost to reach
  common quality separately. Match tokens and elapsed time in separate comparisons. Record active and
  total parameters. At one to four billion parameters repeat the cost profile before claiming scale.
- In `/home/wolfe/parcae-runs/`, the normed blind web and mixed directories
  `carry0normblind464-gdnmouth-{r16-7k,hops-20k}-s1` contain `final.pt`. The inspected
  `{flat14,copymask-noptr-none,p2n-noptr}-7k-s1` directories lack it. Locate matching archived weights
  or budget matched retraining before the quality comparison. The four-family token checkpoint uses a
  pointer and a different recipe. Do not substitute it as a matched baseline.
- In `parcae-wt-pcalm-cycbase` at `dbcc2b8`, `receval/models/parcae.py:80-152` provides a token-loop
  cache reference. `parcae_lm/utils/cache.py:132-149` stacks past entries each step. Use it to check
  correctness, then preallocate. Match state initialization per position. For the shifted control use
  `lxtul/p2n.py:205-247` as the serial reference. Check strict weight loading and actual generated outputs.
  Use Hydra, full W&B configs and the [run rules](../../../../docs/tul-handoff-2026-12-13.md#8-rules-of-the-shop).

## Alternatives considered

- Predict the emission count up front. This cannot use the words the model
  actually sampled to decide when to revise.
- Copy cuts from an external H-Net or trigger on surprise. The December 3
  END cost and December 16 branch intervention give little reason to make
  either the default. Keep random placement and a trained midpoint as controls.

- Build [shared feed-forward maps](../architecture/2026-12-13-tul-shared-feed-forward-maps.md) first.
  Six passes with sharing across four chunks cost the same loop projections as three ordinary chunk passes.
  The latter already has a promising hop reading and needs no new weights to evaluate.
- Choose the fastest training result. The [tracker](../../../../docs/loop-amortization-ideas-tracker.md)
  records a December 3 flat chunk model at CE 3.380 against 3.412 for the token reference in about
  79 minutes. That was a one-seed training comparison with an unpaired reference. It did not time cached
  generation or establish a benefit from recurrence.

## Acceptance criteria

Choose a model only after plotting cost against quality for each loop. Require a benefit over a trained
shallower twin on the claimed task and a lower measured cost at comparable quality for the efficiency claim.
Report any cost or quality tradeoff against ordinary autoregression separately. Test variable counts and
silent steps against fixed and permuted schedules at equal realized work only after this comparison.

## Risks

A sequential read may improve a head-first relay and still fail reordered questions. A short prefix may
hide prefill cost. A cheaper matrix count can lose on memory traffic. The current checkpoints cannot settle
the final architecture or the cost at scale.
