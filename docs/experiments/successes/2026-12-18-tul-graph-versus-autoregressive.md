# Does the deferred TUL path beat cached autoregressive generation?

Status: supported

## Question

With the same prompts, sampler, batch size, and graph replay, how much
does it cost to generate actual continuations with six-pass TUL and
cached Flat14? Does a live, paid decision leave a useful saving?

## Hypothesis

The [earlier Flat14 study](../../tul-flat14-2026-12-15.md) measured
1.323 ms per new token after prefill for Flat14 and 0.988 for four-pass
TUL. The whole-request result reversed at short lengths. This time
we keep six passes per record. Delaying two records exposes seven
serial steps, versus twelve. That is close to the eight serial steps
for two records in the earlier four-pass decoder. A live trigger still
requires decisions and immediate appends on some spans.

## Predictions

1. Main. Triggered TUL with live routing takes at least 5% less time
   after prefill than Flat14 for 256 new tokens. I expect 1.23 versus
   1.32 ms per emitted token. Advance this as a speed result only if
   the 95% lower bound for 0.95 times Flat14 minus Triggered TUL exceeds
   zero. A negative upper bound rejects it. Otherwise report unresolved.
2. Even with paired writes, I expect Triggered TUL to take at least
   10% longer for the whole 128-token request because TUL still pays
   for 96 cyclic prefill steps. Report both total lengths even if the
   primary prediction fails. If prefill dominates, concentrate on
   prefill execution before adding another decoder head.
3. Delayed TUL paired saves at least 10% versus Delayed TUL serial
   after prefill at 256 outputs. A failure here means fewer calls
   alone do not offset the wider work and cache management.
4. I expect Flat14 to lead Triggered TUL on web loss by at least
   0.2 nats/token based on the earlier language gap. Report edited
   and clean accuracy on the same questions. A speed result is not
   a model win if web loss rises by more than 0.04 or edited accuracy
   falls by more than five percentage points. The training streams
   and parameter counts differ across families. This is a comparison
   of completed systems, not a training efficiency or scaling test.

## Method

Wait for the trained Delayed TUL and Triggered TUL models, matched
quality panels, cached checks and scheduled localization. Reuse the
pinned mixed Flat14 checkpoint with SHA256 starting 408b589d and the
same All-active TUL baseline. No training. Use the original shard 71
web windows and edited and clean chain and alias documents. Score
Flat14 by full vocabulary at exactly the same targets. Require native
versus cache fp32 agreement within 0.001 with no changed greedy IDs
on a short forced case. Use 10,000 paired resamples by document within
family for accuracy and by window for loss.

At batch one use 12 fixed web prompts, 768 input tokens, 128 and 256
outputs, full vocabulary, temperature one. Measure graph sampling on
Flat14, All-active TUL, Delayed TUL serial, Delayed TUL paired and
Triggered TUL paired. Use the same seed per prompt. Rotate order over
three warm rounds. Include the entire trigger, host decision and final
pending write. The static models may use whole-request graphs. Triggered
TUL must compute every action on the current sample. A recorded choice,
a preselected mask or a teacher-forced continuation invalidates that
measurement. Keep graph construction separate. Report cache, device
memory, capture overhead, first token, time after prefill and whole
request. The post-prefill comparison uses CUDA event elapsed time
including any gaps while the host chooses a branch. Request wall time
includes completion synchronization. Report raw pairs. Exclude whole
sets within a second of supervisor pauses, then take per-prompt medians.
Use means of the paired differences with percentile 95% intervals over
10,000 prompt draws. If no clean sets survive, report unresolved.

Use exact eager vs graph sampled IDs per policy and prompt and match
live decisions at each midpoint. Require repeatable IDs for every
warm round, consistent 128-token prefixes at the longer length, and
the same terminal records as ordinary generation. A failure disqualifies
the affected path pending repair. Keep sampler data local. Use Hydra,
offline W&B, the GPU lock, UPS guard and the same December 18 cutoff.

## Results

Triggered TUL used 16.12% less time per token after prefill at 256
outputs. The paired difference was 56.14 ms [46.48, 65.47] over the
generated sequence. After charging the five percent threshold the
remaining margin was 38.73 ms [29.18, 47.90]. This supports the
primary prediction. The intervals resample retained prompts.

| Warm graph | First token at 128, ms | Total at 128, ms | First token at 256, ms | Total at 256, ms | After prefill at 256, ms/token |
|---|---:|---:|---:|---:|---:|
| Flat14 | 4.41 | 175.30 | 4.38 | 352.46 | 1.360 |
| All-active TUL | 66.28 | 226.43 | 66.70 | 391.73 | 1.271 |
| Delayed TUL serial | 66.04 | 225.89 | 64.99 | 385.80 | 1.254 |
| Delayed TUL paired | 65.91 | 187.63 | 65.96 | 312.75 | 0.965 |
| Triggered TUL paired | 65.43 | 202.04 | 67.19 | 358.99 | 1.141 |

Triggered TUL took 15.25% longer for a full 128-token request.
The excess over a 10% penalty was 9.21 ms [3.71, 15.52]. At 256
tokens the total request difference in favor of Flat14 was 6.52 ms
[-2.74, 16.54]. The estimated 23.05% saving for Delayed paired
versus serial after prefill at 256 cleared its 10% target by 41.91 ms
[38.81, 44.56]. Both secondary timing predictions held.

| Model | Web nats per token | Clean accuracy | Edited accuracy |
|---|---:|---:|---:|
| Flat14 | 3.84983 | 24.80% | 27.05% |
| All-active TUL | 4.62145 | 89.36% | 88.48% |
| Delayed TUL | 4.65228 | 51.66% | 50.68% |
| Triggered TUL | 4.63629 | 84.08% | 82.03% |

Flat14 led Triggered TUL on web loss by 0.78645 [0.75005, 0.82493].
Triggered TUL led on edited accuracy by 54.98 points [51.76, 58.30].
The web prediction held. This exceeds our allowed web regression by
a wide margin. These are head-first 16-hop questions. Flat14 had
20,000 mixed steps. The models differ in size and training history.

[Generation](../../../lab/tul_deferred/graph_cost.py) checked eager
versus graph tokens and actions, including the common prefix across
lengths. The [live path](../../../lab/tul_deferred/trigger_graph.py)
paid for each host decision. The Flat14 fp32 cache check changed no
greedy IDs. Maximum logit error was 0.000243 or less. One bf16 cached
greedy ID changed in the short native comparison. Each graphed sampler
still matched its own eager implementation.

Run `j2gbjl10` exited zero. Of 36 complete timing sets per length,
23 survived at 128 outputs across 12 prompts and 10 survived at 256
across 7 prompts. The longer panel has fewer prompts. Do not infer a
precise crossover length. At 256 the Flat14 cache took 58,662,912 bytes
and Triggered TUL took 14,593,976. Peak allocation across paths was
7.65 GiB. Capture wall time ranged from 0.72 to 15.27 s and can
include guard holds. We exclude capture from warm latency.

The [audit](../../../lab/tul_deferred/audit.py) checked 360 requests,
terminal cache lengths, repeated samples, exclusions and four quality
arms. The first audit looked for a raw serial versus paired interval
that the graph worker only stored as a threshold margin. The audit
now computes that interval from the raw pairs and checks its mean
against the two Flat14 contrasts. The signed predictions did not change.
See the [paired times and summaries](../results/2026-12-18-tul-graph-versus-autoregressive/summary.json).

## Verdict

Supported for warm generation after prefill. The current system misses
the web quality target. We have no whole-request speed win for live
routing at either measured length.

## Updated hypothesis

The first token costs about 63 ms extra at the longer length. The
next scheduling change should target prompt processing while preserving
all six versions of the cyclic history. Test the learned refresh decision
on a backbone trained to answer with every record available. This
separates the cost of waiting from the effect of training for both actions.
