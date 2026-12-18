# Does the deferred TUL path beat cached autoregressive generation?

Status: planned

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
