# Can TUL defer an entire cyclic update until the next record?

Status: planned

## Question

Can a decoder that continues past four tokens postpone a full public
write, then recover both records in fewer serial calls without losing
the versions needed by later readers?

## Hypothesis

Changing the timing and pooling of input records hurt edited reasoning
in the first contextual pair. Keep every original four-token record.
Let the mouth hold its condition while committing up to eight tokens.
When no intervening reader needs a result, process two adjacent records
in a wavefront. Their two six-pass loops have a seven-step critical path.
An independent early policy should request immediate revision on the
questions that cannot wait.

## Predictions

1. Main. Delayed TUL with paired execution saves at least 10% of
   post-prefill time versus the same weights with serial writes.
   The fixed anchor is equal output work and 111 versus 186 serial
   loop steps for 128 new tokens. The smaller time prediction allows
   for the unchanged mouth and extra cache handling. Test the signed
   mean of 0.9 times serial time minus paired time in milliseconds.
   Advance the execution change if its 95% lower bound exceeds zero.
   Reject it as a sufficient saving if the upper bound is negative.
   Otherwise classify it as unresolved. Keep the representation result
   separate even if the schedule loses.
2. Delayed TUL loses at least 15 percentage points on edited answers
   at offset six versus All-active TUL and less than ten at offset two.
   The earlier hold intervention scored one of 512 late answers, while
   restoring historical versions protected early queries. If early
   accuracy also collapses, the midpoint objective affects what the
   backbone learns to publish.
3. Triggered TUL stays within five percentage points of All-active TUL
   on pooled edited 16-hop accuracy while skipping at least one third
   of web midpoint reads. Both previous learned policies selected all
   edited questions. If this fails, separate loss on early questions
   from whether the policy recognized late questions.
4. Triggered TUL saves at least 5% after prefill versus All-active TUL
   and loses at most 0.04 nats per web token. The previous half-rate
   readout gap was 0.03558 per late token. Advance the design only if
   both cost and quality survive. Otherwise report the gap and the
   number of updates actually deferred.

## Method

Use the original seed-one mixed parent, the same 3,000 training updates,
23,273,012 scored tokens, six cyclic passes, full token history, coda
and the eight-step mouth. Train both variants together. Use Hydra,
offline W&B, the GPU lock and the same UPS limits after the storage
wave. No new seed. Keep partial checkpoints out of the comparison.

Delayed TUL reuses the initial condition for all eight words. Triggered
TUL observes the initial condition and the projected first four words
before the midpoint loop. Compute both possible returns under teacher
forcing. The action price is 0.04 nats per late token. Fit the binary
choice by weighting its classification loss with the absolute difference
between the observed four-token saving and the price. This optimizes
the cost of a wrong decision. The predicted sign selects the action.
Train the language model on an equal mixture of the two decoder losses
so both paths receive gradients. Public writes always see the same
committed tokens. No teacher, future word or length enters inference.

Score the original 512 windows and edited and clean 16-hop panels from
the storage study. Require the earlier exact replay of All-active TUL.
Pair windows and documents as in the storage study. Report refresh
fractions by domain and offset. Use 10,000 paired bootstrap draws for
quality and timing. Report mean differences and percentile 95% intervals.
Keep one model seed as an explicit limitation.

The timing panel includes the full baseline and both schedules of
Delayed TUL and Triggered TUL. For a serial hold, process the midpoint
immediately and discard its condition. For a paired hold, wait until
eight words are available. Match the final cache at the common request
end by processing the last held midpoint individually. Count all 31
incremental four-token records and 186 recurrent updates. Use 12 paired
768-token prompts and 128 generated tokens with three rotating warm
repeats. Exclude whole sets within one second of any host pause. Use
the per-prompt median and resample retained prompts. Charge policy
decisions, prefill, final settlement, full vocabulary sampling and cache.
Record first token, request, after-prefill and actual cached samples.
Report bf16 differences. Only interpret the schedule as equivalent
under forced common inputs within the precision checks.

## Implementation checks

With a common prefix expect seven real group calls per pair, zero
changed fp32 greedy IDs or action choices and maximum fp32 logit and
cache error below 0.001, the same tolerance as the all-active test.
Compare the incremental result with the original serial implementation,
including cyclic versions, projected history and tail across a wrap.
Expect no change in earlier packed decisions or predictions when
perturbing the unseen suffix. Both trained models need nonzero updates
and finite gradients, including the early policy. Require compiled
versus eager relative gradient error at most 0.1. A miss stops that
path for repair before any scientific interpretation.
