# Does the error in a word forecast improve the next correction?

Status: not supported

## Question

Once the model commits a word, should the cheap decoder receive the
observed embedding minus the predicted mean embedding, the hidden state
that predicted the word, or the local encoder state?

## Hypothesis

A directional error could identify which part of the current thought
to change. All three models correct the same tokens and reset on the
same tokens. This isolates the input to the correction.

## Predictions

[Comparison 3](../planned/2026-12-19-tul-forecast-training.md#predictions)
predicts 0.01 nats of held-out web savings against each control. The
registered decision rejects the full vocabulary operation if either
quality test misses. The time comparison remains separate.

## Method

Start all three arms from Learned Revision at 12k and continue to
15k. Each sees 24,063,504 scored positions including 18,288,000 web
targets. Use the same new projection shape and initialization.
The [optimizer transfer](../../../lab/tul_forecast/local_inherit.py)
keeps the inherited moments for trainable weights. Exclude the tied
embedding and both routing encoders from updates. The [local replay](../../../lab/tul_forecast/local.py)
runs corrections between full resets in parallel across segments.
Only the residual arm computes the full probability-weighted token
embedding. All three retain six cyclic passes.

The [training record](../results/2026-12-19-tul-local-corrections/training.json)
shows zero sampled state error on cold replay at 12,005. Each arm
passed the live two-row comparison with 502 local corrections,
no greedy changes and maximum fp32 logit error below 0.00039.
The update loop took 4,065 seconds, with peak PyTorch allocation
of 12.64 GiB. These times cover training.

The [evaluator](../../../lab/tul_forecast/eval_local.py) checked all
11 frozen weights against the parent. It required identical local
and full actions in all three models. Score 512 web windows of 128
targets each and 256 documents per 16-hop family, chain and alias.
Intervals use 10,000 paired bootstrap resamples and one training seed.
The [results](../results/2026-12-19-tul-local-corrections/summary.json)
include the score digest, route counts and all six comparisons.
The sealed files are under
`/mnt/old-home/morph-scratch/tul-local-2026-12-19/20261219-191113-yuuZu4rc/`.
The evaluation directory is `eval-step15000-iZFD9EEk`.

## Results

| Correction input | Web loss | Edited accuracy | Edited answer loss |
|---|---:|---:|---:|
| Commitment Residual | 3.895913 | 21.39% | 3.22836 |
| Hidden Correction | 3.895855 | 20.70% | 3.22846 |
| Encoder Correction | 3.895648 | 20.41% | 3.22522 |

Loss is in nats per target. All three models spent 24.98 full
revisions per 100 web tokens. Full revision counts matched exactly
across arms on web, chain and alias.

| Residual compared with | Web nats saved, 95% interval | Edited accuracy gain, percentage points |
|---|---:|---:|
| Hidden Correction | -0.000057 [-0.000444, +0.000335] | +0.68 [-0.20, +1.56] |
| Encoder Correction | -0.000265 [-0.000636, +0.000103] | +0.98 [+0.29, +1.76] |

The accuracy difference with Encoder Correction amounts to ten
additional correct answers out of 1,024. The difference with Hidden
Correction spans zero. Neither edited-loss comparison excludes zero.
The accuracy result is a secondary observation on one seed.

The residual model had 253 changed bf16 states on the web suffix
check. Maximum absolute logit drift reached 0.6875. The repeat in
fp32 had maximum drift 0.000198. Neither changed the earlier decisions
or greedy IDs. The two controls had no changed states in those checks.
The bf16 suffix check therefore passed the registered greedy and
fp32 criteria with a measurable numerical discrepancy.

## Verdict

Both held-out web intervals exclude the predicted 0.01 saving. Do
not add a full vocabulary expectation to the default decoder on
this evidence. Use Encoder Correction as the inexpensive reference
for the next comparison. Batch-one decode ms/token remains unmeasured.

## Updated hypothesis

The three local arms all reached about 3.896. The [two trained
gates](2026-12-19-tul-bounded-gates.md) reached about 3.959 from
the same 12k parent on the same continuation stream. The roughly
0.063 gap is larger than any within-group difference. The groups
differ in several ways. They train different parameters, put the
projection at different points and use different routing precision
during training. The comparison cannot assign the gap to freezing.

Keep the local encoder correction and fp32 decision arithmetic fixed
in a follow-up. Cross training the tied embedding with training the
two routing encoders, including both frozen and both trainable.
The tied table also supplies output logits. This separates movement
of that table from movement of the routing encoders. Report realized
revision rates and loss together. The registered reset study remains
a separate comparison.
