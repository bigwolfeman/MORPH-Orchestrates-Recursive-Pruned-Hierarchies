# Which moving weights explain the 15k TUL web loss gap?

Status: supported for the table effect, encoder effect unresolved

## Question

Does holding the shared token table fixed help more than holding the
two routing encoders fixed? Can either choice account for a sizable
fraction of the [0.063 nat gap](../failures/2026-12-19-tul-local-corrections.md)
between the earlier studies?

## Hypothesis

The tied table supplies the input, the decoder and the logit projection.
Moving it can change both the training signal and the targets presented
to later layers. Routing encoders can also change the boundaries even
when this table stays fixed. Use the same Encoder Correction in every
arm. Keep the two-token lower schedule and six cyclic passes.

## Predictions

1. Expect freezing the table to save 0.04 held-out web nats per target,
   averaged over both encoder settings. Expect freezing the encoders
   to save 0.01 averaged over table settings. Zero is the null. For each,
   use a positive lower paired 95% bound as evidence of improvement.
   A negative upper bound favors training that component.
2. Expect the absolute difference between the two conditional effects
   of freezing the table to be below 0.01. Require the interaction
   interval inside [-0.01, 0.01] to call the effects approximately
   additive. If interaction dominates, compare individual arms.
3. Expect the fully frozen arm to reproduce Encoder Correction at
   3.89565 within 0.002. Require the original 11 tensors to remain
   identical when frozen, evidence of movement on trained groups, and
   full mask agreement at initialization. Require cold replay on the
   fifth update. A failure blocks interpretation.
4. Prefer the setting that improves web loss within five percentage
   points of edited accuracy and 5% relative full revision count on web
   against Train Both. Require the lower paired accuracy bound above
   -0.05. If no setting improves, retain Train Both. Treat a saving
   below 0.02 as insufficient to explain much of the original gap.
   Revisit projection placement if all contrasts are small.

## Method

Run a simultaneous 2 by 2 comparison in a single GPU worker with
matched data and draws. Step the models in turn and release gradients
between arms. Start at the Learned Revision 12k checkpoint on the
original seed. Continue all four to 15k on the same 3,000 eight-row
batches of length 1,024. Keep the original optimizer moments on
trainable weights, clip norm and schedule. Exclude frozen weights
from the optimizer entirely. The internal keys describe what learns.

| Name | Tied token table | Routing encoders |
|---|---|---|
| Both Frozen | frozen | frozen |
| Train Table | train | frozen |
| Train Encoders | frozen | train |
| Train Both | train | train |

In Train Table the decisions can move because the inputs to the
encoders learn. In Train Encoders the shared vocabulary stays fixed.
Keep the detached local projection input, penalty, policy estimator
and all differentiable paths through trainable components. Use fp32
routing and bf16 core computation in all arms. Compare full-length web
and synthetic rows with the live decoder before training. Require
exact greedy and action agreement and max fp32 logit error below
0.001. Share the random uniforms, not later decisions.

Use the [same panel and bootstrap](../planned/2026-12-19-tul-forecast-training.md#method)
as the local comparison. Compute effects within windows before
resampling 10,000 times. Report held-out web loss, edited 16-hop
accuracy and revision rates. A revision count does not measure
decode ms/token. Intervals cover a single training seed. Preserve
the original 4K, graph timing, fixed-pair controls, readout and
longer windows. Checkpoint every 750 steps and on a timed pause.
Use Hydra, offline W&B, one CPU thread and the GPU lock.

## Results

The [four-arm worker](../../../lab/tul_forecast/factorial.py) reached
15,000 updates on all arms. Each scored 24,063,504 positions, including
18,288,000 web targets. Each cold replay had zero sampled state error.
The [training record](../results/2026-12-20-tul-what-to-freeze/training.json)
includes the parity checks. The [training curve](../results/2026-12-20-tul-what-to-freeze/training.csv)
records interval losses. The [held-out scores](../results/2026-12-20-tul-what-to-freeze/summary.json)
include weight audits and 10,000 paired resamples on 512 web windows
and 512 edited 16-hop documents. Both Frozen reproduced the archived
Encoder Correction web loss exactly. No suffix check changed an earlier
state. Peak PyTorch allocation was 15.82 GiB. Timed training took
5,591 seconds. The 14,250 checkpoint paused updates for about 16 minutes
on BigAssDrive. It finished with the expected digest and training
continued without repeating an update.

| Arm | Web nats | Edited accuracy | Full closes per 100 web tokens |
|---|---:|---:|---:|
| Both Frozen | 3.89565 | 20.41% | 24.98 |
| Train Table | 3.95756 | 20.21% | 25.01 |
| Train Encoders | 3.89454 | 21.19% | 25.08 |
| Train Both | 3.95651 | 21.39% | 25.08 |

| Paired effect | Web nats saved | 95% interval |
|---|---:|---:|
| Freeze table, both encoder settings | 0.061944 | [0.056690, 0.067681] |
| Freeze encoders, both table settings | -0.001079 | [-0.002898, 0.000810] |
| Freeze table, fixed encoders | 0.061913 | [0.056644, 0.067727] |
| Freeze table, trainable encoders | 0.061976 | [0.056650, 0.067753] |
| Difference between those table effects | -0.000063 | [-0.001385, 0.001269] |

With trainable encoders, freezing the table changed edited accuracy
by -0.20 percentage points [-1.96, +1.66]. Full web revision count
changed by +0.007% relative to Train Both. First occurrences contributed
0.02850 nats of the saving. Other seen tokens added 0.01615 and
repeated pairs added 0.01733. These contributions partition the same
total over all targets.

## Verdict

The table effect exceeded 0.04 and the interaction interval fits
inside the 0.01 margin. The predicted 0.01 improvement from freezing
the encoders missed. Its interval spans zero. Use Train Encoders
with the tied table frozen for this continuation recipe. Both Frozen
also clears the web and accuracy margins. The two table-frozen arms
are too close to claim that updating the encoders is better.

## Updated hypothesis

The effect of training the shared table in this continuation is large
enough to account for nearly all of the earlier cross-study gap.
It does not explain the entire gap to Flat14. Freezing the table
simultaneously fixes the input representation, the vocabulary head
and its contribution to the gradient norm. The four arms cannot
separate those mechanisms. Compare independent copies initialized
from the same table and log clipping before changing the model
architecture. Do not generalize this result to training from scratch.
