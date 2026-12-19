# Is a bounded bf16 forecast replay within one percent?

Status: planned

## Question

How far was the [failed teacher](2026-12-19-tul-forecast-training.md#december-19-1615-chicago-repair-a-nonconvergent-replay)
from agreement, and how far are its actions and token costs from fp32 routing?

## Hypothesis

A few sampled probabilities close to their draws can flip after a change
in packing. Repeated disagreement can persist even when few actions
differ. A small action count need not imply a small loss difference.

## Predictions

Expect at least one repeated nonterminal route in the first four
Forecast-Aware batches, with one to ten decisions changing in a cycle.
Expect the first update magnitudes to match the failed attempt.
The successful fp32 run averaged 3.145 teacher passes. Allow four
passes and predict at most 1% residual disagreement. Also predict at
most 1% different actions versus fp32 and at most 1% relative change
in mean web and overall token cost, separately on each batch and arm.

Zero is exact agreement. Use the operator's 1% tolerance. If all
three comparisons pass on all four batches per arm, run a separate
bounded bf16 continuation from 12k. A residual above 1% blocks
that training batch. If the comparison fails, resume the existing
fp32-routing checkpoint at 12,276. Preserve both source checkpoints.
A missing cycle means the original failure was not reproduced.

## Method

Reuse seed 1 and the exact training rows, uniforms, optimizer and
schedule at 12,000 through 12,003. Start from the original Learned
Revision weights. Use the previous mixed-precision autocast path
including the teacher. Some reductions and controller operations
already use fp32. Stop at exact agreement or four forecast passes.
Return the sampled action and the feature used to choose it. Independently
compute one more decision on that route to count residual changes.
For diagnostics track the original iteration until convergence, a cycle
or the causal horizon. Count disagreements on actual eligible decisions
after the eight-token seed. Log cycle size and the size of each transition.

At the same pre-update weights, compare the bounded bf16 route with
the eager fp32 teacher. Keep the main differentiable pass in bf16
as in the gate training plan. Compare absolute differences in mean
cost divided by fp32-reference mean cost. Count eligible decisions,
scored targets and web targets separately. Take disposable bf16 steps
for reproduction only. Keep the exact held-out routing and full
gate quality requirements independent of this numerical tolerance.
