# Is a bounded bf16 forecast replay within one percent?

Status: supported

## Question

How far was the [failed teacher](../planned/2026-12-19-tul-forecast-training.md#december-19-1615-chicago-repair-a-nonconvergent-replay)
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

## Results

Both first-step adapter updates matched the recorded magnitudes exactly.
At step 12,002, Forecast-Aware changed 135, 6, 1, 1 and 1 actions.
The route repeated with period two. One of 4,052 eligible decisions
kept flipping, 0.02468%. The four-pass mask differed from the fp32
reference on two decisions, 0.04936%. Web loss differed by 0.00198%
on that batch. The other three Forecast-Aware batches settled.

Across all eight arm-batches the maximum action difference from fp32
was 0.04973%. The maximum relative changes in mean cost were 0.04952%
on web text and 0.04280% on all targets. See the [records](../results/2026-12-19-tul-bf16-replay/summary.json)
and [comparison code](../../../lab/tul_forecast/precision.py). Offline W&B
run `acifjb88` used a fresh copy of the parent.

## Verdict

Supported on the registered four batches. All eight comparisons
were within 1%. The original exact equality check turned one changing
decision into hundreds of wasted passes.

## Updated hypothesis

A bounded teacher can recover useful training throughput. The
comparison holds weights fixed within each batch. It cannot predict
whether the final trained weights will agree after 3,000 updates.
Track residuals throughout and evaluate the resulting pair.
