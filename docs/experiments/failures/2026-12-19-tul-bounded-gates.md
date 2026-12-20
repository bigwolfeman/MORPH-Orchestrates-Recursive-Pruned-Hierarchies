# Does the precommit forecast improve the decision to revise?

Status: not supported

## Question

At the same two-token decision points, does adding the predicting
decoder state improve held-out web loss over a gate with a matched
projection of local encoder context?

## Hypothesis

The decoder knows what its current thought predicted. An unexpected
word can make another six-pass revision useful. The control sees
the committed word and group context but lacks that forecast.

## Predictions

[Prediction 1](../planned/2026-12-19-tul-forecast-training.md#predictions)
specifies 0.02 nats saved per web target, a lower paired 95% bound
above zero and at most five percentage points of edited accuracy
lost. Full revisions per web token must match within 5%.

## Method

Train both gates from the same Learned Revision weights at 12k for
3,000 updates. Use the original schedule, two-token local groups,
identical initial projections and inherited optimizer states. Each
arm saw 24,063,504 scored positions including 18,288,000 web targets.
The [bf16 decision](../successes/2026-12-19-tul-bf16-replay.md)
sets a four-pass limit with a separate residual check. The main
worker rejects any batch above 1% residual disagreement. Both
models use exact fp32 routing for held-out evaluation and bf16
for the main forward. Evaluate 512 web windows, 128 targets per
window, and 256 chain and 256 alias documents on the original panel.
Use 10,000 paired resamples. All intervals condition on one seed.

Two early launches stopped before training due to missing Python
references. Another launch reached the oscillating batch and exposed
a missing residual measurement in the training path. The diagnostic
path had counted it. [The regression test](../../../lab/tul_forecast/test_bounded.py)
compares the actions, teacher inputs and residual under both modes.
The successful pair restarted from the original 12k checkpoint.
The first scoring attempt failed on a fully padded batch tail.
The [padding test](../../../lab/tul_forecast/test_padding.py)
compares padded and unpadded controls and checks live scores.
The second scoring attempt used the entire original panel and weights.

## Results

| Measure | Forecast-Aware | Encoder Gate |
|---|---:|---:|
| Web loss in nats | 3.95899 | 3.95851 |
| Edited 16-hop accuracy | 20.80% | 21.19% |
| Edited answer loss in nats | 3.15760 | 3.38979 |
| Clean answer loss in nats | 3.14398 | 3.40454 |
| Full revisions per 100 web tokens | 24.71 | 25.09 |

Forecast-Aware saved -0.00048 web nats [-0.00382, +0.00296].
The interval spans zero and excludes the 0.02 prediction. The
two models both improved about 0.05 nats over the archived parent.
That shared improvement cannot be credited to forecast access.

Edited accuracy changed by -0.39 percentage points [-3.03, +2.15].
The answer loss fell on both edited questions, by 0.23218 nats
[0.13365, 0.33059], and clean questions, by 0.26056 [0.16382, 0.35624].
This secondary result concerns probabilities assigned to correct
answers. It does not establish a gain in greedy reasoning accuracy.
Full revisions changed by -1.52% on web, +4.08% on chain and
+3.72% on alias, all within the registered margin.

The [training record](../results/2026-12-19-tul-bounded-gates/training.json)
counts 386 residual changes in 12,031,752 eligible decisions, 0.00321%.
These occurred on 341 of 3,000 batches. Forecast-Aware required
3.359 teacher passes per update on average, including checks. Encoder
Gate used no extra decoder passes. The cold replay had zero sampled
state error. Peak PyTorch allocation was 12.33 GiB. Training elapsed
time in the update loop was 4,653 seconds. This is a stability
measurement. Direct comparisons with fp32 cover only four batches.

The [held-out record](../results/2026-12-19-tul-bounded-gates/summary.json)
includes the suffix checks. Encoder Gate had 62 changed bf16 states
on its first web batch after suffix mutation. Maximum absolute logit
drift was 0.375. The fp32 repeat had maximum drift 0.000126.
Neither changed any greedy token or earlier action. Forecast-Aware
showed no changed states on that check. Local files are under
`/mnt/old-home/morph-scratch/tul-fast-2026-12-19/20261219-173945-WtQR1qFN/`.
The completed evaluation is `eval-step15000-WYcWrlii`.

## Verdict

The predictive input did not earn its extra training work on web
loss. Keep the encoder gate as the simpler baseline for this comparison.
The result leaves differences smaller than the interval unresolved.
Full revision count is only one part of decode time. No matched
decode ms/token or Flat14 speed result follows from this run.

## Updated hypothesis

The forecast may be more useful for adjusting what the decoder
will say than for deciding when to run another full revision.
The next comparison holds timing fixed and changes the correction
input. The answer loss result makes that distinction worth testing.
