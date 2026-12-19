# Does subtracting a sibling route's future loss improve TUL boundaries?

Status: not supported

## Question

Can giving the controller two routes on the same text improve web
loss and teach it where a boundary helps? This closes comparison 2
in the [four-comparison plan](../planned/2026-12-19-tul-forecast-training.md).
The other comparisons retain their original predictions.

## Hypothesis

Both routes face the same hard words. Subtracting one route's future
cost from the other's may remove irrelevant variation in the signal
that trains both boundary policies.

## Predictions

[Prediction 2](../planned/2026-12-19-tul-forecast-training.md#predictions)
was committed in `710db485` before training. It calls for 0.01 nats
saved on web text and at least 0.01 nats lost when exchanging lower
boundaries. The plan sets separate interval and work requirements.

## Method

[Paired Trajectory and the control](../../../lab/tul_forecast/paired.py)
start from the same Twice Learned checkpoint at 12k. Each arm sees
eight rows, two independent routing tapes per row and the same
optimizer schedule. Only the detached baseline differs. The control
key `other_document` excludes both routes of the current row. Adjacent
1,024-token windows can share a document. The unit of comparison is
the row.

The [trainer](../../../lab/tul_forecast/credit.py) continued through
15k on seed 1. Each arm saw 24,063,504 distinct scored targets,
including 18,288,000 on web text. Two routes give 48,127,008 target
evaluations per arm. Training took about 68 minutes on the 5090,
including the initial compile, cold restart and checkpoint writes.
Peak PyTorch allocation was 20.28 GiB. The [training record](../results/2026-12-19-tul-paired-credit/training.json)
includes the interval losses, first-step isolation check and zero
sampled state error on the cold replay at 12,005.

The [evaluator](../../../lab/tul_forecast/eval_credit.py) scored
512 held-out web windows of 128 targets after 768 prompt tokens.
The edited 16-hop panel has 256 chain and 256 alias documents with
two edited answers each. Intervals use 10,000 paired bootstrap draws
on the same windows, documents or exchange pairs. They describe one
training seed. The [summary](../results/2026-12-19-tul-paired-credit/summary.json)
contains the score archive digest, parent comparisons and route counts.

## Results

| Measure | Paired Trajectory | Other rows |
|---|---:|---:|
| Web loss in nats per token | 3.96716 | 3.97121 |
| Web loss reduction since 12k | 0.07791 | 0.07386 |
| Full revisions per 100 web tokens | 24.21 | 24.82 |
| Edited accuracy | 19.24% | 20.41% |
| Edited answer loss in nats | 3.37819 | 3.48411 |
| Loss added by exchanging lower boundaries | 0.00351 | -0.00056 |

Paired Trajectory saved **0.00405 web nats** with a 95% interval
of [0.00056, 0.00761]. It used 2.47% fewer full revisions on web
text, within the 5% allowance. Previously seen tokens outside repeated
pairs contributed +0.00310 nats to the saving. First occurrences
contributed +0.00217. Repeated pairs contributed -0.00123.

Edited accuracy changed by -1.17 percentage points [-3.52, +1.17].
This clears the registered -5 point margin. The controller spent
9.88% more full revisions on chain questions and 10.51% more on alias
questions. The lower edited loss therefore came with more work.
The results do not establish an accuracy increase.

Exchanging lower boundaries in Paired Trajectory added 0.00351 nats
[-0.00209, 0.00911]. The exchange changed full revision count by
less than 0.2%. The interval spans zero and excludes the predicted
0.01. The control exchange added -0.00056 [-0.00554, 0.00457].

## Verdict

The web improvement cleared zero. Both predicted magnitudes missed.
The boundary exchange leaves placement unresolved. Keep the measured
web gain separate from the proposed explanation. Both arms paid for
two routes during training. This study does not establish that
duplicating routes beats spending that compute on more unique text.
The estimator adds no inference branch, but training changes the
routes. Actual decode ms/token and the matched Flat14 comparison
remain open.

## Updated hypothesis

Credit assignment can improve web prediction a little while leaving
a large gap to the autoregressive reference. The next comparison gives
the controller access to the forecast that preceded a commitment.
Keep its original single-route objective so a change in inputs can
be distinguished from a change in training credit.
