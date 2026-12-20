# Does the next thought use a forecast from before the reset?

Status: not supported at the predicted magnitude

## Question

Does carrying the decoder state that predicted the last word before
a full close improve the incoming thought? Is the effect strongest
on the first target after that close?

## Hypothesis

A forecast from the end of one thought can already constrain the
beginning of the next. The new base condition can retain a small
projection of that forecast through subsequent cheap corrections.

## Predictions

[Comparison 4](../planned/2026-12-19-tul-forecast-training.md#predictions)
predicts 0.01 web nats saved against Encoder Reset. The first target
after a full reset should gain more than other targets. Require
positive lower bounds on both savings and a lower bound above -0.05
for the difference in edited accuracy.

## Method

The [reset worker](../../../lab/tul_forecast/reset_job.py) took 3,000
matched updates per arm starting at Learned Revision step 12,000.
Both models saw 24,063,504 scored positions, including 18,288,000
web targets. Both froze the token table and encoders. The only
difference in the reset projection was the local encoder mean
versus the decoder forecast. Keep all committed words and full
revisions intact. Persistent Forecast modifies the incoming base
and uses that base for later corrections.

The [training record](../results/2026-12-19-tul-forecast-training/training.json)
includes full-size forced checks and zero sampled cold replay error.
The [intervals](../results/2026-12-19-tul-forecast-training/training.csv)
charge every extra detached decoder pass. Both arms use the same
six-pass core. The [held-out record](../results/2026-12-19-tul-forecast-training/summary.json)
verifies identical boundary masks and frozen tensors. The evaluator
resamples 512 web windows together, then recomputes the pooled
first-target and remaining-target losses. Accuracy intervals resample
edited documents by family. All intervals use 10,000 draws and one
training seed.

## Results

| Scored targets | Count | Persistent Forecast | Encoder Reset | Web nats saved and 95% interval |
|---|---:|---:|---:|---:|
| All | 65,536 | 3.895084 | 3.895776 | 0.000692 [0.000177, 0.001198] |
| First after reset | 16,358 | 3.912853 | 3.915432 | 0.002579 [0.001425, 0.003745] |
| Other | 49,178 | 3.889174 | 3.889238 | 0.000064 [-0.000455, 0.000571] |

The first-target saving exceeded the other-target saving by **0.002515
nats** [0.001301, 0.003740]. The first target accounted for about
93% of the total measured saving. Edited 16-hop accuracy was 21.09%
versus 21.00%, a change of +0.10 percentage points [-0.68, +0.88].
The two arms had identical revision counts on every panel.

The exact detached teacher took 269.64 decoder passes per training
batch on average. The matched update loop took 13,485 seconds.
Peak PyTorch allocation was 10.92 GiB. The inference cache has the
previous forecast available already. This training overhead cannot
be converted into a decode latency claim.

## Verdict

Both savings clear zero, and the edited accuracy margin holds.
The main effect is less than one tenth of the 0.01 prediction.
The timing of the effect supports the transition hypothesis.
The size of the effect does not justify making this training method
the default. Sustained generation time remains an independent test.

## Updated hypothesis

A short handoff at a full reset may recover most of the benefit.
A future matched comparison can inject the same projection only
on the first decoder step. That intervention would still have
downstream effects through the decoder recurrence. The present
stratification does not prove that later access is unnecessary.
Keep the [tied-table result](../successes/2026-12-20-tul-what-to-freeze.md)
separate. Both reset arms used the same fixed table.
