# Can forecast signals and paired routing train and decode causally?

Status: supported

## Question

Can a decision use the state that predicted a newly committed word?
Can a cheap correction use the embedding error of that prediction?
Can a forecast affect the new condition after a full close? Can two
independent trajectories on the same text supply a valid training
baseline? This is a functional test before any comparison of quality.

## Hypothesis

The [paper review](../../tul-feedback-and-commitment-2026-12-19.md)
suggests that the controller may need the forecast that preceded a
commitment. The existing caches and the six-pass cyclic reader can
support that signal without revealing the next word. Paired credit
changes only the training estimator.

## Predictions

1. The first eight tokens seed the original cache. Predictions through
   a changed target must stay causal. In fp32, expect zero differing
   actions and greedy IDs, and maximum logit error below 0.001 between
   cached and packed scoring on the same actions. If this fails, repair
   alignment before interpreting any result.
2. Each arm must change its intended computation on real data. Expect
   a nonzero gate score change, correction change or post-reset change
   when its forecast signal is removed. Require an actual change of
   decision on a draw between the two gate probabilities. Check the
   true word embedding minus the full expected embedding against the
   definition. A dead signal or a future-dependent prediction blocks
   that arm.
3. Expect a finite bf16 forward, backward and optimizer update for
   every arm, with nonzero gradients and updates on its intervention
   parameters or routing heads. The sibling baseline must cancel
   identical returns, exclude the current action's own token and mask
   padding. The unrelated-text control must exclude both copies of the
   current document. A failure blocks the paired comparison.
4. Expect exact replay for a fixed seed on live cached generation,
   including both sets of boundary decisions. A mismatch blocks
   timing. Save examples locally. No claim about speed or loss ranking
   follows from this smoke test.

## Method

Test one resident model at a time on the local 5090 under the GPU
lock, with manual stop, one CPU thread, Hydra and offline W&B. Use
the [first window](../planned/2026-12-18-tul-two-learned-stages.md)
step 12,000 checkpoint read-only. Reuse two real web rows beyond the
completed continuation and the separate web panel. Score only after
the seed. Use a short padded training batch, independent routing draws
and controlled draws to ensure both local and full events occur.
Take one throwaway optimizer step per variant. Do not write into any
training run. Stop on CUDA memory pressure and report incomplete arms.

| Priority | Arm | Where the signal goes |
|---|---|---|
| 1 | Forecast-Aware TUL | The upper gate sees the decoder state from before commitment. Compare a matched encoder-only gate. |
| 2 | Paired Trajectory TUL | Two routes share a document and compare future losses. Match the two-draw unrelated-text control. |
| 3 | Commitment Residual TUL | Modulate the local correction with observed minus expected embedding. Compare a projected hidden state. |
| 4 | Persistent Forecast TUL | Modulate the next full condition with the last forecast, preserving that gain through local corrections. |

The gate and modulation arms start from Learned Revision TUL. The
paired estimator starts from Twice Learned TUL. Reconstruct detached
forecast inputs on the exact causal trajectory before the differentiable
packed pass. Verify full resets, cheap corrections and unclosed tails.
Log peak allocation, observed throughput and component changes. Keep
the original 4K, fixed-revision controls, commitment readout and 24k
and 48k windows in the backlog. No long jobs in this test.

## Results

The [smoke launcher](../../../lab/tul_forecast/smoke.sh) exited 0 on
the RTX 5090. [Per-arm results and source hashes](../results/2026-12-19-tul-forecast-smoke/summary.json)
record offline W&B run `uf34tgyw`. The [recipe](../../../lab/tul_forecast/smoke.yaml)
fixes the checkpoint, draws and masks. The local directory is
`ignored/experiment-artifacts/2026-12-19-tul-forecast-smoke/20261219-120605-IhzigfKx/`.
It contains the frozen configuration, console log, W&B files and private
`samples.json`. The original runs received no updates.

| Variant | Largest packed vs cached logit difference | Live effect of the intervention |
|---|---:|---|
| Forecast-Aware TUL | 0.000153 | Full-close probability moved by 0.09950. A controlled draw flipped the decision after word 26. |
| Encoder Gate control | 0.000138 | Probability moved by 0.09996. The controlled decision flipped after word 14. |
| Paired Trajectory TUL | 0.000166 | Both policy gradients changed relative to Other Document. |
| Other Document control | 0.000166 | Identical per-token costs on the two matched routes. |
| Commitment Residual TUL | 0.000151 | The embedding residual matched the direct calculation exactly. The next logits moved by up to 0.184 after word 12. |
| Hidden Correction control | 0.000139 | Next logits moved by up to 0.122 after word 12. |
| Persistent Forecast TUL | 0.000191 | Next logits moved by up to 0.215 after the full reset at word 10 and 0.118 after the correction at word 12. |

The gate checks select a draw between probabilities with the projection
enabled and disabled. They test whether the decision reaches the next
prediction. They cannot estimate how often this happens naturally.
The control also changes decisions. These projections start untrained.

All seven variants preserved both boundary masks and greedy IDs on
the 24 scored targets after a 17-token prefix. Mutating the suffix
preserved cached predictions through the first changed target exactly.
The largest packed prefix difference was 0.000101 or less. With
forecast inputs, packed and cached upper probabilities differed by
less than 0.0000001. After each update, two seeded generations agreed
on all 12 emitted IDs and both action traces.

Each update scored 75 distinct web positions across two rows. The second row had five padding tokens.
The two trajectory variants scored both draws, 150 positions each.
All seven updates had finite gradients and changed every monitored weight.
The largest absolute difference between corresponding gradient
entries was 0.001920 on the lower head and
0.001754 on the upper head before clipping. The four CPU tests in
[test_paired.py](../../../lab/tul_forecast/test_paired.py) passed.
They include exact enumeration of the Bernoulli policy gradient.

Peak PyTorch allocation was 4,647.42 MiB. Peak reservation was 5,108 MiB
under a 10 GiB cap. The five forecast paths processed 53.7 to 66.0
scored positions/s. The paired paths processed 260 to 261, counting
both replicas. These single eager steps include the detached replay
where applicable. They do not measure steady-state training or decode
ms/token.

## Verdict

Supported for the specified smoke inputs. All four interventions
changed their intended computation and passed the causal checks.
The test covers fp32 score agreement and a bf16 update. It does not
establish bf16 equivalence, long-context stability or a quality gain.

## Updated hypothesis

The next question is whether seeing the forecast puts full revisions
at more useful positions for the same amount of work. Compare against
the encoder gate first. Keep paired credit separate so the controller's
inputs and its loss do not change together. See the
[training plan](../planned/2026-12-19-tul-forecast-training.md).
