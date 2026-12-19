# Can forecast signals and paired routing train and decode causally?

Status: planned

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
