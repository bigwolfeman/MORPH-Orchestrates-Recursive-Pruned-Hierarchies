# Does feedback buy better web predictions at the same revision cost?

Status: planned

## Run order

December 19. These comparisons take priority. The
[smoke suite](../successes/2026-12-19-tul-forecast-smoke.md)
exercises the model paths. See the dated window notes below.

| Priority | Trained comparison | Shared starting weights | What varies |
|---|---|---|---|
| 1 | Forecast-Aware TUL vs Encoder Gate | Learned Revision at 12k | Which state informs the upper decision |
| 2 | Paired Trajectory TUL vs Other Document | Twice Learned at 12k | Which independent route supplies the baseline |
| 3 | Commitment Residual TUL vs Hidden Correction and Encoder Correction | Learned Revision at 12k | What signal changes the current thought after a local close |
| 4 | Persistent Forecast TUL vs Encoder Reset | Learned Revision at 12k | What signal enters the next thought after a full close |

[The three frozen-route corrections reached 15k](../failures/2026-12-19-tul-local-corrections.md).
The exact embedding residual missed both web targets. The [reset comparison](../failures/2026-12-19-tul-persistent-forecast.md)
completed all four training contrasts. Its small benefit is concentrated
on the first word after a reset.
Matched live decode timing remains open for the completed arms.
The local report proposes a separate control for the shared gain.

[Bounded gates reached 15k](../failures/2026-12-19-tul-bounded-gates.md).
The forecast did not improve web loss. Retain the fp32 checkpoint
as a reference only. Its earlier resume instructions are historical.

[Paired credit reached 15k](../failures/2026-12-19-tul-paired-credit.md).
The small web gain passed the interval check. The exchange test did
not establish better placement. Do not repeat this comparison on
resume. Its matched decode timing remains open.

Encoder Correction and Encoder Reset both ran through 15k. They use the same projection as
their partner with local encoder context in place of the forecast.
The smoke test disables the signal for the within-model comparison.
It cannot control for extra trainable capacity.

Keep the original [12k graph timing and continuation plan](2026-12-18-tul-two-learned-stages.md#run-order)
intact. Retain the 4K comparison, Fixed Pair TUL vs Learned Group TUL,
Position Read TUL vs Commitment Read TUL, and the 24k and 48k windows.
Keep the paper review's [one-decision likelihood calculation](../../tul-feedback-and-commitment-2026-12-19.md#3-what-does-our-web-loss-measure)
and [edited question pairs](../../tul-feedback-and-commitment-2026-12-19.md#5-require-both-stability-and-sensitivity)
as separate evaluation work.

## Question

Can a forecast made before a word was committed help choose the next
revision, correct the current thought or initialize the next one?
Does comparing two routes on the same document improve placement
without adding work during generation?

## Hypothesis

The [12k comparison](../../tul-feedback-and-commitment-2026-12-19.md#what-the-first-12k-updates-establish)
put Twice Learned 0.03668 nats behind Learned Revision. Exchanging
lower boundaries had little effect. A gate with access to its own
forecast can condition a revision on what the model expected. A
same-text baseline can remove the cost of predicting a hard document
from both routes. Test these claims independently.

## Predictions

Define saving as control minus intervention in held-out web nats
per target. These are prospective effect sizes. The smoke loss
played no role in setting them.

1. Forecast-Aware saves 0.02 against Encoder Gate. That is about half
   the 12k grouping gap. If it fails at matched work, keep the encoder
   gate for subsequent grouping tests.
2. Paired Trajectory saves 0.01 against Other Document and exchanging
   learned lower boundaries adds at least 0.01. Expect partial recovery
   because the estimator addresses document difficulty alone. If only
   loss improves, keep the training result and withhold attribution to
   placement. If neither improves, stop duplicating training routes.
3. Commitment Residual saves 0.01 against both correction controls.
   The current embedding and predicting state are already available,
   so expect a smaller gain than changing the gate. Reject the full
   vocabulary operation if it misses either quality comparison or
   makes sustained decoding slower than Hidden Correction.
4. Persistent Forecast saves 0.01 against Encoder Reset. Expect a
   larger saving on the first target after a reset than elsewhere.
   If only aggregate loss improves, report it without attributing the
   gain to continuity across resets.

Require the lower paired 95% bound on each saving above zero, and
the lower bound on edited accuracy change above -0.05. Report point
predictions separately. Use the same bounds for placement cost and
the difference between first-target and other savings, each against
zero. If a bound spans its margin, leave that claim open. Report
all four comparisons, including adverse ones.

## Method

Use isolated copies of the original 12k checkpoint. Train each for
3,000 further updates on mixed batches 12,000 through 14,999, eight
source rows of length 1,024 per update. This exposes each arm to
18,288,000 additional web targets. Use identical masks, initialization
seeds, bf16, the original six cyclic passes and the original 48k
schedule at the same index. Resume the parent's optimizer state on
inherited tensors. Initialize new projection state identically within
each comparison. Save independent restart files every 750 steps with
the sampler, route RNG and optimizer. Require a cold replay before
relying on a restart. Preserve the original checkpoints untouched.

Keep the two trajectories independent within a row and match both
random tapes across the paired arms. Count both evaluations as
training work. For the correction and reset comparisons keep the
parent routing encoders and their embedding input frozen across
partners so the decisions stay aligned. Assert identical masks
before comparing positions. In the gate and credit comparisons
allow learned actions to differ. Require realized full revisions per
web token within 5% relative to the control for a matched-work claim.
Report all costs even if the comparison misses this limit.

Batch the detached replay across rows before the long run. Check the
optimized path against the exact live teacher on the same prefixes.
Require identical actions and greedy tokens, with fp32 logit error
below 0.001. Charge teacher time and all vocabulary projections. Log
full Hydra settings and hashes to offline W&B. Record distinct targets,
evaluated targets, elapsed training time and peak memory separately.

Use the original [evaluation protocol](2026-12-18-tul-two-learned-stages.md#method)
for held-out web windows, edited 16-hop questions, lower-boundary
exchange and 10,000 paired bootstrap resamples. Report sustained
batch-one decode ms/token at 128 and 256 outputs after 768 prompt
tokens. Require live cache equivalence and include sampling, routing,
terminal work and the full residual calculation. Retime Flat14 in the
same session. Use the original 5% speed and 0.04 nat quality margins
against Flat14 before recommending a decoder. Keep prompt cost separate.

### December 19, 14:59 Chicago, first interruptible window

Prepare the batched gate first, with the paired credit run using the
5090 while that implementation is under way. The paired comparison
has no forecast replay dependency. Leave the comparison priorities and
predictions unchanged. The GPU lease ends by 16:27 Chicago. Stop early
enough to seal both states together and evaluate the last matched
checkpoint if time permits. Label any intermediate scores provisional.
Use the same two route tapes for both arms. Expect identical first
token costs and different gradients on both policy heads. Require
the original restart checks on the first update after four steps in
a fresh process. A mismatch blocks continuation. Count both paths
in throughput and each source once in the exposure totals.

### December 19, 15:04 Chicago, batched gate acceptance

For the gate comparison, score a proposed set of full closes in
parallel. Recompute the actions using the same uniforms and the
state that predicted each just-committed word. Repeat until all
decisions agree. In exact arithmetic each iteration fixes at least
one more decision in each sequence because that decision can only
depend on earlier actions. Reject a nonconvergent batch. The encoder
control can compute its actions directly. Charge all extra passes.

Before the first gate update, compare against the live cache in fp32
on a full web row and the first synthetic row from batch 12,000.
Use the original training draws. Require the exact action and greedy
ID matches and 0.001 logit limit above. Expect zero teacher decoder
passes for Encoder Gate and at least one for Forecast-Aware. Require
identical inherited parameter and optimizer states and nonzero updates
to both projections. Require the same cold replay as for paired credit.
A failed check blocks the gate continuation. If there is time after
paired scoring, start this comparison and save before the cutoff.

The internal key `other_document` denotes other rows in the same
batch. The [stream builder](../../../lab/tul_stages/stream.py) packs
consecutive web positions, so adjacent rows may share a document.
Interpret this comparison as same-row versus other-row credit. This
clarification changes neither the predictions nor the estimator.

### December 19, 16:15 Chicago, repair a nonconvergent replay

The first attempt `qzcv3uv3` matched the live cache in fp32 and
changed both projections. Before its first checkpoint the detached
bf16 teacher exhausted all 509 passes without agreement. Preserve the
attempt. Restart both gates from the same 12k parent. Repacking can
change rounding near a sampled threshold. This is a hypothesis.

Use fp32 for the complete detached teacher and for the differentiable
routing probabilities in both arms. Retain bf16 for the main cyclic
core, decoder and token loss path. Keep the same inputs, draws and
quality criteria. Require a fixed point on every batch, zero repeated
nonterminal routes, and exact action agreement between the teacher and
the recomputed policy. Detect a repeated route and fail immediately.
Do not accept a partial route or resume from the failed worker.

### December 19, 16:26 Chicago, resume the gate pair at 12,276

The [first gate window](../results/2026-12-19-tul-forecast-training/window1.json)
covers 276 of 3,000 updates per arm and 1,682,496 distinct web targets
per arm. Resume both states together. The local checkpoint is
`/mnt/old-home/morph-scratch/tul-gate-2026-12-19/20261219-161704-c07YVhfl/step12276.pt`.
Its SHA-256 matched the digest on readback. Keep this directory and
the reference directory `20261219-161600-MvL5XdsL` for the parity
and replay checks. Use the [bounded gate command](../../../lab/tul_forecast/README.md#bounded-training-windows)
with the sealed file and a new deadline. Another 2,724 updates remain.
The full gate evaluation and matched timing remain open.

The repaired run used fp32 routing with eager teacher execution.
A full web row and a synthetic row gave 2,028 scored positions per
arm. Both matched every live action and greedy token. Maximum fp32
logit error was below 0.00037. The fresh process reproduced the
12,005 update with zero sampled state error on both arms. Training
averaged 3.145 extra teacher passes for Forecast-Aware and zero for
Encoder Gate. No repeat occurred in this window. Precision and teacher
execution mode both changed, so this does not isolate the original
cause. The [interval log](../results/2026-12-19-tul-forecast-training/window1.csv)
records training batches. Its losses do not rank the gates on held-out text.

### December 19, 17:36 Chicago, start the bounded bf16 pair

The [precision decision](../successes/2026-12-19-tul-bf16-replay.md)
allows bounded routing. Restart both gates at 12k on the unchanged
matched schedule. Preserve the fp32 attempt at 12,276. Use four
forecast passes at most, stopping on exact agreement. If the fourth
pass still changes actions, count the residual with one additional
teacher pass. Charge that pass. Train on the fourth actions and the
features that sampled them. Reject residuals above 1% on any batch.
Apply the same full-precision cache checks and cold restart as before.
The held-out comparison uses exact fp32 routing for both models.
Neither the quality predictions nor the matched work requirement changes.

### December 19, 17:41 Chicago, frozen local corrections

After gate evaluation, run all three local arms together under the
same GPU lock. The [worker](../../../lab/tul_forecast/local_job.py)
excludes the lower and upper encoders and tied embedding table from
the optimizer. Each step must produce identical local and full masks
on the three arms. Require all frozen weights to equal their parent
at evaluation. Use fp32 routing, bf16 forward, the original optimizer
state on trainable tensors and identical new projections. Process each
segment between full closes independently. Use the same detached
precommit source convention as the live decoder. Charge the residual's
full vocabulary expectation at every cheap correction.

Require agreement with the live cache on a web and synthetic row,
including both masks, greedy IDs and maximum fp32 logit error below
0.001. Require nonzero adapter updates and cold replay. A failed check
blocks the comparison. If interrupted, save the three models together.
The held-out comparison must show the same revision counts and masks
for all arms or the local contrast is invalid. Keep the registered
15k endpoint. Score a partial checkpoint only as an interim result.

### December 19, 19:03 Chicago, evaluation padding correction

The first 15k gate evaluation stopped on the encoder control. One
question batch had 160 padded post-seed pairs but only 156 packed
feature slots. Copy only the available pairs, require every missing
slot to be ineligible and leave padded features at zero. Apply the
same indexing to all three encoder controls. Score the entire panel
again on the same sealed checkpoint, targets and draws. Preserve the
failed output directory. The training rows included full-width web
rows. This repair does not change their valid features.

### December 20, 00:12 Chicago, reset continuation

The [freeze comparison](../successes/2026-12-20-tul-what-to-freeze.md) runs first.
Comparison 4 then trains Persistent Forecast and Encoder Reset using
the same frozen embedding and boundary encoders. Keep the incoming
gain through local corrections until the next full close. Use the
[reset worker](../../../lab/tul_forecast/reset_job.py) and [recipe](../../../lab/tul_forecast/reset.yaml).
One shared differentiable core pass supplies all bases per arm.
Recompute the detached decoder with the new incoming bases until
they agree on the fixed boundaries. Require the training predictions
at full closes to agree with the teacher. Count all extra decoder
passes. The encoder control uses the closing local mean directly.
Require unchanged frozen weights, identical masks, the original live
fp32 checks, persistence across a local correction, nonzero projection
updates and cold replay. Mark the first scored word after each full
close with the action at the preceding word. For the first-target
contrast, resample whole windows, then recompute each token-weighted
mean and their difference.
