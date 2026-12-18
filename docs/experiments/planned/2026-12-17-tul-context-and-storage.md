# TUL contextual compression and state storage

Status: planned

## Question

Can a causal encoder choose how to group commitments without damaging
the six-pass cyclic history? Does adding a state store change the answer?
Can fewer full updates reduce actual cached request cost?

## Hypothesis

A contextual state can carry information across a variable split and
recover some of the positional information lost by averaging. Sparse
decay can retain useful evidence across records. An append-only store
can retain individual details at a higher cache cost. A learned split
and broad memory might need each other. These hypotheses concern the
added store, with the original cyclic cache still present.

## Predictions

One primary comparison. Integrated TUL will reduce mean web loss by
0.02 nats/token versus Token H-Net TUL and stay within five percentage
points of All-active TUL on edited 16-hop accuracy. Require a positive
paired lower bound for the loss saving and a lower bound above -0.05
for the accuracy change. The predicted magnitudes reflect the earlier
0.05948 cost of exchanging grouping decisions and the 0.03282 web gap
between full and temporary updates. The accuracy margin is a design
choice because a small web gain previously concealed a 60-point drop.
If both gates pass, advance combined storage and routing. If either
upper bound fails the gate, separate the losing dimension using the
crossed arms. Otherwise report an unresolved result and change the
design before extending it.

Secondary predictions and actions follow. All names refer to separately
trained arms. Expected values are planning bets, not observed results.

| Contrast | Prediction and anchor | Decision |
|---|---|---|
| Contextual TUL vs All-active TUL | Within 0.03 of the prior 4.62145 web loss and within five points of edited accuracy. A residual preserves the original input. | A larger loss implicates the encoder or adaptation before routing. |
| Token H-Net TUL vs Random Boundary TUL | Learned grouping saves 0.03 nats at the same count, about half the exchange penalty. | If it loses, keep fixed grouping for the storage decision. |
| Token H-Net TUL vs Contextual TUL | Expect a 0.04 loss cost from moving four-token positions. | Prefer fixed timing if the variable schedule offers no quality or compute advantage. |
| Raven TUL vs Broad TUL | Increasing slots per head from 4 to 32 with two writes recovers at least two points of edited accuracy, motivated by earlier symbolic width transfer. | Keep broad storage only if it earns quality against its measured cost. |
| Usage-Pruned TUL vs Broad TUL | Removing rarely read slots costs at least two points on delayed questions. Earlier reads missed useful writes. | Reject frequency eviction if delayed reasoning suffers. |
| Duplex Axial TUL vs Duplex Shared TUL | Expect an absolute web difference below 0.02 at matched events. Both retain all information. | Use shared positions unless axial earns the extra complexity. |
| Integrated TUL vs Broad TUL | Expect a smaller grouping penalty than without storage. Compare the two paired loss differences against zero. | If positive synergy is absent, choose by direct quality and cost. |
| Economical TUL vs All-active TUL | Half the records should save at least 10% of post-prefill time, with at least a ten-point edited accuracy penalty based on prior history experiments. | Advance compression only if the measured saving survives and edited accuracy stays within five points. |
| Continuous TUL vs Contextual TUL | A single carried continuous state saves less than 0.02 on web given the existing cyclic path. | If competitive with broad storage, prefer its bounded state. |

## Method

Use the seed-one strict mixed parent, the fixed 3,000-step mixed stream,
8 rows of 1,024 tokens, 23,273,012 scored targets, and the existing
six-pass WhiteMatter schedule with two gradient passes. Reuse the
completed all-active control at identical training exposure. Match its
web panel on shard 71 and the clean and edited chain and alias fixtures.
Keep every input record active. Carry a cheap recurrent encoder through
the row. Use its contextual embeddings in the four ordered projection
bins. Preserve token detail, coda and the eight-token decoder, whose
external input remains the thought. Only use observed tokens.

For the variable arms use a causal stopping decision after 2 to 6
observed tokens within each eight, plus a close at eight. Keep the
initial two records fixed. Use the same base hazard for random and
learned schedules. Train the learned hazard with a policy gradient
on real token losses after each decision and a past-independent
baseline. Log realized timing. This is constrained compression, with
no claim to unconstrained thought lifetime. Economical TUL instead
summarizes eight tokens into one active record and holds for eight.

Add a normalized residual store to the cyclic state before the detail
read and coda. Continuous TUL uses a recurrent vector, Raven TUL and
Broad TUL use sparse normalized writes with learned decay. Usage-Pruned
TUL adds eviction by cumulative read mass. The two duplex arms attend
to strictly earlier contextual and completed thought records with
shared or axial positions. They measure a synchronized two-stream
layout, not simultaneous device execution. Integrated TUL combines
broad storage with learned contextual grouping. No control is required
to win before training the integrated model.

Train compatible pairs concurrently on two CUDA streams in one locked
process. Use bf16, full Hydra configs, offline W&B, checkpoint recovery,
the UPS guard and a hard deadline before 16:00 Chicago time December 18.
Stop on numerical errors, broken causal checks or incompatible sources.
Resume only verified checkpoints. If interrupted, report completed
exposure for every arm and do not compare partial runs to full runs.

Score mean held-out web loss over 512 windows of 128 targets after
768 prompt tokens. Pool edited whole-vocabulary accuracy equally over
the two families and retain both offsets separately. Bootstrap 10,000
paired draws by window and by document within family. Report percentile
95% intervals. Use the original matched control scores and reproduce
them before relying on them. Secondary contrasts are exploratory.
Time cached generation on the same GPU with paired prompts and seeds,
full-vocabulary sampling and all decisions charged. Report first token,
request and post-prefill time, cache, work and real samples. Exclude
whole timing sets within one second of supervisor pauses. Compare to
the existing all-active decoder in the same timing session. Do not
derive an AR win from this comparison.

## Engineering checks before interpretation

Expect zero future-token effects and zero changes to already returned
states. Compare packed and streaming encoder, associative and duplex
paths to independent equations or step implementations within 1e-5
absolute fp32 error for small inputs, allowing 1e-5 relative tolerance.
Require gradients to agree at the same tolerance where tested. Exercise
both action paths, adjacent equal-time masking, selected writes and
usage eviction. For packed vs cached model logits require fp32 error
below 0.001 and matching choices. Report bf16 drift separately.
Require finite training gradients, a nonzero update in each trainable
branch, and compiled relative gradient error at most 0.1 against eager
on the first batch, as in the matched control. A failed check means
fix the implementation before interpreting the corresponding arm.
These are checks of exact mathematical contracts, not exploratory probes.

### Method clarification, December 17 before training

The sixth pair includes Integrated Duplex TUL to cross learned grouping
with axial storage as well. Expect at least 0.02 higher loss than Duplex
Axial TUL due to changing event locations. If this cost is smaller than
the grouping cost without a store, keep both interactions in the next
design. Otherwise keep the less expensive storage path. This is an
exploratory comparison. The primary prediction above is unchanged.
The learned rule uses all losses from the earliest possible affected
position through the following span, up to 14 tokens, and a leave-one-row-out
baseline. Record each pair's shared exposure and separate metrics under
one Hydra configuration and one offline W&B run. The reference is the
frozen completed matched continuation. Score each pair separately.
