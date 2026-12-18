# TUL contextual compression and state storage

Status: not supported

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

## Results

Not supported. Integrated TUL saved 0.000145 nats per web token versus
Token H-Net TUL, paired 95% interval [-0.000249, 0.000531]. Compared
with All-active TUL, edited accuracy changed by -21.97 percentage
points [-25.20, -18.65]. The entire interval missed the five-point
margin. The original control replayed its archived results exactly.

### All trained arms

Web loss measures nats per token. The two accuracy columns give
percent correct out of 1,024 answers each. Times are milliseconds for
128 new tokens, measured after prefill and for the whole request.
The control column shows the after-prefill time of All-active TUL
in the same session. Its web loss was 4.62145, clean accuracy 89.36%
and edited accuracy 88.48%. Do not compare time across sessions
without this reference.

| Arm | Web loss | Clean | Edited | Decode | Request | Control decode |
|---|---:|---:|---:|---:|---:|---:|
| Contextual TUL | 4.62092 | 86.62 | 85.94 | 379.94 | 501.18 | 368.81 |
| Token H-Net TUL | 4.66776 | 65.33 | 64.65 | 395.33 | 521.00 | 368.81 |
| Broad TUL | 4.62111 | 89.36 | 87.89 | 388.72 | 513.43 | 364.88 |
| Integrated TUL | 4.66761 | 67.19 | 66.50 | 404.61 | 526.49 | 364.88 |
| Random Boundary TUL | 4.66641 | 34.08 | 33.50 | 386.16 | 507.83 | 361.80 |
| Economical TUL | 4.74870 | 20.80 | 21.68 | 239.05 | 361.37 | 361.80 |
| Duplex Shared TUL | 4.62113 | 89.36 | 87.99 | 386.52 | 507.37 | 364.73 |
| Duplex Axial TUL | 4.62107 | 88.57 | 87.11 | 387.84 | 512.08 | 364.73 |
| Raven TUL | 4.62102 | 89.84 | 87.89 | 382.87 | 501.80 | 357.29 |
| Usage-Pruned TUL | 4.62145 | 88.96 | 87.01 | 388.17 | 508.67 | 357.29 |
| Continuous TUL | 4.62125 | 87.99 | 87.01 | 377.29 | 495.92 | 359.37 |
| Integrated Duplex TUL | 4.66757 | 66.50 | 64.94 | 403.00 | 527.56 | 359.37 |

### What changed

The three estimates of the cost of learned grouping were 21.29,
21.39 and 22.17 accuracy points without an additional store, with
broad memory and with the axial table. Broad storage reduced the web
grouping penalty by 0.000334 nats [-0.000239, 0.000906]. It raised
edited accuracy by 1.86 points [0.20, 3.52] for the learned schedule.
The extra store cannot account for most of the deficit.

The learned policy gained 31.15 points [27.64, 34.77] over random
placement at the same number of records. Its web saving was -0.00135
[-0.00383, 0.00114]. The predicted web gain did not materialize.
Learned and random placement had different split distributions.
During the final 500 training steps Token H-Net TUL closed after four
tokens in 85.15% of complete spans. Random Boundary TUL did so in
70.11%. The comparison cannot isolate the effect of context from a
stronger preference for the old four-token schedule.

The contextual encoder stayed inside both quality margins. The learned
schedule cost 0.04684 nats with that encoder. No storage alternative
earned a clear web advantage. Four versus 32 slots gave identical
pooled edited accuracy with a paired interval of [-1.56, 1.56] points.
Read-frequency eviction changed edited accuracy by -0.88 points
[-2.54, 0.78]. The predictions of a two-point benefit from more slots
and a two-point cost from eviction both missed their point targets.
The two rotary layouts differed by 0.000058 nats, and the continuous
vector saved less than 0.02 versus Contextual TUL. Adding learned
splits to the axial table cost 0.04650 nats.

Economical TUL used 15 incremental records instead of 31. It saved
122.75 ms [116.53, 128.88] after prefill and 118.85 ms [112.53, 124.47]
on the full request. It lost 66.80 edited accuracy points. No faster
arm met the reasoning margin.

### Audit and reproduction

All six training pairs completed 3,000 updates. Each arm scored
23,273,012 targets. All six quality and six timing jobs exited zero.
The UPS guard stopped attempts before training and during the storage
pair. A terminal session ended during recovery. The persistent queue
reloaded the sealed step-32 checkpoint. On the overlapping step 48
log, both losses and gradient norms reproduced exactly. The interrupted
retention timing attempt was discarded. The retry completed.

The [audit](../../../lab/tul_stores/audit.py) checked 648 timed requests
and independently recomputed 84 paired quality intervals. Filtering
retained 154 of 216 matched triples, covering all 12 prompts per session.
The maximum fp32 logit error on forced inputs was 0.000239 or less.
Greedy IDs and decisions matched in fp32. With bf16 the decisions
matched, but up to eight of 128 greedy IDs changed. The
[aggregate file](../results/2026-12-17-tul-context-and-storage/summary.json)
includes every arm, interval, run ID, artifact digest and cache check.
Training and evaluation code is in the [storage lab](../../../lab/tul_stores/README.md).
Data variation on one seed does not establish variation across seeds.

## Verdict

Not supported. The second store did not bring variable grouping within
the reasoning margin. Preserve full public revisions and four-token
records as the reference. Use the storage results only for additional
readers over full cyclic history.

## Updated hypothesis

Earlier facts may be sensitive to a change in how the model represents
four-token groups. The [history and question comparison](../successes/2026-12-18-tul-history-or-question.md)
changes these parts separately. [Deferred publication](../successes/2026-12-18-tul-deferred-publication.md)
tests whether to vary the time of execution while keeping every record.
