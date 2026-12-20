# Does grouping twice make the expensive loop worth its cost?

Status: planned

## Run order

December 20. [All five 12k quality curves and matched live timings](../../tul-window-2026-12-20.md)
are available. The 4K capacity study also finished. Keep the original
48k predictions below. The next continuation milestones are 24k and
48k. The readout study has its own checkpoints.

December 19 amendment. The [forecast and paired training comparisons](2026-12-19-tul-forecast-training.md)
go first. The original 12k weights remain reserved for the outstanding
cached graph timing against Flat14. Resume the order below after the
priority comparisons. This changes scheduling only. All original
predictions, controls and continuation checkpoints remain in place.

December 18, before implementation. The first window gives a matched
comparison of web loss and sustained generation. Finish each scheduled
curve even if an intermediate quality ranking reverses. A window is a
resumable unit of work. Stop at the operator's cutoff, even mid-window.

| Order | Models on the local 5090 | Cumulative updates | Decision |
|---|---|---:|---|
| 1 | Flat14, then Twice Learned TUL alongside Learned Revision TUL | 12k | What does learning the lower boundary buy when the upper boundary already moves? Measure live cost immediately. |
| After 1 | [4K context comparison](../successes/2026-12-18-tul-4k-context.md) on isolated copies of Flat14 and Twice Learned TUL | 512 extra per copy | Does 4K fit and keep enough throughput to justify a long context run? |
| 2 | Fixed Pair TUL alongside Learned Group TUL | 12k | Does learning the lower boundary help only when the full revision can move too? |
| 3 | [Position Read TUL and Commitment Read TUL](2026-12-18-tul-commitment-readout.md) | 12k | Can the decoder use several alternatives prepared by a single revision? Reuse the unmodified Fixed Pair TUL result from window 2. |
| 4 | Flat14, then both original TUL pairs | 24k, then 48k | Complete the four-arm comparison and the matched autoregressive baseline. |

The 4K comparison and window 3 are separate studies. Their results cannot change
the original four arms. Never substitute a winner for a control midway.
Run Flat14 separately. Keep only one pair active at once. Use the GPU
lock and one CPU worker. Checkpoint model, optimizer, schedule,
sampler, controller draws, stream cursor and source digests together.
Use the 48k learning rate schedule from the first step in every arm.
Do not restart warmup at a window boundary. Check digest and replay
consistency before continuing an interrupted pair.

### Budget on the 5090

The [last pair](../successes/2026-12-18-tul-longer-grouping.md) processed
12,033 positions/s combined during training. Its 9k fresh updates
including evaluation took 242 minutes on the host. [Flat14](../../tul-flat14-2026-12-15.md#what-was-matched)
previously processed 55,500 mixed positions/s. Linear extrapolation
gives about 5.4 hours per TUL pair to 12k including the earlier overhead,
plus 0.5 hours of Flat14 training. Budget about 45 hours for the main
study and another 5.4 for window 3 at those rates. This excludes the
4K comparison, new kernel work and extra timing panels. Variable lengths, padding and
operator pauses can change these estimates substantially. Reforecast from
the first 3k of real training using elapsed time and completed updates.
Store large artifacts on BigAssDrive. A previous two-model restart
file was about 4.3 GB. Check space against the new file sizes.

## Question

If the decoder can correct a thought cheaply after a local commitment,
does it help to learn both the local boundaries and the boundaries
between full cyclic revisions? Can a second learned stage beat a single
learned stage before the latter catches up with fixed grouping?

## Hypothesis

A new word can rule out one continuation without invalidating the
whole thought. A cheap update can keep the decoder on course. The
costly decision is when several such commitments have changed enough
to justify a new six-pass revision. A short group can stay individually
available to that revision even if it never ran the full loop itself.

The [earlier two-level test](../../tul-hierarchy-2026-12-17.md) chose
records to promote. It could leave a failed promotion out of the later
cyclic history. The [history intervention](../successes/2026-12-18-tul-history-or-question.md)
found substantial recoverable error in earlier facts. Here every local
group contributes to the next full record. Each one also remains
addressable through the existing detail reader.

The [original H-Net, Figure 3 and section 3.1](https://arxiv.org/html/2507.07955v1#S3.SS1)
provides a reason to compare the two training curves directly.
At XL scale, the two-stage and one-stage models passed the BPE
Transformer on validation bits per byte after 30B and 100B bytes.
Using their 1,792 GPT-2 tokens per 8,192 bytes gives approximately
6.6B and 21.9B token equivalents. [Cartesia's later comparison](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1)
uses a different training recipe and reports downstream scores.
Neither gives a crossover budget for grouping existing tokens in TUL.

## Predictions

1. The main contrast is Twice Learned TUL against Learned Revision TUL
   at 48,000 updates. I expect 0.02 nats per web token saved by letting
   the first stage move, with no more than five points of edited
   accuracy lost. The loss prediction is close to the 0.02516 difference
   between learned and random placement with aligned resets. Use zero
   saving and -0.05 accuracy difference as the two margins. Require
   positive lower paired 95% bounds for both. A negative upper bound
   for either opposes the claim. Otherwise call it unresolved.
2. I expect Twice Learned TUL to stay within 0.04 web nats and five
   edited points of Fixed Pair TUL. Two-stage grouping may improve the
   learned comparison and still lose to the fixed design. Retain the
   fixed design for deployment comparisons if either bound fails.
3. On web windows I expect exchanging the first-stage boundary traces
   between paired documents to add at least 0.01 nats per token in
   Twice Learned TUL. This is one sixth of the earlier [score exchange
   cost](../../tul-running-budget-2026-12-17.md). Require a positive
   lower bound above zero before attributing a benefit to placement
   within the domain. If absent, train with a length distribution per
   domain before investing in a more expensive boundary encoder.
4. At 256 outputs I expect Twice Learned TUL to use 10% less time per
   token after prefill than cached Flat14. The [prior live decoder](../successes/2026-12-18-tul-graph-versus-autoregressive.md)
   saved 16.12%. The second decision costs time. For a speed win require
   a positive paired 95% lower bound on 0.95 times Flat14 decode ms/token
   minus TUL decode ms/token. Report time to first token and full requests
   separately. Neither decides which decoder advances.
5. I expect a residual web deficit of at least 0.20 nats/token against
   Flat14. The [matched web-only comparison](../../tul-flat14-2026-12-15.md#what-does-the-speed-buy)
   found a 0.570 gap before synthetic training. More web exposure alone
   may leave a substantial deficit. Require a 95% upper bound below
   +0.04 nats/token on TUL minus Flat14 for comparable language quality.
   Report speed and web quality separately. Require both for a decoder
   recommendation and preserve the edited reasoning margin in prediction 2.
   If only speed passes, work on how the latent supplies token detail.
   If only web quality passes, optimize recurring work per output.

## Method

### December 18, 23:24 Chicago, restart after failed replay

The first step-33 replay matched the data, rates and aggregate training
metrics at the specified tolerance. It failed on 75 of 13,504 sampled
parameter and optimizer values. Maximum absolute error was 0.000373.
Retain both archived attempts, including offline W&B runs 883sn7sc and
tpolpqd1. Do not advance from that checkpoint. The cause was unresolved.

Restart from the original mixed parent and the same stream, with
deterministic PyTorch operations and the deterministic cuBLAS workspace
for all arms. Require identical hashes across all model parameters and
optimizer tensors before update 33, then apply the unchanged tolerances
after it. A mismatch before the update indicates restoration drift.
A match before and a mismatch after directs attention to execution of
that update. The new attempt series has its own checkpoint namespace.

### December 18, 23:16 Chicago, change in supervision

Wolfe requested removal of the UPS guard. The first two attempts
stopped on CPU spikes while scoring the initial models. We stopped
the third attempt before any optimizer update to reload the supervisor.
Thereafter only an explicit operator action requests a pause or stop.
Remove the 100 ms training sleep as well. Keep the GPU lock and
checkpoint checks. Exclude manually interrupted timing sets and
report them. Do not pool training throughput across these settings.

### December 18 interruption check, before the first update

Treat a window as a resumable portion of a single training schedule.
Save a full checkpoint at step 32 of each training group and a
reference for the next update. Restart the worker from disk and
repeat that update on the same row indices and policy draws. Expect
identical step, target counts, scheduled rates and actions, with loss
and gradient norm within 0.00001 relative or 0.000001 absolute error.
Check samples of updated parameters and optimizer state as well. The
same checkpoint, inputs and RNG states make zero the expected error.
Count the update once. On a mismatch stop and repair restoration before
training further. Reject an incomplete or changed checkpoint. Keep all
attempts and the previous sealed checkpoint. Require compiled gradients
within 0.1 relative error against eager before training a new worker.

Save every 750 steps and at each evaluation boundary. A clean pause can
also save at an intermediate step. Emergency stops take priority over
saving. Resume the same batch cursor and 48k schedule from the last
verified checkpoint. Never guess a cursor from an incomplete log.

### December 18 amendment before launch

Wolfe prioritizes web loss and sustained decoding speed. The original
whole-request criterion in commit `49b58167` would have made prefill the
next optimization target. Predictions 4 and 5 now separate decode time
from language quality. Keep the grouping comparisons and give every arm
the same larger share of web text. This experiment has not started.

### Architecture

Use the same two-stage architecture in all four arms. Match the
number of trainable weights and activate the same projection blocks.
A fixed controller ignores its boundary logits. The first stage sees
committed tokens. The second sees the resulting sequence of completed
local groups. A learned decision can close after any observation.
Use mean rates as training targets without a forced close at eight.

| Arm | Local group closes | Full revision starts |
|---|---|---|
| Fixed Pair TUL | Every two committed tokens | Every two groups |
| Learned Group TUL | Learned | Every two groups |
| Learned Revision TUL | Every two committed tokens | Learned |
| Twice Learned TUL | Learned | Learned |

Use an input-dependent recurrent encoder at each stage. Keep a running
summary of all local groups since the last full revision. A group that
does not close the second stage updates the current latent through a
gated residual. It neither resets the mouth nor creates a public
six-pass record. At a full close, submit the accumulated summary to
the cyclic model. Keep its versioned cache and its original causal
token detail. Reset the mouth only after the new condition arrives.
Keep absolute token positions for detail and count completed revisions
for the cyclic schedule. Allow no direct encoder-to-logit path.
A one-token shift in a close must change the earliest eligible
prediction only after the closing token was committed.

Train both decisions by policy gradient on the remaining scored losses
of the document with an action-independent baseline. Penalize rate
deviation over batches. Give no controller the request length, an
answer position or a remaining quota. Target one local close per two
tokens and one full close per four tokens. Report both realized rates
separately on web, chain, alias and free generation. Require within
5% relative difference in full work per token between compared arms
within each reported domain for a matched-work conclusion in that
domain. Account for partial groups at the end
and every executed padding row. Never silently trim a long span.
Measure residual, read, cache and decision costs separately.

### Execution contracts to resolve before training

The archived implementation assumes two records and a decoder reset
in eight tokens. Replace those assumptions in both training and
generation. Use the same fixed two-by-two grouping for the first
eight committed tokens of every row to seed the cache. Begin scoring
and policy decisions after that prefix. Reset the decoder at full
closes only. A local close that also makes a full record runs the full
path once. No empty group, artificial eight-token flush or answer hint.
Keep incomplete groups in the live state across calls. At sequence
end charge any work due for already closed records. Do not manufacture
a final observation to complete an open group.

Use separate token, local-group and revision cursors. Support the
longest causal sequence of closes and gaps in a row. Bucket or mask
ragged rows without allowing padding to advance state. Verify that an
unchanged prefix gives identical actions and logits when a suffix or
the requested generation length changes. Exercise a gap longer than
eight, consecutive closes and a partially filled final group. Require
zero changed greedy IDs and maximum absolute logit error below 0.001
for cached versus native fp32, and identical sampled IDs and live
actions for graph versus eager on the same path. If these fail, fix
the implementation before using its timing. Keep failed attempts.

### Exposure and comparisons

Start the four TUL arms from the same mixed parent. Continue Flat14
from its mixed checkpoint on the same new rows for the same number of
updates. Report the starting gap as well as the final gap. The models
have different parent histories and parameter counts. Match the new
data, tokenizer, scored targets, seed and evaluation windows. Verify
the stream digest before comparing runs.

The [12k extension](../successes/2026-12-18-tul-longer-grouping.md)
assigned one row in eight to web text. Its 98,304,000 input positions
included 12,288,000 web positions per arm. At that ratio another 48k
updates would provide only 49,152,000 web positions.

Use six web rows and two synthetic rows per eight-row batch. Preserve
the relative synthetic mix by shuffling four chain, four alias, two kin
and four swap rows across each seven updates with a shared seed.
Materialize the schedule once. Each complete seven-step block uses
that exact multiset. At 48k, use the first two entries of the next
seeded permutation for the last step. Never restart a block at a
checkpoint. Exclude prior training ranges of all parents and the
held-out panels. Save the shard offsets, row and length digests and
the synthetic source IDs. Reject known held-out prompt overlap.
Use the same next-token mask on every model, excluding the first eight
positions of each row and all padding. This leaves 73,152,000 scored
web targets at 12k and 292,608,000 at 48k for full-length web rows.
Score at 3k, 6k, 12k, 24k and 48k updates. At 1,024 tokens per row
this gives 393,216,000 positions per model including 294,912,000 web
positions. Log actual scored web and synthetic targets separately.
This tests adaptation on a common mixture. It cannot isolate the
effect of the mixture from changes between this and earlier studies.

Keep sequence length separate from total exposure. A 4,096-token
context at two rows per step would keep the same position budget.
It changes the available history and task packing. Treat it as a
separate scale comparison with a new data manifest.

Freeze the exact data manifest, architecture, optimizer, rate penalty,
compilation and hardware settings in Hydra and log the resolved config
to W&B before launch. Keep both members of the primary pair together
under the GPU lock. Do not select a checkpoint by the
held-out results. Report intervals conditional on the training seed.

Use new held-out web windows and 16-hop chain and alias documents,
including clean and edited versions, with the existing panel sizes.
For the exchange, pair independent web documents before any scoring.
Swap their entire sequences of realized local closes at matching token
positions. Keep the recipient's token content and recompute all upper
decisions. The pooled local count and complete distribution of lower
lengths remain identical. The upper count can change. Record it.
Interpret this as the total effect on the two-stage policy. If upper
work moves outside the 5% margin, do not infer a placement advantage
at matched work or demote the encoder from the exchange alone.
Use 10,000 paired bootstrap draws by document within family, by web
window or by donor pair for the exchange. Report all four curves and
the interaction between the two learned decisions.

### Evaluation order

Score every arm at initialization as well as at the milestones. Include
both clean and edited 16-hop accuracy at both answer offsets. Publish
absolute web loss, changes from initialization and paired differences
against the corresponding Flat14 checkpoint. Score the archived
All-active TUL once on these same new questions. Require the paired
lower bound against it above -0.05 for a recommendation as well.
Otherwise a shared collapse during web training could let all four
arms appear to preserve reasoning. This reference does not enter the
factorial contrast or the matched training budget.

Separate repeated token
pairs, other seen tokens and first occurrences in the prefix. Report
their frequencies and additive contributions to the total gap. Keep
one primary web measure over all targets. For a loss difference between
two arms, use exactly the same targets in both, including at boundaries.

Check eager and cached causal equivalence against the real execution
path. At 12k and 48k time matched live generation on 768-token prompts at both
128 and 256 outputs against cached Flat14 and the fixed arm. Use
the [graph timing protocol](../successes/2026-12-18-tul-graph-versus-autoregressive.md)
including sample parity, paid routing, terminal work and host
exclusions. This experiment tests learning when to revise. It does
not test repeated silent revision before another token. Re-time Flat14
in each matching session. Use the same retained prompts for each
contrast. Require at least eight of twelve prompts with a clean matched
set at 256 outputs. If coverage falls short, retry the full timing panel
once on the same weights and report both attempts. Use the first valid
panel. If neither qualifies, leave the speed comparison unresolved.

The earlier 256-output graph means imply a useful engineering budget.
Flat14 took 1.36033 ms/token and All-active TUL took 1.27081. A 5%
saving would leave 0.95 × 1.36033 minus 1.27081, about 21.5 microseconds
per token for added work at the same revision rate. The earlier run
kept seven prompts. Use this estimate for design only. An early timing
miss directs engineering toward fewer serial calls or fused decisions.
Do not change the training policy or its target rate in response.
Any optimized execution path must reproduce the original decisions
and repeat the matched timing comparison before a speed claim.

### December 20, graph measurement and control window

The [graph bank](../../../lab/tul_latency/README.md) uses only prompts
to bound reachable shapes. Charge host decisions and all model work
after prefill. Keep graph setup out of those times. Use eager TUL
prefill, captured Flat14 prefill and explicit event boundaries.
A preliminary measurement without Fixed Pair is provisional. Require
the full matched comparison after the controls train. Retain prompt
order and prefix draws across horizons, all 12 prompts and the
registered coverage rule. A manual interruption may invalidate a
partial attempt. No automatic host-load interruptions are enabled.
