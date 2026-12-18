# Does grouping twice make the expensive loop worth its cost?

Status: planned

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
4. I expect a whole-request penalty of at least 5% against Flat14 at
   256 outputs. Triggered TUL already lost time on prefill, and two
   decisions add work. A model can earn a speed claim only if the upper
   bound on its total time minus 0.95 times Flat14 is negative and it
   passes the same quality margins against Flat14. Failure on time
   sends us to prompt execution. Failure on language directs the next
   training budget to language coverage. Report both failures if both occur.

## Method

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
for a matched-work conclusion. Account for partial groups at the end
and every executed padding row. Never silently trim a long span.
Measure residual, read, cache and decision costs separately.

Start from the same mixed parent. Use the same fresh rows and seed
per paired run. Score at 3k, 6k, 12k, 24k and 48k updates. This is
393,216,000 input positions per model at eight rows of 1,024 per step.
Freeze the exact data manifest, architecture, optimizer, rate penalty,
compilation and hardware settings in Hydra and log the resolved config
to W&B before launch. Keep both members of the primary pair together
under the lock and the UPS guard. Do not select a checkpoint by the
held-out results. Report intervals conditional on the training seed.

Use new held-out web windows and 16-hop chain and alias documents,
including clean and edited versions, with the existing panel sizes.
For the exchange, pair independent web documents before any scoring.
Swap their entire sequences of realized local closes at matching token
positions. Keep the recipient's token content and recompute all upper
decisions. The pooled local count and complete distribution of lower
lengths remain identical. The upper count can change. Record it.
Use 10,000 paired bootstrap draws by document within family, by web
window or by donor pair for the exchange. Report all four curves and
the interaction between the two learned decisions.

Check eager and cached causal equivalence against the real execution
path. Time matched live generation on 768-token prompts at both
128 and 256 outputs against cached Flat14 and the fixed arm. Use
the [graph timing protocol](../successes/2026-12-18-tul-graph-versus-autoregressive.md)
including sample parity, paid routing, terminal work and host
exclusions. This experiment tests learning when to revise. It does
not test repeated silent revision before another token.
