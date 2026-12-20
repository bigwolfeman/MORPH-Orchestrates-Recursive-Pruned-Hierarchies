# Can the decoder choose a different part of the thought as it commits words?

Status: planned

## Question

With grouping, public history and loop depth fixed, does the actual
word just emitted help the cheap decoder select useful detail from
the last revision? Does that improve web loss enough to justify the
extra cost at every token?

## Hypothesis

The [earlier full-history reader](../../tul-wave-2026-12-15.md#where-the-text-gain-came-from)
saved 0.063 nats per token against a local reader. Across the four
output positions the gains were 0.151, 0.088, 0.017 and -0.004.
Almost half of the [original cached language gap](../../tul-flat14-2026-12-15.md#what-does-the-speed-buy)
came from repeated pairs. The model may have enough detail to start
the span but lack a cheap way to change which detail matters after
choosing the first word.

Prepare several candidates once per revision. Let the decoder choose
again after each commitment. This differs from the [persistent storage
comparison](../failures/2026-12-17-tul-context-and-storage.md), which
changes what survives across revisions. Here all candidates expire
at the next full revision.

## Predictions

1. Main. At 12k updates I expect Commitment Read TUL to save 0.02
   web nats/token over Position Read TUL. This is about one third of
   the earlier reader gain. Use the paired mean of position loss minus
   commitment loss on all scored web tokens. A 95% lower bound above
   zero supports conditional selection. An upper bound below zero
   opposes it. Otherwise leave the result unresolved.
2. I expect Commitment Read TUL to save 0.05 nats/token over Fixed
   Pair TUL, with a positive lower bound and no more than five points
   of edited accuracy lost. Require the lower bound for the accuracy
   change above -0.05. A loss gain against Position Read alone cannot
   justify keeping an expensive reader.
3. I expect at least 0.02 nats/token saved against Position Read on
   outputs three and four because those follow a cheap correction.
   Report all four positions and the loss contributions of repeated
   pairs. These are secondary measurements. They do not replace the
   overall web comparison.
4. I expect the extra selection to cost less than 0.05 ms/token over
   Fixed Pair TUL. This is half the approximate 0.09 ms/token gap
   between All-active TUL and Flat14 in the earlier graph comparison.
   Measure the paired difference after prefill at 256 outputs. Report
   the signed 5% speed margin against the continued Flat14 directly.
   A saving against another TUL variant alone cannot establish an
   advantage over autoregressive decoding.

## Method

Use the [two-stage study's](2026-12-18-tul-two-learned-stages.md)
fixed local close every two tokens, full revision every four, cheap
midpoint correction and reset only at a full close. Reuse its Fixed
Pair TUL and Flat14 checkpoints at 12k. Start both new arms from the
same initial TUL weights as Fixed Pair TUL. Use the identical first
12k batches and optimizer schedule, including warmup. No 12k cooldown.
Run the two new models together. This adds 196,608,000 input positions
across the pair. Save intermediate weights and optimizer states.

| Arm | Information available to the selector |
|---|---|
| Fixed Pair TUL | One decoder condition, including the ordinary midpoint correction |
| Position Read TUL | Four prepared candidates, selected by the original revised condition and current output position |
| Commitment Read TUL | The same candidates and position, plus the decoder state after the previous emitted word |

At full revision, make four learned queries from the revised latent.
Read the same causally visible token detail keys and values in parallel
with the existing lookup. Project each result into a small residual
conditioned on the completed thought. Keep the ordinary coda, ordinary
decoder condition and normal correction intact. The mouth can select
only among these four prepared residuals. It cannot query token history,
change the public cache or issue another cyclic pass. Discard the
residuals at the next full close. Count the extra query projections,
attention, storage and per-token selection.

Use the same candidate width, selector parameters, initialization
and operations in both new arms. Feed the selector a projection of
the initial condition in the position arm. In the commitment arm
use that same input on the first word, then a projection of the
previous causal decoder state including the latest committed token.
Compute that state from the shifted token input before adding the
selected residual. Never use the current target or a state that already
depends on its own selection. Both mouths receive the usual previous
tokens. Only the selector's input changes. Fix the widths, injection
point and exact parameter counts in Hydra before launch. Log them
with all optimizer and data settings to offline W&B.

Verify prefix causality and cached equivalence as in the parent
study. On identical weights and inputs the two selection rules must
agree at the first position. Changing an emitted word must leave the
prepared candidates unchanged until the next full revision. Require
nonzero updates in candidate and selector projections. If a check
fails, fix the path before interpreting the loss.

Use the parent study's held-out panels, mask, bootstrap units, timing
exclusions and latency accounting. Score initialization, 3k, 6k and
12k. Re-time all four models together at 12k. Save matched text
continuations from the timing prompts with the selected weights
at each token. Keep text and token IDs local. Use fixed offsets for
loss breakdowns so each arm sees the same targets.

### Decisions

If conditional selection beats both controls and preserves reasoning,
carry it into a longer learned-grouping study. If both new arms beat
Fixed Pair by similar amounts, retain the cheaper measured reader and
make no claim that conditioning on commitments mattered. If neither
helps, direct the next language comparison toward what the loop
encodes before the decoder starts. If quality improves but time misses,
optimize the repeated selection before adding more candidates.
The 12k comparison answers an early learning question. It cannot rule
out a later reversal. Measure latent dependence separately before
describing any gain as evidence of advance planning.

### December 20, implementation settings

The [Hydra recipe](../../../lab/tul_readout/readout.yaml) projects four
64-wide queries from the last cyclic state. Each uses the existing
causal detail table and its null entry. Prepare a 1,024-wide residual
per candidate with scale 0.25. Inject the selected residual after the
first decoder block. Both selectors use width 64. The commitment
selector reads the first block's shifted state, before that residual,
except on the first word when it uses the initial condition. Both
models have 242,846,285 parameters. The original Fixed Pair model
has 242,382,925. Require the live checks, nonzero projection updates
and the same independent step-33 replay as Fixed Pair. A cutoff before
12k leaves the readout comparison open.

### December 20, 10:27 Chicago, first readout pause

[Window 1](../results/2026-12-18-tul-commitment-readout/window1.json)
stopped at step 1,956 of 12,000. Both arms saw 11,923,776 scored web
targets. Cold replay at step 33 had zero sampled state error. The
final checkpoint digest matched on readback. Neither arm reached
the first post-initialization quality panel at step 3,000.
Do not rank these selectors by their training losses.

Resume both arms together in a later GPU window using an absolute
Unix deadline. Preserve both attempt directories for the initialization
panel and replay checks. The existing 12k controls and [matched
timing](../../tul-window-2026-12-20.md) remain independent.

```bash
runs="$HOME/morph-scratch/tul-am-2026-12-20/readout"
checkpoint="$runs/readout-20261220-095955-q4yVJ82e/step1956.pt"
bash lab/tul_readout/window.sh "$deadline" "$runs" "$checkpoint"
```
