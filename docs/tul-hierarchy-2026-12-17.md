# What should a learned token boundary change?

Keep the trained midpoint as the reference. On a fresh web panel it
beat the learned timing policy by 0.00451 nats per token. The learned
policy helped its own decoder, but the largest effect came from knowing
the most recent words. That led to a different test. Let the decision
change what a future loop can read.

## When does a correction help?

All five continuations used the same 240.4M base, seed one and
33,292,288 scored training targets. The placement policy adds a small
controller. On 512 shard 71 windows, each model scored the same 65,536
targets. One correction occurred per eight outputs.

| After which token? | Loss, nats per token | Eager request, ms | After prefill, ms |
|---|---:|---:|---:|
| Two | 3.76308 | 444.52 | 299.14 |
| Four | 3.74343 | 445.63 | 298.12 |
| Six | 3.76851 | 443.34 | 297.99 |
| Uniform draw | 3.76811 | 444.55 | 300.22 |
| Learned | 3.74381 | 447.20 | 301.08 |

Learned timing saved 0.02430 nats per token against trained random
placement. The paired 95% interval was 0.01906 to 0.02973. Against the
trained midpoint, savings were -0.00038 with an interval of -0.00611 to
0.00539. The primary comparison is unresolved.

The RTX 5090 sampled 128 tokens after 768 input tokens at batch one.
The audit kept 30 of 36 complete sets across twelve prompts outside
supervisor pauses. Each column uses the median trial per prompt and
then the median prompt. The paired mean request cost for learned timing
minus midpoint was 3.82 ms, interval -2.14 to 9.70. The eager implementation
checks for corrections at all three positions even for fixed schedules.
Use the [earlier graph benchmark](tul-unpack-2026-12-16.md) for the
optimized fixed path. These figures do not establish a speed gain.

## What did the controller learn?

On shard 72 we evaluated all three correction times on the same learned
weights. If the first opportunity has probability p and the second has
conditional probability q, the path weights are p, (1-p)q and
(1-p)(1-q). Weighting each path's loss removes sampling noise. This works
here because the chosen timing leaves the next span's public memory
unchanged. It would be invalid for a choice that changed later writes.

| Change only the controller's inputs | Extra loss | Paired 95% interval |
|---|---:|---:|
| Exchange initial latent states | 0.00162 | 0.00103 to 0.00223 |
| Exchange recent token pairs | 0.02018 | 0.01789 to 0.02244 |
| Exchange both | 0.02223 | 0.02003 to 0.02440 |

The decoder saw the real words and states in every condition. We used
2,048 distinct prompts, 262,144 targets and 64 blocks of paired donors.
Swapping both inputs can destroy useful lexical information. Swapping
only one can create an unlikely combination. The stricter comparison
held the first two tokens and offset fixed. Only 312 spans matched,
covering 33 different pairs. Its interval crossed zero. We cannot yet
say whether two uses of the same phrase get meaningfully different timing.

On these windows the learned model scored 3.69220. Forcing it to
correct after four raised loss to 3.69951. A model trained to correct
after four scored 3.68769. The paired advantage for the trained
midpoint was 0.00233 to 0.00659 nats per token. This explains why a
disruptive timing intervention alone is weak evidence for a new design.

## What if work can move between spans?

The shared policy could spend zero through three corrections per span,
with sixteen available for 128 tokens. It beat the corresponding trained
random policy by 0.00980 nats per token. It lost to one learned correction
per span by 0.02053, interval 0.01501 to 0.02611.

| Corrections in eight tokens | Shared learned spans | Random spans |
|---|---:|---:|
| Zero | 3,404 | 2,627 |
| One | 2,097 | 3,426 |
| Two | 1,978 | 1,651 |
| Three | 713 | 488 |

Only 2.76% of learned corrections fell in the final quarter, against
25.11% for random placement. The controller had no input for remaining
budget. The quota forced it to decline 8,901 of 24,576 opportunities.
It forced the random model to decline 1,979. These counts diagnose
early spending. They cannot establish which change would repair it.

## Two decisions that affect future context

[H-Net](references.md#h-net) makes the selected records the inputs to
another model. In TUL the higher level is the existing cyclic computation.
The original [timing test](tul-policy-2026-12-16.md) left the published
history fixed. In the new prototype each decision has a lasting effect.

1. Close a record after an observed token. Map all tokens since the
   previous boundary to four ordered embedding averages. At length four
   this is the original projection. Short records repeat tokens.
2. Decide whether this record joins the sequence that receives six
   cyclic passes. Other records publish their prelude and produce a
   temporary one-pass correction. The next full revision reads earlier
   records at the version permitted by the cyclic order.
3. Keep the current condition between events. The mouth sees no direct
   external history. Keep its eight-token reset fixed for comparison.
   A boundary at t can first affect token t+1.

An independent serial CPU implementation agreed with packed execution
on all 304 greedy choices across two nonuniform layouts. The fixed
path also matched. Maximum absolute logit error was below 0.00006.
Eleven checks changed unseen tokens without moving earlier predictions.
The projection, loop, history read and mouth received nonzero gradients.

### Which change mattered after the mouth reset?

On the frozen midpoint model we moved one four-plus-four split to
two-plus-six or six-plus-two. Separately, we left the words grouped
the same and gave the earlier record the six passes instead of the
later record. Each comparison kept the number of writes and passes
constant. We tested 512 shard 73 windows at four cyclic alignments.

| Change in loss, nats per token | Tokens 1 to 8 | 9 to 16 | 17 to 32 |
|---|---:|---:|---:|
| Move the split, both directions averaged | +0.21894 | +0.37587 | +0.00975 |
| Move the full revision | +0.00018 | +0.00089 | +0.00310 |

The prediction was wrong. Moving the split cost more on the following
span by 0.37498 nats per token, interval 0.35873 to 0.39203.
Changing which record got the full revision still had a detectable
cost at 17 to 32, interval 0.00154 to 0.00468. The model learned four
exact token positions. The split intervention changed pooling, token
positions and update time together. It cannot rule out training a
model with variable segments.

## How to test learned boundaries

The joint policy uses a cheap score on consecutive token embeddings.
At a selected end, a second score compares consecutive prelude states.
Each score shifts the log odds of accepting an event. The base rate
is the remaining quota divided by the remaining opportunities. A
128-position block holds 32 records and 16 full revisions, adjusted at
the initial context boundary. The model can place consecutive events
and skip many positions. Block quotas still constrain the policy.

Train the network on the selected token losses. Train the two controller
heads by policy gradient using up to 32 subsequent token losses each.
The truncated return ignores later effects. Compare against a retrained
random policy with the same counts and a trained fixed reference.
Check total calendar time including the policy, gathering and cache
writes. The two-stage controller does not learn silence.

## Reproduction

The experiment repository is the local Parcae checkout at
`/home/wolfe/clones/parcae/parcae-wt-pcalm`. The model source is pinned
to `90bc236a`. The tables below point to Parcae commits. Under
`docs/experiments/results`, use the file stem as the directory name.
The quality directory links the raw arrays in MORPH's private
`ignored/experiment-artifacts` tree.

| Study | Plan | Filing | Stem |
|---|---|---|---|
| A | `67e83db` | `401641d` | `2026-12-16-learn-when-to-correct` |
| B | `f2aee7f` | `f96aabf` | `2026-12-16-share-corrections-across-spans` |
| C | `f8f5c1a` | In progress | `2026-12-16-route-full-revisions` |
| D | `c590161` | `99eaefd` | `2026-12-17-does-context-set-the-correction-boundary` |
| E | `b4745bb` | `5832cd1` | `2026-12-17-which-boundaries-survive-the-mouth` |
| F | `fd55d6e` | CPU checks only | `2026-12-17-train-two-level-token-boundaries` |

All intervals are paired percentile intervals from 10,000 draws.
They measure differences among evaluated windows or prompts on a
single training seed. They cannot establish a scaling law or predict
performance on larger models.
