# Learning when to refresh the decoder

The switch learns where a fresh decoder condition helps. It still pays
for every cyclic pass. The test of actual cached generation found no
clear net speedup. We have evidence for selecting readouts. We still
need a way to skip expensive computation while keeping useful history.

## Why waiting can hurt

The [WhiteMatter follow-up](tul-revision-value-2026-12-17.md#the-next-word-can-hide-the-decision)
raised a timing question. The prompt ends in a question. The model
must emit ` It is` before the answer. Could we hold the old condition
until the answer is imminent?

With teacher forcing we can move the decision along the **same words**.
Before the switch, the decoder uses the old condition. Afterwards it
uses the sixth-pass condition if selected. The original rule compares
the next-token distributions under hold and pass one. This comparison
can underestimate how much pass six will help.

| Switch before | Rule selects | Rule correct | Random placement, expected correct | Forced refresh correct |
|---|---:|---:|---:|---:|
| ` It` | 221 | 195 | 200.0 | 462 |
| ` is` | 291 | 262 | 261.7 | 461 |
| Answer | 378 | 328 | 324.6 | 441 |

There were 512 edited 16-hop answers across two families. Holding got
one right. The preregistered comparison favored the later rule by
25.98 percentage points, paired 95% interval [17.19, 34.38]. It also
spent 157 more refreshes. The random column is a descriptive check.
For each family, weight forced and held correct counts by the observed
refresh and hold fractions. Most of the apparent improvement tracks
the number of times we refreshed.

**The first word is constant, yet the old state struggles to predict it.**
Immediate full refresh saved 14.02 nats on ` It`, 0.006 on ` is` and
6.67 on the answer. Delaying forced refresh until the answer cost
0.599 nats per answer [0.349, 0.890]. Its penalty exceeded the penalty
for a direct lookup of the same answer by 0.506 [0.273, 0.785].
By the time the answer arrives, the decoder has processed two words
under a worse condition. In free sampling it could already have left
the expected format.

The direct lookups got 512, 512 and 506 answers right with forced
refresh. On the long questions, deleting one or both opening tokens
or adding ` the` broke the learned grammar. Even full refresh got zero
correct in each changed format. Those variants cannot identify the
effect of distance alone. See the [delay counts](experiments/results/2026-12-17-delay-the-decoder-decision/summary.json).

## What the switch learns

We froze the [all-active mixed model](tul-running-budget-2026-12-17.md)
and trained two small policies. For every eight-token span, both have
the same information when four tokens have been committed.

```text
Initial condition → decode four tokens → publish six cyclic versions
                                               ↓
                        old condition + final state before detail attention
                                               ↓
                                 hold or read a new condition
                                               ↓
                               decode the next four tokens
```

Each policy takes two normalized features and uses a 64-unit hidden
layer. Each has 131,201 parameters. Neither receives a proposed readout,
a target position, future tokens or the requested stopping length.
Only the return horizon differs. One policy earns the loss saved on
the next token. The other earns the mean loss saved on the next four.

Under teacher forcing the same words enter public history and the
decoder resets after eight tokens. This lets us observe both returns
at each decision. We optimized the exact expected reward of a binary
contextual bandit with a price targeting half the training decisions.
Both policies saw the same 247,849 complete spans for four epochs.
Free generation can change later words, so these labels measure local
value only.

The training rates ended near half. The web scores were extreme.
On the first held-out panel, 99.17% of one-token logits and 98.52%
of four-token logits exceeded ten in absolute value. We fixed cutoffs
at the median on 128 separate web windows, -33.08 and -25.30. We kept
both cutoffs for every later comparison.

On [384 discovery windows](experiments/results/2026-12-17-price-the-next-four-tokens/summary.json),
four-token credit saved 0.01757 nats per late token over random
placement. One-token credit saved 0.01612. The paired difference was
0.00146 [-0.00142, 0.00457]. Both heads selected every edited long
answer and every direct lookup. They matched immediate full refresh
on both tasks and saved no reads there. Neither distinguished which
of these questions could use less work.

### A larger test without further fitting

We fixed the weights and thresholds before evaluating [4,096 new
windows](experiments/results/2026-12-17-check-credit-horizon-on-unseen-windows/summary.json).
Each had 768 prefix tokens and 128 continuation tokens. We scored
262,144 tokens in positions five through eight. We excluded overlaps
with prior windows and checked exact prompt matches against all 24,000
mixed continuation rows. This does not exclude broader corpus overlap.

| Policy | Optional reads used | Loss per late token | Matched random loss | Saving over random |
|---|---:|---:|---:|---:|
| Always hold | 0 | 4.51185 | | |
| One-token credit | 32,066 of 65,536 | 4.44351 | 4.46007 | 0.01656 |
| Four-token credit | 32,021 of 65,536 | 4.44159 | 4.46014 | 0.01854 |
| Always refresh | 65,536 | 4.40601 | | |

We computed expected random loss at each policy's refresh rate for
each of the 16 span positions. We resampled 512 source intervals
10,000 times and kept each interval's eight windows together. Each
draw recomputed the random reference. These 95% intervals measure
variation across web text for one training seed.

* **Four-token credit won by 0.00199 nats per late token** over the
  one-token policy after accounting for random placement [0.00107,
  0.00290]. On the final three tokens, the difference was 0.00241
  [0.00131, 0.00348].
* Selecting exactly half of each span position by offline ranking
  favored four by 0.00173 [0.00069, 0.00273]. This diagnostic used
  future scores across examples. The online policies never did.
* The four-token switch recovered 66.4% of the loss difference between
  always holding and always refreshing at 48.86% of optional reads.
  A gap of 0.03558 nats per late token remained. The 0.00199 advantage
  concerns only the four eligible positions in each eight-token span.

**The price fails to transfer.** At the ordinary zero cutoff the one-
and four-token policies refreshed on only 0.153% and 0.597% of web
decisions. Their losses rose to 4.51151 and 4.50858. A useful ranking
survives a change of text. The mixed training target of half the
decisions does not carry over by itself.

## What the switch costs

The live switch actually skips the history read, coda, final
normalization and condition projection on a hold. It still updates
the token history and keeps all cyclic versions. The 768-token prompt
requires 192 four-token records. Generating 128 tokens adds 31 more
before the final token. Every record still gets six passes. The
decision occurs **after** those passes.

On the 5090 we timed the cached eager path at batch one. Each path
samples from the full vocabulary. We rotated the order of six paths
over three warm repeats for each of 12 prompts. The UPS guard paused
work during CPU load. We removed whole sets within one second of a
pause. This retained 18 of 36 sets and 10 prompts. Times are means of
per-prompt medians. Throughput uses median time after prefill.

| Path | Reads | First token, ms | Request, ms | After prefill, ms | Tokens/s |
|---|---:|---:|---:|---:|---:|
| Always refresh | 32 | 127.62 | 514.01 | 387.42 | 328.8 |
| Live one | 23.9 | 124.46 | 508.96 | 385.56 | 330.8 |
| Live four | 24.1 | 127.63 | 517.57 | 390.88 | 328.2 |
| Replay four-token policy | 24.1 | 127.29 | 510.95 | 384.79 | 332.3 |
| Live four, compute and discard unused reads | 32 | 128.08 | 517.51 | 390.53 | 328.3 |
| Always hold at midpoint | 16 | 129.12 | 508.43 | 380.39 | 335.0 |

* Always refresh minus live four took **-3.46 ms** after prefill,
  paired 95% interval [-10.68, 2.89]. The raw comparison was -1.44 ms
  [-8.41, 4.25]. The filtered full request difference was -3.56 ms
  [-10.96, 2.65].
* Replaying the same actions saved **6.09 ms** [0.55, 13.17] over live
  four. Replay needs advance knowledge of the decisions. It helps
  measure the cost of choosing.
* Computing and discarding unused reads minus skipping them with the
  same live decision took -0.34 ms [-8.46, 7.41]. The saving from
  skipping reads on the same generated text remains uncertain.
* Holding at every midpoint saved **7.03 ms** [2.99, 11.51] over full
  refresh. It changes the generated text and hurts held-out loss.

All paths used 12,846,679 cache bytes. Peak allocation for the study
was 3.08 GiB. The [timing audit](experiments/results/2026-12-17-measure-conditional-readout-cost/timing-audit.json)
includes raw and filtered estimates. This comparison covers one eager
implementation. A speed advantage over conventional autoregressive
decoding at matched quality remains untested in this wave.

## Where the text branches

The live four-token policy and always refresh produced different text
on all 12 timing prompts. On prompt 1 the first different token was
token 5. On prompt 11 it was token 56. One and four produced identical
IDs for all 128 tokens on two timing prompts. The same random seed
allows a paired comparison. Once a token differs, later decisions can
see different histories.

On prompt 4 of the timing panel, the one-token and four-token policies
first chose different actions after token 28. All 128 token IDs still
matched. On prompt 11 of the larger panel, they first differed after
token 4 and produced different IDs at token 125. Several decisions can
intervene. If the next four tokens match, the decoder resets
and both runs have the same history again. A later choice can cause
the first different token. The gap does not measure thought lifetime.
The examples include broken prose. They illustrate sampling behavior
and give no assurance of fluent generation.

The [local viewer builder](figures/architecture/tul_readout.py) reads
the saved archives. It shows the first different choice and the first
different token separately. Use the training tokenizer and pass the
HTML destination, timing run directory and larger panel directory in
that order. Raw tokens and text stay local.

With common forced words, all cached history tensors matched. Packed
and cached scoring agreed on decisions for one 128-token check in
both precisions. Greedy tokens matched in fp32. They differed at three
positions in bf16 for each head. In cached sampling the live four-token,
replay and discard paths matched on all actions and IDs across the 108
timed requests on those three paths. Requesting
256 tokens preserved the first 16 actions and 128 IDs on all 12 live
four-token samples.

## Next decision

This switch can learn whether the current decoder condition has
stopped helping at one allowed point. The forced reset still fixes
the longest possible lifetime at eight tokens. We have yet to show
that a model can learn when a thought ends across spans.

Keep four-token credit for the next experiment. Test a running price
against both fixed cutoffs on streams that switch between web text
and questions. The price must use only past scores. Measure how long
it takes to recover after a switch and whether either domain loses
useful work. A global mean can hide a policy that spends everything
on one kind of prompt.

For speed, first compare two replays on identical tokens. Both use the
same recorded choices. One skips the unused reads. The other computes
and discards them. If avoiding those reads buys little even with free
decisions, move the decision earlier. Any proposal to skip loop passes
must also pass the [later-reader test](tul-revision-value-2026-12-17.md).
An old condition may suffice for today's decoder while a later query
still needs the state written today.

## Local records

The local Parcae worktree holds the preregistrations, Hydra settings,
implementation and checks. W&B logs stay on the data drive. The model source is
`90bc236a`. The files linked above contain aggregate data only.

| Study | Plan | Code | Result | Offline run |
|---|---|---|---|---|
| Delay | `d428b4c` | `a1fbb82` | `7a5b129` | `rqldz26x` |
| Return horizon | `c6133b9` | `0d859c5` | `5a75b13` | `gah54m8i` |
| Conditional execution | `338362f` | `8950cfa` | `4e38e23` | `3m2dleq1` |
| Independent windows | `cd68e35` | `df21878` | `b1d4e74` | `olgge5xp` |

All four jobs exited zero. The original return comparison and the
live timing claim remain inconclusive under their own criteria.
The independent follow-up kept both heads and both cutoffs fixed.
Its result stands separately. The paired replay plan is `80b2f3d`.
