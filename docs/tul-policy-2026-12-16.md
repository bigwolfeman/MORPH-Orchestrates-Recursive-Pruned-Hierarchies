# When should TUL revise a thought?

**The first question is whether the model can place one correction better
than a fixed clock.** A later question is how much thinking to do before
emitting anything. The current tests keep an eight-token outer schedule.
They cannot establish that TUL has learned unrestricted output lengths or
silent reasoning.

## Why revisit learned boundaries?

In the December 3 test, a separate model supplied the cuts. Predicting
an END symbol cost 0.0916 nats per token. That consumed the apparent
0.0823 advantage on the other tokens. Those other tokens had been scored
with the boundaries supplied. The December 4 random-length test also
found a penalty at the first token after a reset.

[Cartesia's two-stage H-Net](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1)
uses average compression targets while learning the individual boundaries.
[Its controlled study](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2)
found that learning the cuts with the model beat importing a trained
model's cuts at the same compression rate. That is evidence about training
byte models. TUL stays on tokens and measures actual generation time.

The [eight-token study](tul-unpack-2026-12-16.md) gave us a way to update
the condition while the same small recurrent decoder keeps speaking.
For example, after "A sound", one recorded prefix was " type system is one".
The sampled alternative was " type system is commonly". With the original
words still in the decoder, changing the prefix used by the latent update
changed its next greedy choice from " that" to " of". The probability of
the original target " that" fell from 33.57% to 3.39%. This is a controlled
mismatch at one position. We did not record two independent continuations.
The archived example is eligible row 207, span 10, both zero based.

## Where the run stopped

As of 23:26 Central on December 16 the queue is stopped. The GPU lock
is free. No automatic restart is pending.

| Arm | Last durable state | Remaining work |
|---|---|---|
| A, fixed two and four, learned | Three final checkpoints and [paired scores](experiments/results/2026-12-16-learn-when-to-correct/interim.json) | Include all three in the complete timing comparison |
| A, fixed six | Step 512 of 2,048 | Resume model, optimizer and RNG state |
| A, random | Preregistered | Train, then run the paired five-arm evaluation |
| B and C | Preregistered with drivers | Training and evaluation have not started |

The host-load supervisor stopped the late arm four times. The last
stop came 44 seconds into a restart after ten quiet minutes. Load reached
5.47 busy CPU cores outside the trainer core. Keep the UPS thresholds.
The third attempt reproduced the logged step 528 exactly. Later updates
without a checkpoint do not count as saved progress.

Parcae commit `c1c4cc7` holds the interim record and a restart script
under study A. The script checks the checkpoint SHA and rejects existing
output paths. Its shell syntax passed. The full restart sequence has
not run. The correct learned checkpoint is `tul-policy-learn3`.
The late checkpoint is `tul-policy-late/step512.pt`.
The separate 20,000-step mixed comparison in the earlier handoff remains
a different experiment.

## What each decision changes

The six-pass cyclic loop prepares the initial state. The decoder emits
tokens one at a time. Each intervention changes the condition for the next
token. The decoder retains its recurrent state until the end of the eight
outputs. It cannot read the history directly. The aligned four-token records
and their publication schedule stay fixed across policies.

| Study | Decision | Matched control | Main test |
|---|---|---|---|
| A | After token two or four, correct now or wait. Force a correction at six if needed. | Train fixed two, four and six, plus uniform random placement. | Learned versus fixed four on whole-window web loss |
| B | Spend zero to three corrections in a span, with sixteen across sixteen spans. | Train random allocation with the same quota. Also compare A. | Shared versus one learned correction per span on web loss |
| C | At token four, spend one pass or six. Use six once per four spans. | Train uniform and fixed placement at the same quota. | Learned versus uniform on edited 16-hop answer loss |

In A and B the policy sees the initial condition, the most recent observed
pair and the current position. The correction itself takes the last four
observed tokens. At two, two of those tokens belong to the previous span.
Mask the detail reader at the exact prefix. Rounding to four leaks two
tokens at the early decision. The training code can compute candidates in
parallel. The timed decoder executes only selected corrections.

In C the six-pass query starts from zero and reads the earlier versions
available to the next cyclic group. The short query starts from the
prepared state. Both updates are temporary. This comparison changes the
initialization and read schedule along with depth. Publishing a revised
midpoint remains a separate experiment.

The network learns from the selected next-token cross-entropy. The
controller learns from the subsequent loss by policy gradient. Its reward
includes later affected choices within the quota. Forced decisions get
no policy gradient. Log where the quota runs out and how often the last
opportunities are forced. A varied histogram alone cannot establish that
the model selected useful positions.

## What did the learned timing buy?

**Changing where this model corrects matters. The trained midpoint
remains competitive.** The first paired comparison used 512 held-out
web windows with 128 targets each. It used one training seed and one
seeded routing draw per span. In 8,192 spans the learned policy corrected
after two, four and six tokens 33.4%, 28.2% and 38.4% of the time.

| Control | Control loss minus learned loss, nats per token | Paired 95% interval |
|---|---:|---:|
| Separately trained midpoint | -0.00038 | -0.00611 to 0.00539 |
| Separately trained early correction | 0.01927 | 0.01408 to 0.02457 |
| Same learned weights, decisions rotated among rows | 0.02482 | 0.01897 to 0.03091 |
| Same learned weights, fresh uniform placement | 0.02589 | 0.02073 to 0.03124 |

The learned policy scored 3.74381 nats per token. The primary interval
crosses zero. These data cannot distinguish a small gain from a small
loss. The shuffled comparison measures dependence on the selected timing.
The network could have adapted to its own policy. That contrast alone
cannot show an advantage over training with a fixed schedule.

The intervals resample whole windows 10,000 times. In the shuffled
control, one row takes the previous row's schedule within each batch
of eight. That couples rows. Treat its interval as descriptive.
The learned fp32 cache reproduced all 256 greedy choices and the
policy actions. Bf16 changed two choices and no actions.
This first read used three completed arms, run `tul-policy-primary`,
offline W&B `ir3apmd5`. The single timing round had seven of twelve
prompt triples clear of host pauses. Wait for the full timing comparison
before drawing speed conclusions.

## Control and restart checks

The midpoint control completed 2,048 updates, 33,292,288 scored targets,
seed one. On the same 512 shard 71 windows as the earlier study, it scored
**3.74343 nats per token** on 65,536 targets. All 8,192 spans used exactly
one correction after four tokens. The parallel and incremental fp32 checks
had no greedy or routing differences on 256 tokens. Maximum logit error
was 0.0000892. Bf16 changed one greedy prediction and no decisions.
The CPU check also matched 35 batched and online routing cases on the
parent. The first evaluator reused a cache across precisions and failed.
Separate caches passed. The eager timing includes host dispatch. Comparing
that latency directly to the earlier CUDA graphs would confound the result.

The learned run completed 2,048 updates. Two earlier attempts stopped at the
UPS guard. After replaying from step 32, all 40 overlapping logged steps
through 672 matched in loss, position losses, gradient norm and routing
rates. The next attempt started from the parent, added a 100 ms rest
after updates and saved every 256 steps. The power thresholds stayed
unchanged. The completed learned run is `tul-policy-learn3` and the
early control is `tul-policy-early`. Both match the midpoint data digest.

## Evidence and next decision

The local Parcae checkout is `/home/wolfe/clones/parcae/parcae-wt-pcalm`.
The following preregistrations and their matching driver directories live
under `docs/experiments/planned` and `docs/experiments/results`.
Commit `2974d28` includes the dated pacing amendment. Source checkout
`90bc236a` supplies the model.

| Study | Preregistration | File stem |
|---|---|---|
| A | `67e83db` | `2026-12-16-learn-when-to-correct` |
| B | `f2aee7f` | `2026-12-16-share-corrections-across-spans` |
| C | `f8f5c1a` | `2026-12-16-route-full-revisions` |

The evidence is under `/home/wolfe/parcae-runs/`. The control is
`tul-policy-mid`, offline W&B `npzzxuuh`. Its SHA-256 is
`c6c7c8fcc170111f649d16185cb1f2c18772f1bdba3dc9de0c652a777e778286`.
The supervisor saw an exiting process after training. The trainer
returned zero. A separate file and digest check confirmed completion.
`tul-policy-check2` holds the scored control and cache checks.
`tul-policy-routes` holds the CPU checks. Keep failed runs for audit.

Require lower paired loss than the control, with uncertainty over full
windows or documents. Check the learned policy against shuffled placements
on the same weights. Report reasoning and measured time alongside loss.
If only the web test improves, inspect performance by question position
before extending the interval. No result here establishes an advantage
over ordinary cached autoregressive decoding.
