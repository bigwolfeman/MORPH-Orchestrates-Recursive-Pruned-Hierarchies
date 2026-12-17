# How much output can one latent revision support?

**Train the schedule before judging it.** On a separate web shard,
a model trained to reuse its thought for eight tokens scored 3.881
nats per token on the last four. Forcing a refresh-trained model to
reuse its thought gave 4.539. The frozen intervention overstated the
quality cost of learning the schedule.

One short correction after the first four tokens recovered most of
the remaining gap. It cost 0.022 nats per token against a full
midpoint refresh on each of two web panels. In a separate generation
test the correction saved 28.6 ms per request against full refresh.

![Loss by output position and warm generation time for the three trained schedules](figures/tul-unpack-2026-12-16.png)

## What changed at the midpoint?

All three models start from the same strict web checkpoint. Each keeps
a record for every four input tokens. A two-layer recurrent token
decoder, the mouth, runs continuously for eight output tokens. Each
position receives a latent condition. It also sees the previous token
inside the span, or the learned start input at the beginning. The
mouth cannot read external history directly.

| Schedule | After four emitted tokens | Core passes per eight outputs |
|---|---|---:|
| Hold | Continue with the initial condition | 6 |
| One correction | Take one pass using the initial core state and the newly observed tokens | 7 |
| Refresh | Compute a new condition with a full six-pass sweep | 12 |

A core pass has six blocks. The table excludes the prelude, the
post-loop history read, the four coda blocks and the mouth. The
timing includes all of them. Both shorter schedules write a prelude
entry for the first four tokens of each input pair. The second four
receive the expensive revisions. A correction produces a temporary
readout. Later positions still get the passive prelude entry for that
half of the pair. Only Refresh publishes a fully revised midpoint.

This differs from changing the input representation to eight tokens
or resetting the mouth at token five. All arms start with identical
weights and see the same token targets. The earlier [prompt studies](tul-focus-2026-12-16.md)
show why the age of the stored entry matters separately from what
the mouth currently needs.

## What did training buy?

All three continuations used one seed and the same 240.4M trainable
parameters. Each trained for 2,048 updates on 33,554,432 web positions.
The first eight tokens per row supplied context only. All three
scored 33,292,288 targets from the same byte stream. The parent
had already trained at four tokens per thought. This tests adaptation
to the new schedule. It does not establish how the schedules learn
from initialization.

| Model | Development loss | Separate shard loss | Separate shard, tokens 5 to 8 | Separate shard greedy accuracy |
|---|---:|---:|---:|---:|
| Hold | 3.777 | 3.826 | 3.881 | 33.30% |
| One correction | 3.711 | 3.743 | 3.730 | 34.45% |
| Refresh | 3.689 | 3.722 | 3.711 | 34.78% |
| Refresh evaluated under Hold | 4.191 | 4.242 | 4.539 | 28.55% |

The development panel has 60,544 targets on 473 packed rows. The
separate panel has 65,536 targets from 512 disjoint windows on
OWT shard 71. Adaptation used shard 70. We checked exact evaluation
prefixes against the adaptation stream and the earlier panel. We cannot
exclude repeated text or prior exposure during the parent's training.

On the separate panel, adaptation to Hold saved 0.658 nats [0.637,
0.680] on tokens five through eight against imposing Hold on Refresh.
This comparison changes the schedule of past writes as well. A separate
intervention on the development panel kept all Refresh writes intact
and withheld only the new condition. Late loss rose by 0.664 [0.638,
0.690].

One correction saved 0.151 [0.134, 0.169] against Hold on late tokens
on the separate panel. The remaining gap to Refresh was 0.0189 [0.0157,
0.0220]. The correction beat Hold on late loss in 460 of 512 windows.

| Share of the Hold to Refresh loss gap recovered | Development | Separate shard |
|---|---:|---:|
| Tokens 5 to 8 | 85.5% [83.3%, 87.6%] | 88.9% [86.9%, 90.7%] |
| All eight | 75.0% [72.3%, 77.5%] | 79.2% [76.8%, 81.5%] |

For this post-hoc summary, divide the mean saving against Hold by the
mean difference between Hold and Refresh within each paired draw.
The 95% intervals resample rows or windows. They do not measure
variation across training seeds.

## Does the latent still matter after four tokens?

In Hold, we kept the mouth's recurrent state and actual first four
tokens. We changed only the condition it received on positions five
through eight. Substituting the preceding thought on the same row
raised late loss by 0.175 nats [0.166, 0.184]. Substituting the
adjacent evaluation row's thought raised it by 0.671 [0.639, 0.705].
The effect of the latter was still 0.647 at token eight. This shows
that the decoder was using the latent throughout the span. It cannot
tell us whether the information was a plan or a summary of the past.

### What if the model had said something different?

We sampled an alternative first half at each of 7,568 natural spans.
The Refresh model revised the same prefix with the alternative tokens.
The scoring mouth always saw the real tokens. We also exchanged the
recurrent state and the new projected token entries independently.

| Condition for tokens 5 to 8 | Extra loss against the true update |
|---|---:|
| Alternate recurrent state and alternate recent entries | 0.6996 [0.6781, 0.7210] |
| Alternate recurrent state only | 0.6989 [0.6774, 0.7204] |
| Alternate recent token entries only | 0.0002 [-0.0004, 0.0008] |
| Keep the initial condition | 0.6637 [0.6379, 0.6898] |

The recurrent path carried almost all the measured mismatch penalty.
It includes the input representation of those four tokens. The
intervention cannot assign the entire effect to reasoning inside the
loop. The benefit of refreshing differed by only 0.009 [-0.049,
0.066] between the highest and lowest first-half surprise quartiles.
This result gives little reason to trigger a refresh on surprise alone.

## How much prior computation did the correction use?

Zeroing the incoming carry changed late loss by about 0.0005 nats.
Replacing the last active key and value with the preceding passive
entry cost 0.107. This substitution changed the tokens represented by
the entry. Holding the tokens and rotary position fixed changed the
interpretation.

| Same input supplied to the midpoint | Extra late loss in fp32 |
|---|---:|
| Before the loop | 0.01133 |
| After one revision | 0.00100 |
| After two revisions | 0.00010 |
| After five revisions | 0.00000018 |
| After six revisions | Reference |

All six passes ran. Only the version read at the midpoint changed.
This isolates the value of a particular read. It cannot establish
that removing passes during training would preserve quality.

### What survives the mouth reset?

![Effect of one stored position on the current and following spans](figures/tul-write-horizon-2026-12-16.png)

We made one change to the latest active input after computing the
initial condition. We kept its direct carry. Replacing all six stored
versions with the same prelude raised loss at tokens 9 to 16 by 0.0109
[0.0047, 0.0174] nats. At four other alignments the mean was 0.0111
[0.0083, 0.0141]. The latter estimate at 17 to 32 was 0.0037
[0.0023, 0.0050]. These alignments share evaluation rows. We averaged
within each row before resampling.

At the group 15 boundary, changing version six alone had exactly
zero effect at positions 9 to 12. Group zero only reads older versions
at the preceding group. In groups 0, 4, 8 and 12, changing version six
alone cost 0.0144 [0.0102, 0.0188] at those same offsets.

A stored revision helps after the mouth resets. The altered entry
remains available for later reads. The current test cannot distinguish
direct retrieval from propagation through later writes.

## Generation cost on the local 5090

Each warm request used 768 input tokens, 128 sampled outputs and batch
one. We measured the full vocabulary and real sampling with six cyclic
passes for each full update. The earlier [Flat14 study](tul-flat14-2026-12-15.md)
used a different prompt and generation schedule. Compare these three
schedules within this session only.

| Model | First token ms | After prefill ms | Whole request ms | Cache MiB |
|---|---:|---:|---:|---:|
| Hold | 72.70 | 108.69 | 181.08 | 7.00 |
| One correction | 72.33 | 122.98 | 194.90 | 7.00 |
| Refresh | 65.44 | 158.10 | 223.23 | 12.25 |

One correction cost 13.87 ms [13.03, 14.99] more than Hold. It saved
28.61 ms [27.96, 29.23] against Refresh, while taking 6.82 ms longer
to the first token. The 81 unpaused triples span all 12 prompts.
Including the 15 triples near a load pause gave a saving of 28.45 ms.
All 288 graph calls matched their eager samples. The bf16 cache and
parallel evaluation paths made 14, 17 and 8 different greedy choices
respectively on 1,536 forced tokens. No fp32 cache check changed a
greedy choice. The web loss tables use parallel scoring.

## What remains open?

The [learned timing studies](tul-policy-2026-12-16.md) now test the timing, number and depth of corrections.

The current schedules fix the two four-token halves in advance. No
policy chose when to speak, stay silent or revise. We have not tested
reasoning retention in the new continuations. Lower loss on natural
text alone previously missed serious damage to long hops. The next
comparison should keep both language and reasoning measures on the
same trained weights and separate question placement from hop count.

## Execution notes

The 5090 ran one job at a time under the shared lock. The load guard
ended three Hold segments. We restored optimizer and model state at
steps 32, 512 and 768. All overlapping position losses matched when
replayed. We counted each batch once. The training windows include
pauses but omit compiler startup, checkpoint writes and discarded work.
A separate full-precision sensitivity launch rejected a mismatched
training precision field before scoring. The rerun kept the training
manifest intact and selected fp32 for evaluation.

## Local evidence

The local Parcae checkout at `/home/wolfe/clones/parcae/parcae-wt-pcalm`
contains the plans, code, results, sample transcripts and raw score
pointers. The seven records below are under `docs/experiments/successes/`
at commit `c76aeeb`. Success means the main directional prediction held.
Later controls and limits remain in each record. Commit `e64ea96` adds
the post-hoc interval calculation to the separate shard record.

- `2026-12-16-train-eight-token-unpacking.md`
- `2026-12-16-one-midpoint-pass-from-the-initial-thought.md`
- `2026-12-16-which-branch-did-the-thought-take.md`
- `2026-12-16-read-a-younger-version-at-the-midpoint.md`
- `2026-12-16-where-one-prepared-write-still-helps.md`
- `2026-12-16-move-the-write-across-cyclic-groups.md`
- `2026-12-16-unpacking-on-a-separate-web-shard.md`

The [unpacking figure](figures/architecture/plot_tul_unpack.py) and
[write horizon figure](figures/architecture/plot_tul_write_horizon.py)
take the Parcae `docs/experiments/results` directory and an output PNG
path. The raw arrays are in the local MORPH `ignored/experiment-artifacts/`
tree. Model checkpoints stay under `/home/wolfe/parcae-runs`.

The mixed comparison is preregistered in Parcae at `8b64098`,
`docs/experiments/planned/2026-12-16-train-correction-on-language-and-ordered-reasoning.md`.
It places the same answer in each half of the mouth and rotates
through the cyclic groups. It has not run.
