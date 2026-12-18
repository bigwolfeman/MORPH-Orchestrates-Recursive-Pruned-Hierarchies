# Two public writes in seven calls

TUL can let the decoder continue for four more tokens and still leave
the next query a full cyclic history. When the decoder can wait, the
GPU can work on two records together. At batch one on the 5090 that
saved **26.8% of time after prefill** for the model trained to wait.
Waiting every time cost too much reasoning accuracy.

## The dependency that makes this possible

Call the first four committed tokens the left record and the next
four the right record. If the decoder needs the left record to choose
word five, run all six passes immediately. Otherwise, wait for the
right record. A pass on the right needs the **same** pass on the left.
The next pass on the left cannot depend on the right. This gives two
independent updates per call in the middle of the schedule.

```text
Call                  1     2     3     4     5     6     7
Left record          L1    L2    L3    L4    L5    L6
Right record               R1    R2    R3    R4    R5    R6
Updates per call      1     2     2     2     2     2     1
```

For example, call three executes L3 and R2. Both can use L2, which
call two has finished. The [paired cache](../lab/tul_deferred/paired.py)
uses the original rotary positions, masks and pass-specific keys and
values. A pair starts on an even record index, so its second record
never wraps to an earlier group. Wraps between pairs are allowed.

This differs from [putting adjacent records in one cyclic group](tul-wave-2026-12-15.md#what-still-costs-time).
That changed the version that a right record could read. Here we
preserve every dependency. We avoid the unused left readout and reduce
serial work. We still pay for all twelve recurrent updates.

## How the model chooses

Delayed TUL always holds the initial condition for eight tokens.
Triggered TUL takes the initial condition and the projection of the
first four committed tokens. A 96-unit policy decides whether to run
the loop immediately. The policy can make that choice before paying
for the first loop pass.

We trained the policy on the four-token loss difference between two
actions on the same committed prefix. A refresh costs 0.04 nats per
late token in that training objective. A wrong decision costs more
when the loss difference is large. We trained the language model on
an equal mixture of the held and refreshed losses. The gradients from
the choice head do not update the backbone.

The trigger requested an immediate update on 36.35% of the 8,192
web decisions. It requested one before every edited late answer.
That does not guarantee a correct answer. The model still has to learn
the right representation and use it.

## What we measured

| Model | Web loss | Edited answers at offset 2 | Edited answers at offset 6 | Edited accuracy |
|---|---:|---:|---:|---:|
| All-active TUL | 4.62145 | 444/512 | 462/512 | 88.48% |
| Delayed TUL | 4.65228 | 407/512 | 112/512 | 50.68% |
| Triggered TUL | 4.63629 | 415/512 | 425/512 | 82.03% |

The late answer can use the question that arrived at the midpoint.
The early answer arrives before a new midpoint. The contrast between
the two gives the clearest reason to retain the live switch. The
comparison covers two separately trained models, so it also includes
their different training objectives.

| Eager path | Serial loop calls | First token, ms | After prefill, ms | Whole request, ms |
|---|---:|---:|---:|---:|
| All-active TUL | 186 | 116.30 | 359.10 | 474.37 |
| Delayed TUL, serial | 186 | 118.83 | 358.24 | 476.30 |
| Delayed TUL, paired | 111 | 117.90 | 262.22 | 379.57 |
| Triggered TUL, serial | 186 | 120.40 | 356.58 | 475.79 |
| Triggered TUL, paired | 136.83 | 121.53 | 296.96 | 420.00 |

Each request has 768 prompt tokens and 128 generated tokens. Every
path adds 31 four-token records and performs 186 recurrent updates.
We charge the final held midpoint even though no later token needs
the resulting entry. Cache size stays at 12,846,679 bytes. The table
shows means of per-prompt medians after the UPS exclusions.

The live paired trigger saved 17.30% after prefill against All-active
TUL and 11.46% for the whole request. It missed the five-point reasoning
margin by 1.45 points on the point estimate. We cannot claim equal
quality. These eager times establish the cost of different schedules
within TUL.

## What happened against Flat14?

The [graph comparison](experiments/successes/2026-12-18-tul-graph-versus-autoregressive.md)
includes sampling and live decisions at batch one. Both models start
with 768 tokens. We time warm requests and charge prefill in the totals.

| Output length | Model | First token, ms | After prefill, ms/token | Whole request, ms |
|---|---|---:|---:|---:|
| 128 | Flat14 | 4.41 | 1.336 | 175.30 |
| 128 | Triggered TUL | 65.43 | 1.068 | 202.04 |
| 256 | Flat14 | 4.38 | 1.360 | 352.46 |
| 256 | Triggered TUL | 67.19 | 1.141 | 358.99 |

At 256 outputs the loop saved 56.14 ms after prefill. The extra time
to first token consumed the saving. The whole-request difference was
6.52 ms in favor of Flat14 with a 95% interval of -2.74 to 16.54 ms.
Seven prompts survived the host exclusions at 256, twelve at 128.

At 256, Delayed TUL paired finished in 312.75 ms. Letting the decoder
wait unconditionally gives up 31.35 points on edited questions relative
to Triggered TUL. Neither policy meets the web loss target. Flat14
scored 3.850 nats per token against 4.636 for Triggered TUL. On edited
16-hop questions the same models scored 27.05% and 82.03%. These
checkpoints differ in size and training history.

## Numerical limits

In fp32, the serial and paired schedules matched greedy actions and
tokens under the same forced inputs. The maximum difference in a cached
key or value was below 0.000002. Token detail and tail matched exactly.

In bf16, the width of a matrix multiply can change rounding. Under
free sampling, eight of twelve Delayed TUL prompts and seven of twelve
Triggered TUL prompts produced at least one different token between
schedules. Six Triggered TUL prompts also changed at least one later
action. The measurement includes these actual continuations. It does
not establish bitwise equivalence or identical routing under sampling.

The [experiment record](experiments/successes/2026-12-18-tul-deferred-publication.md)
contains the preregistration, paired intervals, timing checks and
limits of the comparison.
