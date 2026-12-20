# TUL at 12k with both routing controls

December 20, 2026. The [two-stage study](experiments/planned/2026-12-18-tul-two-learned-stages.md)
has reached its first complete five-model window. The planned 24k and
48k comparisons remain open. Every trained arm saw the same 73,152,000
scored web targets. Intervals below cover evaluation examples within
one seed.

**Use Fixed Pair to study the decoder.** It retained most of the
pretrained reasoning behavior and had the best web loss among the
four TUL models. None met the 5% decode saving against Flat14.
The new question is how to preserve the original cyclic computation
when moving a boundary.

## The timing of the reasoning loss

A fixed local boundary closes every two tokens. A fixed upper boundary
runs the full revision every two local closes. Moving the lower
boundary therefore changes the token positions of full revisions
even with a fixed upper policy.

| Model | Local | Upper | Edited at start | 3k | 6k | 12k |
|---|---|---|---:|---:|---:|---:|
| Fixed Pair | Fixed | Fixed | 78.22% | 78.61% | 73.83% | 79.10% |
| Learned Group | Learned | Fixed | 1.07% | 15.62% | 17.58% | 19.63% |
| Learned Revision | Fixed | Learned | 0.29% | 18.75% | 19.63% | 21.39% |
| Twice Learned | Learned | Learned | 0.29% | 11.33% | 16.70% | 19.34% |
| Flat14 | Token | Token | 22.36% | 23.24% | 22.95% | 23.05% |

The [matched archive](experiments/results/2026-12-18-tul-two-learned-stages/matched-12000.json)
joins the original panels and the controls. It includes clean and
edited answers at both offsets. Accuracy here is edited 16-hop
accuracy. The archived All-active TUL reference scored 89.94%.
Fixed Pair fell short by 10.84 percentage points [7.91, 13.77],
outside the five-point retention margin.

Before adaptation the new boundary heads had zero weights. The
learned policies already sampled variable closes. Introducing either
policy was enough to lose most of the accuracy. By 12k, Fixed Pair
led Twice Learned by 59.77 points [56.35, 63.09]. The model variants
were spending about 25 full closes per 100 web tokens. On chain
questions Twice Learned spent about 26.0 versus 24.7 for Fixed Pair.
A count of revisions alone does not explain this gap. The experiment
changes the placement of records, detail visibility, decoder resets
and cyclic version assignments together.

## Web quality and sustained decoding

| Model | Web nats at start | 3k | 6k | 12k | 128 outputs, ms/token | 256 outputs, ms/token |
|---|---:|---:|---:|---:|---:|---:|
| Fixed Pair | 4.6940 | 4.1111 | 4.0093 | 3.9125 | 1.3550 | 1.3643 |
| Learned Group | 4.8943 | 4.2095 | 4.0903 | 3.9950 | 1.3537 | 1.3475 |
| Learned Revision | 4.9086 | 4.2070 | 4.1016 | 4.0084 | 1.3520 | 1.3829 |
| Twice Learned | 4.9963 | 4.2363 | 4.1255 | 4.0451 | 1.3350 | 1.3244 |
| Flat14 | 3.6821 | 3.3759 | 3.3156 | 3.2549 | 1.3340 | 1.3355 |

Learning the lower boundary added 0.08249 web nats with a fixed
upper policy and 0.03668 with a learned upper policy. The difference
was 0.04581 [0.03714, 0.05451]. The interaction reduced the penalty
but neither comparison showed a saving. Exchanging lower boundaries
in Twice Learned changed web loss by -0.00117 [-0.00668, 0.00440].
This measures placement in the trained model. It cannot tell us
whether loss of alignment at initialization damaged learning.

The [live timing record](experiments/results/2026-12-18-tul-two-learned-stages/matched-timing-12000.json)
covers 360 requests. The five models rotated over 12 prompts of 768
tokens, both output lengths and three rounds. All 36 matched blocks
at each length passed. The inference paths reproduced eager samples
and actions including final commits. Times above exclude prefill and
charge host decisions. CUDA graph setup is separate.

Twice Learned saved 0.01115 ms/token against Flat14 at 256 outputs
[-0.02792, 0.05246]. Its 5% margin was -0.05563 ms/token
[-0.09469, -0.01437]. All four TUL arms missed the 5% target.
For 256 outputs Fixed Pair took 216.46 ms to first token and
565.72 ms end to end. Flat14 took 4.29 and 346.08 ms. The
[4K study](experiments/successes/2026-12-18-tul-4k-context.md) uses
separate forks and longer prompts. Keep that observation separate
from this matched comparison.

## Where the remaining web loss comes from

Fixed Pair trails Flat14 by 0.65764 nats [0.6242, 0.6936].
These three disjoint contributions sum to the same gap.

| Target class | Share of targets | Fixed Pair nats | Flat14 nats | Contribution to gap |
|---|---:|---:|---:|---:|
| Previous token and target seen together earlier | 26.71% | 2.539 | 1.227 | 0.35034 |
| Target seen earlier in another pairing | 39.68% | 3.521 | 3.058 | 0.18336 |
| First occurrence | 33.61% | 5.467 | 5.098 | 0.12394 |

Repeated pairs account for 53.3% of the gap. Testing whether a
cheap selector can exploit a commitment to recover a prepared
continuation is the purpose of [Position Read and Commitment Read](experiments/planned/2026-12-18-tul-commitment-readout.md).
The table motivates the comparison. It does not prove that retrieval
is the cause.

## What the other windows change

The [trainability comparison](experiments/successes/2026-12-20-tul-what-to-freeze.md)
found a 0.06194 nat benefit from fixing the tied table during the
12k to 15k Learned Revision continuation. It did not recover the
earlier reasoning loss. The [forecast carry comparison](experiments/failures/2026-12-19-tul-persistent-forecast.md)
found a small gain concentrated on the first token after reset.
Neither changes the original 48k training curves. Keep the original
schedule intact and test a fixed initial route before drawing a
conclusion about variable-length thoughts in general.

## Window handoff

The morning queue stopped at 10:27 Chicago. [Position Read and
Commitment Read](experiments/planned/2026-12-18-tul-commitment-readout.md#december-20-1027-chicago-first-readout-pause)
are at step 1,956. Resume those weights before interpreting the
selector comparison. The original 24k and 48k stages have not started.

During a storage migration the active four-arm job retained the
old lock inode. A second lease held the replacement lock through
worker exit. The 14,250 checkpoint needed about 16 minutes to finish.
No updates were lost. New jobs used the fast runs volume. The pinned
Parcae loader also needed the original frozen autoencoder. The missing
`pcalm-ae-k4-5k-mask-s1/final.pt` was restored from the read-only
December 13 snapshot after matching config, metrics and summary.
The copy matched the source and the full 12k parent loaded strictly.
Keep that file available for fresh workers.
