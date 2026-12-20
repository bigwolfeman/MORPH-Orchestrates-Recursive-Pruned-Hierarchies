# Can the two-stage TUL path train and decode at 4,096 tokens on the 5090?

Status: supported

## Question

Can we quadruple the usable history while keeping 8,192 input
positions per optimizer step, the desktop session intact and the
same causal computation? Which part needs MORPH's optimized kernels
before a long training run?

## Hypothesis

The [longer grouping run](../successes/2026-12-18-tul-longer-grouping.md)
peaked at 11.47 GiB allocated across two models at 1,024 context.
Keeping positions per step constant holds most activation sizes steady.
The full detail attention score count grows about fourfold at fixed
revision density because every record has a longer token history.
The current loss already processes tiles of token positions.

## Predictions

1. With one model resident at a time, I expect both Twice Learned TUL
   and Flat14 to complete 512 full optimizer updates at 4K without
   an OOM, nonfinite loss or a missing gradient update. Require at
   least 3 GiB free on the device at the low point of the observed
   memory samples. This reserve is a proposed operating margin for the
   desktop. An operator stop leaves capacity unresolved. An OOM or a margin
   miss directs work to the largest measured allocations.
2. Expect 4K training throughput of at least 70% of each model's 1K
   throughput. A ratio of one means unchanged cost per training token.
   The 70% threshold limits the extra time for a fixed exposure to
   about 43%. Below it, optimize the most expensive measured operation
   before committing to a 4K training budget.
3. Expect zero prefix-dependent changes under causal replay and no
   truncation. The 1K and 4K implementations on the same short prefix
   must agree on greedy tokens and actions, with fp32 logits within
   0.001. At full length require the same bounds between native and
   cached forced scoring. Any failure invalidates a capacity claim
   about the intended model.

## Method

Use the 12k checkpoints from [window 1](../planned/2026-12-18-tul-two-learned-stages.md).
Keep the parent jobs untouched. Fork each model's weights, optimizer
and scheduler at the same step into an eight-row 1K control and a
two-row 4K continuation. Restore the same seed in each fork. Run one
resident model at a time for independent peak memory readings. The
four trials process 16,777,216 input positions in total. Discard
none of the parent state and never merge these updates into the 48k
curves. Use bf16, the same gradient horizon, the GPU lock and manual
stop controls. Do not use activation checkpointing or gradient accumulation. Record
all settings and source digests with Hydra and offline W&B.

Build fresh contiguous web rows at 4,096. Split the same rows into
quarters for the 1K controls. To retain 75% web exposure, use a seeded
28-step schedule of 42 web rows and 14 synthetic rows, with the same
four chain, four alias, two kin and four swap proportions. Alternate
one and two web rows per step. Use a deterministic prefix of the next
period for the last eight steps. Pack synthetic documents at 1K
boundaries so no answer needs a fact cut off in the control. Retain
the same padding and scoring masks in both layouts. Exclude the first
eight targets of each quarter in both. Do not reset the 4K state at
quarter boundaries. Verify identical scored tokens and target counts.
The trajectories can diverge after the first quarter.

Flat14 currently checks its block size and rotary table capacity
before allocating the cache. Extend both from the actual checkpoint
settings while leaving the rotary frequencies on existing positions
unchanged. Rebuild the TUL position tables, cache bounds and attention
masks for the full range of legal record counts. Keep all six cyclic
versions and the self slot. Keep per-query record ends and the null
choice in the token-detail read. If any code path clips positions,
records or decoder history, reject the run.

Check the real training path with backward, clipping, optimizer updates,
checkpoint save and resume. Compare loss, gradients and policy actions
against the reference on the shared prefix. Measure allocated and
reserved peaks, minimum observed device headroom and per-region time
for token detail, cyclic attention, routing, decoder and vocabulary
loss. Include compilation and operator pauses in wall time. Separately
compare steady training throughput after the first 32 updates, excluding
intervals with operator pauses in both arms. Require 256 valid updates
per arm for that ratio. Report how many were excluded.

Measure cached graph generation at 768 prompt tokens on all four copies.
Also test 3,840 prompt tokens on the two extended copies. Generate
256 real outputs in each case. Use the same final 768
prompt tokens and live choices. Charge routing, sampling and final writes.
Report decode ms/token, cache bytes, web loss on common targets and
edited accuracy separately. No inference about training convergence
or the best context length follows from these short continuations.

### Decisions

If the capacity and throughput targets hold, qualify 4K for a later
long-context comparison. If memory or time fails, use the allocation
and time breakdowns to choose the first kernel to port. Preserve the
causal and gradient checks. Keep the 1K grouping study independent of
this result. A comparison of long-run language quality at 4K needs
its own budget and held-out documents.

### December 20, 00:22 Chicago, launch details

Use the 512-step grid and the original 12k checkpoint digests.
[Training and evaluation data](../../../lab/tul_capacity/data.py) use
shards 44 and 65 respectively. The held-out panel uses the same
256 targets on each 4,096-token row and its final 1,024-token
suffix. Stable compaction removes synthetic quarter padding from the
middle of each row while preserving the token order, route tapes and
scoring exclusions. Use the eight-row reference learning-rate schedule
on both layouts. Flat14 retains its original 1,280 rotary entries
when extended. Use the same 3 GiB device margin, 32-step exclusion
and 256-step minimum. Require saved states to replay the fifth update
in an independent process. Score all four training forks before
charging generation time. Only measured decode parity can qualify
the cache part of the prediction.

## Results

All four checkpoint forks completed 512 updates, including a cold
replay of update 12,005. Each saw 4,194,304 input positions with
4,108,260 scored targets. The 1K and 4K layouts preserved the target
digest and used the same RNG schedule. Short-prefix logit change was
zero in every extension check. The [training record](../results/2026-12-18-tul-4k-context/training.json)
reports region times and paired exposure. All four throughput
estimates use the 480 steps after warmup. No operator pause removed
a measured step. All four runs used offline W&B.

| Training fork | Positions/s | Peak allocated / reserved GiB | Min free GiB | Web nats | Edited accuracy |
|---|---:|---:|---:|---:|---:|
| Flat14 1K | 43,057 | 15.81 / 16.02 | 12.05 | 3.35986 | 23.34% |
| Flat14 4K | 36,577 | 15.81 / 16.02 | 11.92 | 3.34403 | 21.97% |
| Twice Learned 1K | 17,311 | 11.38 / 11.79 | 16.15 | 4.19172 | 17.87% |
| Twice Learned 4K | 17,553 | 12.09 / 12.48 | 15.49 | 4.18987 | 18.26% |

Throughput includes the instrumented optimizer and update checks.
The 4K to 1K ratios were 0.8495 for Flat14 and 1.0140 for Twice
Learned. In TUL, token-detail forward time rose from 0.80 to
1.59 ms per update. At 4K the cyclic forward took 182.40 ms and
backward took 192.63 ms. At this batch size the extra detail work
is a small part of the update. Memory headroom is the minimum sampled
at instrumentation points. It is not a continuous measurement.

### Generation

Use batch one, 256 sampled outputs, 12 prompts and three rounds
per prompt. The [timing archive](../results/2026-12-18-tul-4k-context/timing.json)
includes 216 requests across six panels and the [measurement code](../../../lab/tul_latency/measure.py)
checks genuine live choices and final writes. All graph samples
matched eager generation. All forced checks had zero greedy changes.
Maximum absolute fp32 logit error was 0.00052643. All rounds were
retained. The reported means use per-prompt median times.

| Training fork | Prompt | Decode ms/token | First token ms | Wall ms | Cache MiB |
|---|---:|---:|---:|---:|---:|
| Flat14 1K | 768 | 1.3554 | 4.30 | 351.24 | 55.95 |
| Twice Learned 1K | 768 | 1.4002 | 217.85 | 576.13 | 56.86 |
| Flat14 4K | 768 | 1.3439 | 4.27 | 348.31 | 55.95 |
| Twice Learned 4K | 768 | 1.4009 | 217.44 | 575.96 | 56.86 |
| Flat14 4K | 3,840 | 1.5261 | 19.10 | 409.64 | 223.95 |
| Twice Learned 4K | 3,840 | 1.4432 | 219.01 | 588.30 | 226.44 |

TUL used eager prefill and captured decode bodies. Flat14 captured
the entire request. The decode measure starts after prefill in both
cases. The capacity study times one resident model per session.
The observed 5.43% TUL advantage on the long prompt is a descriptive
difference. These isolated sessions do not test a five-percent
paired timing margin under interleaved load. Whole-request time
still favors Flat14. The short prompt favors Flat14 on both measures.

## Verdict

Supported for capacity and throughput on the local RTX 5090. All
four runs kept more than 3 GiB available, cleared the 70% training
throughput margin and passed cache alignment. The 4K models differed
by 0.84584 web nats per token in Flat14's favor. The extra context
saved 0.00185 nats in TUL and 0.01583 in Flat14 on the common targets.
This panel differs from the 15k freeze and reset studies.

## Updated hypothesis

The testbed can support 4K at 8,192 positions per update. The next
long-context quality comparison can use this layout. Preserve the
original 1K curves. Compare both models in the same timing sessions
before making a deployment speed claim. No convergence or scaling
claim follows from 512 extra updates.
