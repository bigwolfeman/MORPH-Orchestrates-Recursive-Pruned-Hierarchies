# WhiteMatter and the lifetime of a thought

Wenbo Zhang and Xiang Ren, [WhiteMatter, version 2](https://arxiv.org/abs/2608.18486v2),
September 27, 2026. Read December 17, 2026.

## What we borrowed

WhiteMatter lets a shallow layer read information that earlier tokens
computed at greater depth. It builds separate key and value mixtures
from normalized layer inputs. The weights depend on the source token
and can have either sign. Each query layer reads one assigned channel.
The current token cannot read the cache entry it is still constructing.
That entry is for later tokens. See [Sections 3.1 and 3.2](https://arxiv.org/html/2608.18486v2#S3.SS1).

Our chunk loop borrows the execution order in
[Section 3.3 and Algorithm 1](https://arxiv.org/html/2608.18486v2#S3.SS3).
For each pass, visit interleaved groups in turn. An earlier group can
supply its new state to a later group immediately. The remaining groups
still supply their previous versions. All reads remain causal.

TUL has a different recurrence. A four-token record also carries its
own state between passes. It starts at zero on the all-active model.
The shared finished-state projections in Parcae do not implement the
paper's learned cross-layer pool. Repeating an update can change the
record even with its earlier inputs fixed. The paper's exact-prefix
argument does not tell us when a TUL thought is ready.

## What the paper actually timed

On the four-layer reference trained with exact autoregressive execution,
the authors chose a pass count by pooled perplexity on held-out data.
With sixteen groups they needed four passes versus 53 for Jacobi to
come within one percent of the reference. The 12.5-fold speedup was
for this prefill comparison. On the larger inference benchmark,
decoding throughput was similar to the ordinary Transformer, with
39.4% lower peak memory. See [Sections 4.3 and 4.4](https://arxiv.org/html/2608.18486v2#S4.SS3)
and [Appendix F](https://arxiv.org/html/2608.18486v2#A6).

[Section 5](https://arxiv.org/html/2608.18486v2#S5) gives two reasons
to be careful. Extra iteration can degrade models trained far from
convergence. Giving a shared mixture sixteen projections performed
worse than giving the model four distinct mixtures. For our breadth
question, test whether keeping distinct information matters at fixed
read cost. Increasing memory size by itself cannot answer that.

## Which question belongs to the decoder?

WhiteMatter measures the quality of an entire prefix. A decision to
keep speaking asks a different question. Given the words already said,
how much better will the next few words be after a revision? That
depends on which cheaper action the model can take instead.

1. Compare holding the previous thought with accepting a first-pass
   correction. This measures the value of reacting to the commitment.
2. Compare the first correction with a full revision on the same
   committed words. This measures the value of doing more work now.
3. Keep the immediate revised condition, change only the version that
   later queries can read and score later answers. This measures what
   the revision leaves for the future.

The third quantity can be large when the first two are small. Our
[earlier write interventions](../../tul-unpack-2026-12-16.md#what-survives-the-mouth-reset)
and [the loop-mechanism paper note](do-loops-count-as-reasoning-steps-2612.md)
motivated that distinction. WhiteMatter does not supply a learned rule
for when to stop thinking. The [TUL probe](../../tul-revision-value-2026-12-17.md)
tests a proposed signal on our own checkpoint.
