# What should a thought keep after a word is committed?

December 19, 2026. Five papers on feedback, generation and evaluation.

Keep the planned fixed-group controls. Test first whether the decision
to revise improves when it sees the forecast
that preceded the last word. Whether to carry that forecast across
the subsequent decoder reset is a separate question.

## What the first 12k updates establish

The [interim record](experiments/results/2026-12-18-tul-two-learned-stages/interim-12000.json)
contains the four checkpoints, paired intervals, work ratios and score
archive digests. This is one seed from a [48k plan](experiments/planned/2026-12-18-tul-two-learned-stages.md).
Each trained model saw 73,152,000 scored web targets during this window.

| Model | Held-out web loss, nats per token | Edited 16-hop accuracy |
|---|---:|---:|
| Flat14 | 3.25489 | 23.05% |
| Learned Revision TUL | 4.00839 | 21.39% |
| Twice Learned TUL | 4.04507 | 19.34% |

Both TUL models learn when to run the expensive revision. Learned
Revision fixes the lower grouping at two tokens. Learning that grouping
as well cost 0.03668 nats [0.03004, 0.04344] at 12k. The full revision
counts differed by less than 1% on web text. Exchanging the lower
boundaries between paired windows changed loss by -0.00117
[-0.00668, 0.00440]. The exchange preserves the pooled lengths and
recomputes the upper decisions. It tests the value of the learned
placement within this model, including its downstream effects.

Two observations can coexist. A model trained with a moving lower
boundary can learn worse representations, and swapping its chosen
boundaries at evaluation can have little effect. The latter result
does not explain the entire 0.75 to 0.79 nat gap to Flat14. Our
older [web-only comparison](tul-flat14-2026-12-15.md#what-does-the-speed-buy)
already had a 0.570 nat gap with fixed grouping. Its panel differed.
No sustained decode timing is available for the new pair yet.

## The missing input to the decision

In the [current forward pass](../lab/tul_stages/model.py#L164), the
lower encoder sees token embeddings and the upper encoder sees the
resulting groups. They decide which records close before the cyclic
backbone computes the decoder conditions. The cheap correction uses
the thought, but the choice to correct it cannot see that thought
directly. A controller can infer that a comma often marks a boundary.
It cannot directly compare that comma with what this particular
thought anticipated.

For a concrete test, hold the local groups fixed. At the same eligible
upper decisions, let one gate see the last decoder state that predicted
the newly committed word. Give the control an equally sized projection
of the existing encoder state. Keep the word visible to both. Detach
each source state before the trainable projection. Leave the correction,
decoder and six-pass write identical. Measure loss and edited accuracy
at matched realized work, then time the live decisions. This isolates
who gets to see the forecast. A separate test can change what the
correction writes.

This creates a real training dependency. The old parallel pass chose
every close before decoding. Start with exact sequential execution as
the reference. If training uses a detached preliminary pass for speed,
compare decisions and losses with the live recurrence. Count the
additional training work. Never give the gate a state computed using
the decision it is about to make.

## 1. A forecast can survive the next input

[Huang et al., Latent Feedback Is a Compute and Data Amplifier, section 2](https://arxiv.org/html/2611.20404v1#S2)
add a learned projection of the previous top-layer state to the
current token embedding. Generation has that state already. Prompt
processing and parallel training need extra work. In 85% of training
updates the authors compute a first pass without gradients. A second
pass receives the shifted states and carries the training gradient.
The remaining updates use one ordinary pass.

The [scaling comparison](https://arxiv.org/html/2611.20404v1#S5)
holds unique text and training compute fixed while a plain Transformer
can spend the same budget on more epochs. Feedback costs about
1.20 to 1.27 times as many training FLOPs per token. The often quoted
48% saving is an interpolated training budget at a target loss, for
60M parameters and 400 unique tokens per nonembedding parameter.
At the 271M scale and a budget of two baseline epochs, feedback lost
by 0.0088 nats at 12.5 unique tokens per parameter and won by 0.0080
at 100. See [Appendix D, Table 6](https://arxiv.org/html/2611.20404v1#A4).
Those ratios count an entire deduplicated data pool. Our continuation
target count cannot locate our pretrained parents on that curve.

The [November 25 shifted-loop runs](loop-amortization-ideas-tracker.md)
already carried the previous token's state through the expensive
network. At 20k their web loss matched Flat14 on two seeds. The
specific alternative here is a small feedback connection inside
the cheap decoder, across its reset. Keep all six cyclic passes
and charge every projection in batch-one decode time.

## 2. Carrying an expectation is different from choosing a word

[Deschenaux et al., Loopholing All the Way, section 3](https://arxiv.org/html/2610.30068v4#S3)
hold the prompt fixed and repeatedly feed the model the expected
embedding under its vocabulary distribution at each generated position.
Only the final prediction becomes discrete. Training usually unrolls
two passes, detaches the earlier prediction and varies the temperature
of the feedback distribution. In the [GSM8K ablation](https://arxiv.org/html/2610.30068v4#A4.SS2)
backpropagating through both passes reduced accuracy from 42.2% to
20.2% in that setting. The intervention concerned the self-conditioning
path. It gives no reason to cut the gradients through WhiteMatter.

On [OpenWebText](https://arxiv.org/html/2610.30068v4#S4.SS4) the
authors compare an external model's score of generated text at matched
unigram entropy. Sixty-four whole-sequence evaluations approached their
autoregressive baseline by that measure. This does not establish
held-out next-token loss or latency on a cached decoder.

### The transfer I would test

Let the decoder predict word `t` with state `h` and distribution `p`.
Once the word is committed, its embedding is `e`. Try a correction
based on `e - pE`, the difference between the observed embedding and
the probability-weighted forecast from embedding table `E`. Preserve
the committed word, use the difference only for future predictions,
and keep the correction gated by the current thought. This is a TUL
proposal. LAW itself leaves the intermediate words uncommitted.

Compare against a projection of the pre-commitment hidden state at
the same correction point and an equal-width control with no forecast.
Hold positions, cyclic writes, reset times and training exposure fixed.
Test the first token after a reset separately. A gain there would
support keeping information through the reset. A gain everywhere
would require a broader explanation.

Computing `pE` over 49,169 entries at width 1,024 costs about 50.35M
additional multiply-accumulates even when the probabilities are ready.
Test the hidden projection first. Any compressed approximation needs
its own quality and timing result. A scalar surprise trigger was weak
in the [December 16 correction study](tul-unpack-2026-12-16.md).
The difference above also retains the direction of the error.

## 3. What does our web loss measure?

[Ivanov et al., TUBE, sections 3 and 5](https://arxiv.org/html/2605.24292v1#S3)
use a tangent to the log function to bound log evidence from above.
An independent surrogate can make the bound estimable without taking
the log of a noisy probability estimate. For their four-token any-order
model, [Table 2](https://arxiv.org/html/2605.24292v1#S5.SS1) reports
exact perplexity 18.46, an ELBO estimate of 21.36 and a TUBE estimate
of 17.74. The bounds apply in expectation. A finite sample need not
bracket the truth. Long products can make the bound loose.

Our [evaluator](../lab/tul_stages/quality.py) draws one causal routing
trajectory per window. For a fixed prompt and gold continuation,
let `P(u)` be the product of the correct token probabilities given
one random tape `u` for all routing choices, including prompt routing.
The deployed sampler uses one tape. Its average conditional loss
and the marginal likelihood of the continuation answer distinct questions.

```text
Expected loss given a route     E[-log P(u)] / length
Loss after averaging routes    -log E[P(u)] / length
```

The first is at least the second by Jensen's inequality. This
inequality holds for the expectation. The logged draw is an estimate.
Keep the existing metric for continuity. No evidence yet quantifies
how much of the web gap comes from routing uncertainty.

There is a cheaper exact calculation for one decision. Freeze a reachable
cache and a newly committed word. For Twice Learned TUL the legal choices
are wait, correct locally, or revise fully. If the local close probability
is `a` and the conditional full close probability is `b`, the weights
are `1-a`, `a(1-b)` and `ab`. Compare the weighted average of the three
next-token losses with the loss of the weighted target probability.
Zero means all positive-weight choices agree on that target probability.
A large difference shows disagreement. It does not show that the policy
can predict the best choice or that paying for three paths is worthwhile.
This calculation conditions on prior history and misses effects on later
answers. It is neither full-sequence marginalization nor a TUBE estimator.

## 4. Give the controller credit on the same text

[Blondel et al., On the Difficulty of Sequence-Level Supervised Learning, sections 3 and 5](https://arxiv.org/html/2611.16736v2#S3)
show that two proposed sequence losses using greedy decoding and
sampled prefixes are unbounded below. Their moment-matching update
has a descent result in function space. Shared network weights lack
that guarantee, and sampled long prefixes add variance. These results
do not invalidate a policy gradient for TUL's discrete gates.

Keep teacher-forced token cross-entropy. Our [policy loss](../lab/tul_stages/model.py)
subtracts other rows' losses before summing the future cost of a
decision. A hard web document and an easy synthetic row can contribute
to each other's baseline. This can leave considerable noise even when
the baseline is independent of the sampled action.

For a separate trained comparison, draw two independent schedules
on the same text. Give both arms those two draws. In one arm keep
the unrelated-row baseline, excluding both copies of the current
document. In the other use the detached future loss on the sibling
route. Match total scored tokens, distinct documents, passes and
compute. The design spends extra training work and adds no inference
path. Require a web gain, retained edited accuracy and evidence from the
boundary exchange before crediting better placement.

## 5. Require both stability and sensitivity

[Lopez-Paz, Against All Likelihood, sections 4–6](https://arxiv.org/html/2611.09385v2#S4)
argues that truth needs to survive relevant changes in context. It
is a conceptual proposal. The choice of which transformations should
leave an answer unchanged is part of the problem.

For chain and alias questions, use a solver to produce a pair with
one changed edge that changes the answer. Render both versions again
with the same irrelevant facts moved. Keep grammar and length matched.
Count a document only when all four answers are correct. Constant
answers fail, and the latent states and boundaries may differ. Check
each rendering with All-active TUL because [earlier format changes](tul-readout-policy-2026-12-17.md)
alone ruined the reference's accuracy. This tests whether useful facts
survive a change in grouping without assuming that the grouping itself
must remain invariant.

## Order of work

The [causal smoke checks](experiments/successes/2026-12-19-tul-forecast-smoke.md)
cover the four new paths. The [training plan](experiments/planned/2026-12-19-tul-forecast-training.md)
puts them ahead of the two remaining fixed-revision controls and the
outstanding cached timing comparison. Keep the [planned readout study](experiments/planned/2026-12-18-tul-commitment-readout.md)
intact. It concerns selection within a thought. The feedback proposal
above concerns what crosses the next reset. If Fixed Pair TUL retains
reasoning and the learned policies lose it, prioritize controller credit.
If even Fixed Pair TUL loses it, compare against an equally trained
original All-active model before blaming either boundary policy.
