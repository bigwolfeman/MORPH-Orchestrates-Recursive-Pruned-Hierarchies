# Paper note: Do Loops Count as Reasoning Steps?

- **Title:** Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models
- **Authors:** Siqi Zhu, Zhanyang Jin, Suozhi Huang and Jiaxuan You
- **Version:** [alphaXiv v1, 2026-12-15](https://www.alphaxiv.org/abs/2612.looped-language-models-reasoning)
- **Sources:** [Paper PDF](https://www.alphaxiv.org/abs/2612.looped-language-models-reasoning.pdf) and [authors' interactive figures](https://zhusq20.github.io/LoopMechanism/)
- **Local paper text:** none archived
- **Date first noted:** 2026-12-16

## 1. Why we reference it

- 2026-12-16. **A prediction can settle before the model has finished writing useful context.**
  For TUL, ask separately when the model can choose what to retrieve, when the
  mouth can commit to the current output, and when later chunks can safely
  rely on the state this chunk leaves behind. An early answer to one question
  does not settle the others.

  In our [frozen web reader](../../tul-focus-2026-12-16.md), pass two selected
  99.61% of the final addresses per head. We still used the fourth state to
  weight values and decode. In a [separate mixed model](../../tul-wave-2026-12-15.md#what-still-costs-time),
  pairing prompt updates changed web loss by just +0.000085 nats/token while
  16-hop accuracy fell from 91.3% to 42.8%. These are different interventions
  on different checkpoints. Neither measures the value of a late write in isolation.
  The paper tests token models. Its suffix experiment supports a role for
  future context, but it does not show that a pass plans a sentence or
  that the current thought has already chosen its successor.

## 2. What the paper shows

- 2026-12-16. **Later tokens.** [Section 5, Fig. 7c and Table 5](https://www.alphaxiv.org/abs/2612.looped-language-models-reasoning.pdf#page=6).
  The authors bypassed one layer at one recurrence on a text prefix and
  measured loss on the suffix. Even where the last two passes agreed on
  the next token, skipping the final pass hurt later predictions. The
  depth needed to accumulate 90% of the positive loss increases was
  75–95% in eight recurrent models versus 25–39% in three ordinary
  transformers. The final pass supplied 24–35% of that sum in Dory,
  both Ouro models and all three Inklings. The sum clips negative effects
  and combines separate interventions. It cannot price removing a whole pass.

  **Refinement and composition.** [Figs. 2–3 and 14, authors' results](https://zhusq20.github.io/LoopMechanism/).
  Across solutions to 48 GSM8K questions per model, 42–68% of updates
  after pass one kept the leading token, increased its probability and
  reduced entropy. Only 3–22% changed the leader. These categories do
  not exhaust all updates. Longer chains consistently needed more depth
  only for prompt-supplied lookups. Inkling-V rose from 32% to 82% on
  three-hop lookups with one versus three passes. A similar pattern did
  not hold across factual chains and arithmetic. Editing an intermediate
  entity could change the answer. A model can use an intermediate result
  without exposing one distinct reasoning step per pass.
  Treat Parcae's weak response to subject swaps cautiously. Its default
  fact-chain score was 44/220, at chance, and only correct responses
  qualified for swapping (Fig. 3e, Tables 2 and 5).

  **Stopping.** [Figs. 4–8](https://www.alphaxiv.org/abs/2612.looped-language-models-reasoning.pdf#page=5).
  Hidden states could drift or cycle after predictions settled. Relative
  state movement correlated only −0.11 to +0.06 with the change in
  correctness after doubling depth. Shared layers showed similar attention
  statistics across visits, yet the cost of skipping them depended on the visit.

  **Compute.** [Fig. 10, Inkling-V on 128 GSM8K questions](https://zhusq20.github.io/LoopMechanism/).
  With no written reasoning, three passes solved 64 versus 44 for one.
  With unrestricted reasoning, three solved 119 versus 120 for one while
  averaging 173 versus 260 reasoning tokens. Counting prompt, reasoning
  and answer FLOPs, a cheaper one-pass setting matched or beat nine of
  ten deeper settings. The exception was three passes with no written
  reasoning. This comparison covers one model and one task.

  **Serving.** [Section 6, Figs. 9–11 and Appendix A](https://www.alphaxiv.org/abs/2612.looped-language-models-reasoning.pdf#page=8).
  Early drafts with full verification cut single-request time per token
  8–37% without reducing computation. Five models slowed at high concurrency.
  Sharing one selected later key/value cache for generated tokens while
  retaining every prompt cache improved throughput in 23 of 24 memory-budget
  comparisons. The best source varied. The seven-model accuracy check
  ranged from −3.8 to +1.0 percentage points.

## 3. Our speculation

- 2026-12-16. **Speculation.** Let TUL start retrieval early and finish
  writing late. The decisive control would hold the output fixed and
  change only what later chunks read. On a frozen model, identify positions
  where the penultimate and final state predict the same first token.
  Save those positions before intervening. Keep the normal mouth output
  and identical gold history in both runs. Substitute the penultimate
  key/value entry for the final entry at those positions only. Recompute
  downstream reads in the original cyclic order. Compare suffix loss by
  distance and edited-link accuracy with an unchanged replay. Report the
  fraction of positions eligible and repeat on positions with disagreement.

  If later predictions suffer despite current agreement, use early states
  for speculative work and keep the later writes. If the effect is small,
  test actual skipping and measure whole-request time. A cache substitution
  alone saves no computation. Compare fewer passes plus more emitted tokens
  at matched total work, and report single-request latency and throughput
  under a memory limit separately.

## 4. Corrections

- None recorded yet.

## 5. Where our findings disagree

- None recorded yet.

- 2026-12-16. **Scope check.** Section 5 reports that later passes can
  help future tokens after the local prediction stabilizes. Our
  [cache substitutions](../../tul-focus-2026-12-16.md#what-later-questions-need)
  found an 18.1-point loss on 448 edited questions when we replaced late
  writes at agreement positions. On separate web weights we could not
  resolve a mean loss change over 3,072 later tokens. The two tests
  changed published entries after the prefix was complete. Zhu et al.
  removed computation during prefix processing. The web result does
  not directly contradict their intervention.
