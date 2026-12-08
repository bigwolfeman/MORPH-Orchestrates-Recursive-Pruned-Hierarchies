# Paper note: Looped Models are Fast Multi-Token Predictors (Floodgates)

- **Title:** Looped Models are Fast Multi-Token Predictors (Suleymanzade, McLeish, Kim, Kim, Bosselut, 25 Nov 2026)
- **arXiv or URL:** arXiv 2611.33896. Code https://github.com/MisakiTaro0414/floodgates as printed in the abstract, not opened.
- **Local paper text:** none archived
- **Date first noted:** 2026-12-07

## 1. Why we reference it

- 2026-12-07: Self-speculative decoding for trained looped models. One loop pass over k mask places, reading the final-loop key and value cache, drafts k tokens, and the full model verifies them. It is a decode-speed method. It bears on the mouth idea: one deep state can seed several tokens through a shallow pass. Read by a research agent from the PDF text.

## 2. What the paper shows

- 2026-12-07 (Eq. 4, Eq. 5): drafter = LoRA rank 64 plus one mask embedding, trained with a weighted CE over k = 12 places on the model's own greedy text. The base model is frozen.
- 2026-12-07 (Table 1): lossless speedup 3.0x to 6.0x on Ouro (4 loops), 4.5x to 8.2x on 32-loop models, with 19 to 29 tokens accepted per step on the deep models.
- 2026-12-07 (cache ablation): reading the final-loop cache beats reading the first-loop cache by 10 % to 32 % in speed.
- 2026-12-07: no accuracy or hop result. Speed only.

## 3. Our speculation

- 2026-12-07 Speculation: 19 to 29 accepted tokens from one shallow pass over a deep cache says a deep state holds far more than 4 tokens of the continuation on easy text. That supports long chunks from one thought where the text is easy.

## 4. Corrections

- None recorded yet.

## 5. Where our findings disagree

- None recorded yet.
