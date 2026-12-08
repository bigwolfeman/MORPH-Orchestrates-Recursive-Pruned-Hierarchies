# Paper note: History Replays Itself: Unleashing Long-Context Capability in Linear Attention (NoteBank)

- **Title:** History Replays Itself: Unleashing Long-Context Capability in Linear Attention (Li, Laakom et al., 11 Oct 2026)
- **arXiv or URL:** arXiv 2610.15715, page https://nanboli.github.io/notebank-page/ , code https://github.com/NanboLi/NoteBank
- **Local paper text:** none archived
- **Date first noted:** 2026-12-07

## 1. Why we reference it

- 2026-12-07: Not a looped model. It archives chosen text spans of a linear-attention model (Gated DeltaNet, Mamba-2) and replays the retrieved spans as tokens before the question. It bears on a Gated DeltaNet-2 part that must recall far context. Read by a research agent from the page and the paper PDF. Appendix B.4 was not read.

## 2. What the paper shows

- 2026-12-07 (RULER, 1.3B backbones, 1M tokens): Gated DeltaNet mean 1.7 % to 70.3 % with no training, at 0.025 % or less extra FLOPs.
- 2026-12-07 (LongBench v1, 12 tasks): Gated DeltaNet 15.49, 16.07 with replay, 23.03 with a LoRA reader.
- 2026-12-07: no multi-hop result on the page.

## 3. Our speculation

- None recorded yet.

## 4. Corrections

- None recorded yet.

## 5. Where our findings disagree

- None recorded yet.
