# Paper note: P2N: Reusing Deep Representations for Greater Effective Depth

- **Title:** P2N: Reusing Deep Representations for Greater Effective Depth (Hao et al., Oct 2026, v3 5 Nov 2026)
- **arXiv or URL:** arXiv 2610.25076. Code https://github.com/LUMIA-Group/P2N as printed in the paper header, not opened.
- **Local paper text:** none archived
- **Date first noted:** 2026-12-07

## 1. Why we reference it

- 2026-12-07: This is the design behind our "shifted loop" port of 2026-11-25 (`lxtul/p2n.py` on branch `lxtul/p2nspan` in the Parcae testbed), the best hop result we hold. No note existed. Full read by a research agent from the PDF text.

## 2. What the paper shows

- 2026-12-07 (Eq. 2): h_t = F(x_t + h_{t-1}). The previous token's core output is added to the current token's core input. No new parameters.
- 2026-12-07 (Table 6): prefix / core / suffix are about one third each (150M 4/4/4, 600M 7/7/7, 1.5B 9/9/9). Only the core is rerun.
- 2026-12-07 (training form): a warm pass with no feedback, then K Jacobi updates in parallel over positions, K drawn from {2, 3} per batch. Loss on the last iterate only. Full gradient. Cost about 1.83x the plain model.
- 2026-12-07 (Table 4, 600M, validation loss): plain 2.0859. Middle 7 layers 2.0511. Middle 11 layers 2.0453. All 21 layers 2.1046, worse than plain.
- 2026-12-07 (Table 5): core in the first third 2.0792, middle third 2.0511, last third 2.0969 (worse than plain).
- 2026-12-07 (Table 3): direct sum 2.0511, RMS matching 2.0543, channel gate 2.0491, scalar gate 2.0494.
- 2026-12-07 (K study): a model trained with K drawn from {2, 3} is stable to K = 32. A model trained at a fixed K breaks past that K.
- 2026-12-07: GSM8K after fine-tuning at 1.5B, 20.9 to 31.8. No multi-hop or algorithmic test. Baselines are at equal tokens, not equal FLOPs.

## 3. Our speculation

- 2026-12-07 Speculation: "all layers is worse than plain" applies to our feedback silent step, which reruns all 14 blocks from the bottom. A core in the middle with blocks after it is the form to test.

## 4. Corrections

- None recorded yet.

## 5. Where our findings disagree

- 2026-12-07: Agreement. Our port solves 16-hop chains at 4 core evaluations (0.98) where the stock loop at depth 4 reads 0.42. The paper has no hop test. Source: Parcae testbed `docs/experiments/successes/2026-11-25-parcae-shifted-loop-follow-on.md`.
- 2026-12-07: Our measurement: the same carry moved once per span (one state per statement) reads chance from 8 hops. The paper tests the token rate only. Source: branch `lxtul/p2nspan`, `docs/experiments/failures/2026-11-25-parcae-shifted-loop-span-carry.md`.
- 2026-12-07: Agreement. A fixed count specialises. Our model trained at exactly one silent step extends to 4/6/6/8/8 hops against 4/6/8/12/12 from a mixed count. Source: `parcae-wt-pcalm` `docs/experiments/successes/2026-12-07-first-pass-with-no-loss.md`.
