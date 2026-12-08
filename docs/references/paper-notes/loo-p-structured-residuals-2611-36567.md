# Paper note: Loo-P: Scaling Looped Transformers with Structured Residuals

- **Title:** Loo-P: Scaling Looped Transformers with Structured Residuals (Xu et al., Nov 2026)
- **arXiv or URL:** arXiv 2611.36567, page https://loo-p-beyond-language.github.io/
- **Local paper text:** none archived
- **Date first noted:** 2026-12-07

## 1. Why we reference it

- 2026-12-07: A training recipe for a standard prelude / core / coda loop. It adds no feedback state, so it bears on residual scale in a loop and not on our re-entry question. Read by a research agent from the page and the arXiv HTML. Appendices were searched, not read.

## 2. What the paper shows

- 2026-12-07 (Eq. 1 and the coefficient definitions): each core visit r scales its attention and FFN branches by g w v_r, with v_r = 1 + beta cos(pi (r + 1/2) / R), a fixed attention-to-FFN ratio rho, and g falling as 1/R and 1/L. No learned parameters. Language uses rho 2, beta 0.5.
- 2026-12-07 (language table, effective depth 20): flat 190.74M reads 2.53166. Naive loop 105.79M reads 2.61374. Loo-P 105.79M reads 2.56796, so 56 % of the gap closes. Pass count is fixed per run.
- 2026-12-07: no reasoning, multi-hop or test-time depth result. No code link on the page.

## 3. Our speculation

- None recorded yet.

## 4. Corrections

- None recorded yet.

## 5. Where our findings disagree

- None recorded yet.
