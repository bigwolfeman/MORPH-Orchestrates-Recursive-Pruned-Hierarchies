# Paper note: Recurloop Transformer: Superposition Across Depth and Tokens

- **Title:** Recurloop Transformer: Superposition Across Depth and Tokens (Feng et al., 2 Dec 2026)
- **arXiv or URL:** arXiv 2612.03907. Code https://github.com/zgcagi/Recurloop and models https://huggingface.co/collections/zgcagi/recurloop as printed in the abstract. Neither was opened.
- **Local paper text:** none archived
- **Date first noted:** 2026-12-07

## 1. Why we reference it

- 2026-12-07: It feeds the finished state of position t-1 into position t on a second pass, on top of a Parcae-style depth loop. Our chunk model feeds the finished state of a chunk back into the same chunk as a new place (the feedback silent step). The paper is the closest published design to that step. Full read by a research agent from the PDF text, appendices included.

## 2. What the paper shows

- 2026-12-07 (Table B.1): prelude / core / coda are 2/2/2 at 113M, 4/4/4 at 400M, 6/6/6 at 766M and 8/8/8 at 1.3B. The core runs T times with shared weights, T from max(1, Poisson(mu)), mu 8 at the two small sizes and 4 at the two large sizes. Backprop covers the last 4 core iterations.
- 2026-12-07 (Eq. 2): the fed-back state enters at the prelude input as a second residual stream. Stream 1 is the token embedding e_t. Stream 2 is e_t + 0.3 a_t, where a_t is the gated state of position t-1, rescaled to the detached RMS of e_t. Dynamic Hyper-Connections mix the two streams.
- 2026-12-07 (Eq. 4, Eq. 5): training runs K right-shifted passes in parallel. Only passes 2 and later carry a loss. The default schedule is seven K=2 steps then one K=3 step.
- 2026-12-07 (ablations, 113M, Val CE at 10B tokens): plain looped 2.098. Single-stream feedback is worse than plain looped (Recycler 2.118, full-bandwidth 2.102). Two streams read 2.080 with half the tokens. Equal-split streams 2.091. Linear projection in place of the gate and rescale 2.091. Gain 0 reads 2.103.
- 2026-12-07 (schedule ablation): periodic 2.080, shuffled 2.084, staged 2.088.
- 2026-12-07 (Fig. 9): K = 3 to 8 at inference reads the same CE as K = 2. K = 1 is far worse (2.96 at 113M), because pass 1 has no loss.
- 2026-12-07 (Table 1, 1.3B, matched FLOPs): Val CE 1.30 against 1.30 looped and 1.35 flat. GSM8K 73.24 against 59.67 and 46.63.
- 2026-12-07 (Table 3): entity tracking on boxes with one or more updates, 24.1 against 4.9 for both baselines.
- 2026-12-07: FLOP efficiency against the looped baseline, 2.0x at 113M and 2.39x at 400M with 84B tokens.

## 3. Our speculation

- 2026-12-07 Speculation: the paper's single-stream loss and our own record say one thing. A place that must hold both its own content and a working state does not walk. Our additive re-entry on chunk vectors gained no hops (2026-12-04), and the same state as a separate place gained hops (2026-12-05). A second stream is the same separation in width where our pair of places is a separation in length.

## 4. Corrections

- None recorded yet.

## 5. Where our findings disagree

- 2026-12-07: Our measurement: at equal wall time, 7,000 steps of 16 rows, a model with one silent step reads 0.069 to 0.092 nats behind the control with no silence. Paper's claim: gains at equal FLOPs (Table 1). Source: Parcae testbed `parcae-wt-pcalm` `docs/experiments/successes/2026-12-06-silence-from-step-zero-at-equal-time.md` and `2026-12-07-first-pass-with-no-loss.md`. Not a clean disagreement: our horizon is about 0.1B tokens against 10B to 130B, and our model has no depth loop and no second stream.
- 2026-12-07: Agreement. No loss on the first pass is worth 0.023 nats in our model (3.6643 against 3.6870), and that model cannot speak with no silent step (4.66). The paper reports the same shape for K = 1. Source: `2026-12-07-first-pass-with-no-loss.md`.
