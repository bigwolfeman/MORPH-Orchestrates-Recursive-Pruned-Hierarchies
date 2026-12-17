# MORPH Architecture — Paper References

**MORPH** (Orchestrates Recursive Pruned Hierarchies) is a production research model combining
Parcae-style looped transformers with diagonal SSM injection, MORTAR BCSR structured sparsity,
CCA+CSA+HCA triple-axis attention compression, a gated-linear-attention (GLA) retention branch,
JPmHC orthogonal hyper-connection residuals, hybrid
hyperbolic/Euclidean embeddings, STE ternary shadow weights, ReMoE product-key routing, and
Token Superposition Training (TST) during the early pretraining phase.

Papers are grouped by architectural component. "Original work" entries are techniques developed
within the MORPH project with no external precedent.

Local markdown copies are grouped by topic in `[references/MANIFEST.md](references/MANIFEST.md)`.

> **Status note.** Several components cited below were evaluated but **removed** from the current
> architecture: the Titans neural-memory module (§3), Nested Learning (§3), the Multi-Rate Residual
> (§4), the Hyper-Connection Sinkhorn arm (§4), the LeJEPA / SIGReg / LLM-JEPA z-latent objectives,
> the STP / Semantic Step Prediction geodesic regularizers (§7), and MTP heads (§9).
> They are kept here as citations and marked **(removed)** in place, mirroring the Block-ELL
> "(superseded)" treatment in §6. The current cross-iteration memory is the GLA retention branch
> (`morph/model/gla.py`); the sole residual is the JPmHC Cayley hyper-connection.
> Some variables are not renamed in code to keep checkpoint consistency.

---



## 1. Looping & Depth

### WhiteMatter

[Zhang and Ren, version 2](https://arxiv.org/abs/2608.18486v2).
The [paper note](references/paper-notes/whitematter-2608-18486.md) distinguishes
the cyclic prefill schedule, cross-layer KV mixing and our carried recurrence.
The [TUL measurements](tul-revision-value-2026-12-17.md) separate the value
of a revised decoder input from what the model stores for later queries.

### Do Loops Count as Reasoning Steps?

[Zhu et al., alphaXiv v1, December 2026](https://www.alphaxiv.org/abs/2612.looped-language-models-reasoning).
The [paper note and proposed TUL control](references/paper-notes/do-loops-count-as-reasoning-steps-2612.md)
distinguish current prediction, context written for later tokens and the cost of extra passes.



### Parcae — Stable Looped Transformer

**Title:** Parcae: Scaling Laws For Stable Looped Language Models  
**Authors:** Hayden Prairie, Zachary Novack, Taylor Berg-Kirkpatrick, Daniel Y. Fu (UCSD + Together AI)  
**Year:** 2026  
**arXiv:** [2604.12946](https://arxiv.org/abs/2604.12946)  
**MORPH uses:** The negative-diagonal injection parameterization that guarantees spectral radius
ρ(Ā) < 1 (via zero-order-hold / Euler discretization), enabling stable arbitrary-depth looping.
Also the per-sequence Poisson depth sampling during training, which stochastically varies the
number of loop iterations per batch to further reduce loss spikes.  
**Local:** [references/looping-depth/parcae/parcae.md](references/looping-depth/parcae/parcae.md); the 2026-10 LXTUL-on-Parcae testbed code and its filings: [references/looping-depth/parcae/lxtul-testbed/](references/looping-depth/parcae/lxtul-testbed/README.md).

### Poisson Depth Sampling

Documented within the Parcae paper (arXiv:2604.12946, §3.2). Parcae modifies training to sample  
loop depth from a Poisson distribution independently per sequence in a batch, making the model  
robust to variable iteration counts at inference. MORPH adopts this directly for the inner core  
loop (T drawn from a Poisson at `mean_depth`, capped at `max_depth` — 6/8 in the local  
`base.yaml`, 8 in `cloud.yaml`).  

**NOTES:** This has been incredibly stable, and in my testing is faster than equivalent layer depth.  
It also smokes other looped implementations on per bit intelligence.

Some foot guns about looped models: a learned gate seems ideal at face value, but it is generally worse.  
These tend to collapse, and if you solve the collapse problem the learned iterative map is less generalized.  
Poisson depth sampling forces the iterative map to generalize across a wide range of potential depths.

### DiffusionBlocks on recurrent-depth models — see §9 (TESTED, REJECTED)

Applies a diffusion interpretation to Huginn's looped core and trains it as a single-pass denoiser
instead of looping with truncated BPTT. The mode most relevant to MORPH's Parcae core, which is
why it was built and measured. It lost to plain next-token training on every axis that mattered;
the code is off this branch. Verdict: `[.agents/notes/rejected/feature/2026-08-21-diffusionblocks-verdict.md](../.agents/notes/rejected/feature/2026-08-21-diffusionblocks-verdict.md)`.

### Latent exploration — nine papers on whether a latent loop explores (2026-09-18)

Pulled to answer one question: MORPH's TUL slot loop earns nothing from depth (K1-K6 about
+0.002 nats over twelve arms, against the plain looped model's 0.033), and the working
explanation is that every slot target has a one-step optimum. The survey lays the nine papers
on a 2x2 of {one stream, K streams} x {deterministic, stochastic}, fills every cell with what
MORPH already ran, and proposes the one empty cell as an arm with a falsifying prediction:
[references/looping-depth/latent-exploration/2026-09-18-latent-exploration-survey.md](references/looping-depth/latent-exploration/2026-09-18-latent-exploration-survey.md).

**Reasoning by Superposition** — Zhu, Hao, Hu, Jiao, Russell, Tian, NeurIPS 2025.
[Note](references/looping-depth/latent-exploration/reasoning-by-superposition/reasoning-by-superposition.md).
A two-layer transformer with D continuous steps solves D-diameter graph reachability; thought c
is the normalised superposition of every vertex reachable within c steps, and layer 2 expands
that frontier once per pass. **Relevance:** the only positive existence proof for a latent
holding several candidates, at d_model 768, and the theorem form of the hop-distance prediction.
MORPH does not use it: its target has no one-step optimum and ours does.

**The Illusion of Superposition?** — Rizvi-Martel, Rabusseau, Mosbach, COLM 2026
([arXiv 2604.06374](https://arxiv.org/abs/2604.06374)).
[Note](references/looping-depth/latent-exploration/illusion-of-superposition/illusion-of-superposition.md).
Superposition collapses in training-free and fine-tuned regimes and appears only from scratch,
where WIDTH and not depth decides: at matched 15M parameters, 2L-768d scores 96.0 with latents
and 30.9 without, while 12L-320d scores 72.4 and 70.0. **Relevance:** the negative counterpart,
and the reason MORPH's Thought Register collapse (cells rank 1.24 of 4, cosine 0.94) is a
replication rather than a local defect.

**LLMs are Single-threaded Reasoners** — Wu et al. (Baidu), ICLR 2026
([arXiv 2508.03440](https://arxiv.org/abs/2508.03440)).
[Note](references/looping-depth/latent-exploration/single-threaded-reasoners/single-threaded-reasoners.md).
A soft token's prediction matches its top-1 token's and not its second's; the forward pass prunes
the mixture within two or three layers. Gumbel-Softmax at tau 0.5 is the only fix that beats
sampled token CoT. **Relevance:** the mechanism of collapse, and the argument for a temperature
on MORPH's VQ code assignment (`tul.vq_codes`), which does not exist today.

**Parallel Latent Reasoning (PLR)** — Tang, Chen, Chen, Wu, Jiang, Zheng
([arXiv 2601.03153](https://arxiv.org/abs/2601.03153)).
[Note](references/looping-depth/latent-exploration/parallel-latent-reasoning/parallel-latent-reasoning.md).
M learned trigger tokens added to one entry state, pairwise KL repulsion across all streams and
steps, and a softmax gate mixing the streams. Its Theorem 4.4 gives stream diversity as
`D(T) = L^(2T) D(0)` under an L-Lipschitz shared map. **Relevance:** the empty cell already
built, the closed form for why the register collapsed, and the sobering oracle-ceiling result
that width closed the gap to the ceiling without raising it.

**Parallel Test-Time Scaling for Latent Reasoning Models** — You, Li, Liu, Wang, Nie, Li,
ACL 2026 Main ([arXiv 2510.07745](https://arxiv.org/abs/2510.07745)).
[Note](references/looping-depth/latent-exploration/parallel-test-time-scaling/parallel-test-time-scaling.md).
MC-dropout or additive Gaussian noise on an already trained latent model, aggregated by a
LatentRM trained with a step-wise contrastive loss. **Relevance:** the cheapest probe available
to MORPH, because coverage@N is oracle-over-stream and it needs no retraining; their untrained
scalar head scoring below majority voting also says a selector must be learned.

**GRAM — Generative Recursive Reasoning** — Baek, Jo, Kim, Ren, Bengio, Ahn
([arXiv 2605.19376](https://arxiv.org/abs/2605.19376)).
[Note](references/looping-depth/latent-exploration/gram/gram.md).
A learned state-dependent Gaussian added to an HRM/TRM-style recursion, trained by amortized
variational inference with a target-conditioned posterior. Width beats depth on their tasks
(N = 20 at 16 iterations beats every deterministic baseline at 320). **Relevance:** the fullest
version of the empty cell; its ablation says randomness alone is not the mechanism
(TRM + random init 78.53 against GRAM 93.96) and a deterministic target-conditioned map scores
0.00.

**Latent Thought Credit (LTC)** — Zhao et al. (Nankai)
([arXiv 2608.01593](https://arxiv.org/abs/2608.01593)).
[Note](references/looping-depth/latent-exploration/latent-thought-credit/latent-thought-credit.md).
K latent thoughts, M answers each from a frozen post-thought context, per-thought advantage from
the M-answer mean. **Relevance:** its Table 4 measures the K-stream collapse in utility units
(between-thought variance 0.0244 to 0.0043 while within-thought variance rises), and its budget
split says answer replication beats more thoughts at a fixed budget.

**Latent Thought Flow (LTF)** — Zou, Huang, Li, Zhou
([arXiv 2606.16222](https://arxiv.org/abs/2606.16222)).
[Note](references/looping-depth/latent-exploration/latent-thought-flow/latent-thought-flow.md).
A continuous GFlowNet over variable-length latent trajectories, matching a reward proportional to
accuracy times exp(-cost). **Relevance:** the sampler was free to choose depth and chose 1.88 to
1.95 steps on average; that is the one-step optimum reached by a completely different route.

**LSRL** — Hangliang Ren, Findings of EMNLP 2025, pp. 12534-12545
([ACL Anthology](https://aclanthology.org/2025.findings-emnlp.669/); not on arXiv).
[Note](references/looping-depth/latent-exploration/lsrl/lsrl.md).
Decode every recurrent depth of Huginn-3.5B to text, grade each snapshot with GPT-4.1-nano, and
run GRPO on a discounted per-depth process reward. GSM8K 13.49 to 17.76 at r = 8.
**Relevance:** the one number that matters is the shallow ablation, where the whole recipe is
flat at r = 4 (8.36 to 8.59); and the decode-the-cell-and-read-it instrument, which MORPH has
never run on a slot cell.

### LoopCD — Contrastive Decoding Across Recurrent Loops (training-free, deployment only)

**Title:** Decoding Looped Transformers Better for (Almost) Free  
**Authors:** Weihao Liu, Huangjie Zheng, Tianrong Chen, Rohit Dilip, Richard He Bai, Yizhu Jiao,
Yuyang Wang, Ruixiang Zhang  
**Year:** 2026  
**arXiv:** [2610.02185](https://arxiv.org/abs/2610.02185)  
**MORPH uses:** NOTHING shipped. Contrasts a looped model's final-loop token prediction against
an earlier loop's prediction at decode time, training-free, with two variants (logit-space,
hidden-state-space) and an adaptive contrast strength gated on prediction margin. Evaluated on
Ouro-2.6B-Thinking, Huginn, Parcae, and Looped-Qwen3; headline numbers include Ouro's AIME 2024
pass@1 61.88% to 73.33% and Huginn's HumanEval pass@1 22.56% to 31.71%, and halving loop count
while matching full-depth accuracy cuts forward FLOPs 22.5% to 48.2%. Full reading and our
insight log: [references/looping-depth/2026-10-02-loopcd-contrastive-decoding.md](references/looping-depth/2026-10-02-loopcd-contrastive-decoding.md).
**Verdict (Wolfe, 2026-10-02):** deployment-only, no training-time savings, not useful to us as
a drop-in now; kept for insights on the hidden-state contrast mapping to our slot-cell prefix
write and on contrastive decoding's known repetition reduction.

---



## 2. Attention



### CCA — Compressed Convolutional Attention

**Title:** Compressed Convolutional Attention: Efficient Attention in a Compressed Latent Space  
**Authors:** Tomas Figliolia, Nicholas Alonso, Rishi Iyer, Quentin Anthony, Beren Millidge (Zyphra)  
**Year:** 2025  
**arXiv:** [2510.04476](https://arxiv.org/abs/2510.04476)  
**MORPH uses:** Channel-dimension compression (down-project Q/K/V into a shared latent space
of size E/C), causal convolution over K, QK-mean pooling, v-shift (value shift: blend current
and t−1 value projection), learnable temperature, QK-RMSNorm, and CoPE Clipped RoPE inside the
compressed space — all operating before the attention softmax, simultaneously reducing KV-cache,
FLOPs, and parameter count by the compression factor C.  

**NOTES:** This does reduce throughput a noticable amount, the cache savings are immense and make much  
larger training tractable on smaller hardware. It seems to increase sensitivity to KV cache quantization, but  
this is still unclear from current testing. Out of all the techniques that have been ablated, this one is my favorite.  
It is quite clever.

### CSA / HCA — Compressed Sparse & Heavily Compressed Attention

**Title:** DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence  
**Authors:** DeepSeek-AI  
**Year:** 2026  
**Report:** [DeepSeek-V4-Pro on HuggingFace](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf)  
*(No arXiv ID assigned; PDF hosted on HuggingFace model card, released April 24 2026)*  
**MORPH uses:** CSA (even layers): two-stream gated pooling every m=4 tokens → Lightning Indexer
top-k sparse global attention with −∞ causal masking before ReLU and a gathered validity mask.
HCA (odd layers): aggressive single-stream pooling every m=128 tokens → dense attention over the
compressed stream for broad global context. MORPH alternates CSA/HCA by layer index, following
the V4 interleaving pattern.

### XSA — Exclusive Self-Attention

**Title:** Exclusive Self Attention  
**Authors:** Shuangfei Zhai (Apple Machine Learning Research)  
**Year:** 2026  
**arXiv:** [2603.09078](https://arxiv.org/abs/2603.09078)  
**MORPH uses:** The two-line modification that excludes each token from attending to its own
position in the value sum, preventing the "attention similarity bias" where softmax allocates
excessive weight to the self-token and wastes capacity on identity transformation. Applied
inside the local sliding-window branch of every attention layer.

### Residual Attention (AttnRes)

**Title:** Attention Residuals (Technical Report)  
**Authors:** Kimi Team (Moonshot AI)  
**Year:** 2026  
**arXiv:** [2603.15031](https://arxiv.org/abs/2603.15031)  
**MORPH uses:** The per-head learned scalar α that additively combines the current layer's
attention output with a depth-weighted residual from earlier layer outputs, providing stable
gradient flow and bounded hidden-state magnitude as depth scales.

### CoPE — Clipped RoPE

**Title:** CoPE: Clipped RoPE as A Scalable Free Lunch for Long Context LLMs  
**Authors:** Haoran Li, Sucheng Ren, Alan Yuille, Feng Wang  
**Year:** 2026  
**arXiv:** [2602.05258](https://arxiv.org/abs/2602.05258)  
**MORPH uses:** Soft cosine-taper attenuation of low-frequency RoPE components whose wavelength
exceeds the training context length, eliminating out-of-distribution position outliers and
enabling smooth extrapolation to contexts up to 256k tokens without fine-tuning.

**NOTES:** Several positional methods were ablated. CoPE beat NoPE and RoPE by a considerable margin.  
One variant was quite different. CosFormer [https://arxiv.org/abs/2202.08791](https://arxiv.org/abs/2202.08791) provides position directly  
with how it handles attention. This worked as well as CoPE, but the other behaviors of the attention are a minor regression.

### Attention Sinks — StreamingLLM

**Title:** Efficient Streaming Language Models with Attention Sinks  
**Authors:** Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis (MIT + Meta)  
**Year:** 2023 (ICLR 2024)  
**arXiv:** [2309.17453](https://arxiv.org/abs/2309.17453)  
**MORPH uses:** Prepending a small fixed number of learnable "sink" tokens to every sequence so
that the attention mechanism has stable receptacles for concentrated softmax mass, preventing
the instability that arises when initial-token KV entries are evicted from a sliding-window cache.

**NOTES:** I am of the opinion that preventing attention sinking is better than providing a stable place  
for attention sinking. This needs further ablation.

### Massive Activations, outlier and rogue dimensions (diagnostic reading, 2026-10-02)

**Title:** Massive Activations in Large Language Models  
**Authors:** Mingjie Sun, Xinlei Chen, J. Zico Kolter, Zhuang Liu  
**Year:** 2024 (COLM 2024)  
**arXiv:** [2402.17762](https://arxiv.org/abs/2402.17762)  
**MORPH uses:** Nothing shipped. A diagnostic: a few fixed channels carry very large,
nearly input-independent values (a fixed bias; mean-ablation is harmless, zero-ablation is
fatal), and any raw cosine or L2 statistic on such a state measures mostly those channels.
The reading also covers BERT Busters (arXiv 2105.06990), Puccetti et al. (arXiv
2205.11380), Quantizable Transformers (arXiv 2306.12929), Rogue Dimensions (Timkey and van
Schijndel, arXiv 2109.04404: per-dimension standardisation is the fix for similarity),
Ethayarajh 2019 (arXiv 1909.00512) and All-but-the-Top (arXiv 1702.01417). Local reading:
[references/attention/massive-activations/massive-activations.md](references/attention/massive-activations/massive-activations.md).
MORPH measurement (the plain prelude's channels 194/899/1018/905 vs the slot-loop arms):
[.agents/notes/proposed/architecture/2026-10-02-layernorm-common-mode-in-latent-targets.md](../.agents/notes/proposed/architecture/2026-10-02-layernorm-common-mode-in-latent-targets.md).

### Value Shift

The v-shift (blending the current-step value projection with the previous-step value projection)
is introduced and described in the CCA paper (Figliolia et al., arXiv:2510.04476) as part of the
CCA mechanism. No independent prior paper. See the CCA entry above.

---



## 3. Memory



### GLA — Gated Linear Attention (retention branch)

**Title:** Gated Linear Attention Transformers with Hardware-Efficient Training  
**Authors:** Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, Yoon Kim  
**Year:** 2023 (ICML 2024)  
**arXiv:** [2312.06635](https://arxiv.org/abs/2312.06635)  
**MORPH uses:** Current cross-iteration memory path. `morph/model/gla.py` implements per-key-channel
gated linear attention with optional carry of the final state `S_T` across core-loop iterations;
output is gated and GroupNorm'd following the paper. Enabled by default (`retention: true` in
`base.yaml`) on configured section-local layers, beside CCA+CSA/HCA attention rather than as a
full-block interleave.

### RAVEN — Sparse Memory Routing (planned on GLA)

**Title:** Raven: High-Recall Sequence Modeling with Sparse Memory Routing  
**Authors:** Arshia Afzal, Aviv Bick, Eric P. Xing, Volkan Cevher, Albert Gu (goombalab)  
**Year:** 2026  
**PDF:** [github.com/goombalab/raven](https://github.com/goombalab/raven/blob/main/raven.pdf)  
**Local:** [references/memory/raven/raven.pdf](references/memory/raven/raven.pdf)  
**MORPH uses:** NOT YET. Planned upgrade to the GLA retention branch: replace dense
per-slot SSM writes with a learned top-k router over a fixed slot memory (RSM), so
unselected slots are untouched. README TODO: apply RAVEN attention on GLA.

### Fast Weight Attention for Continual Learning

**Title:** Fast Weight Attention for Continual Learning  
**Authors:** Yifan Zhang, Steve Ta, Jasper Zhang, Jichen Feng, Shuzhen Li, Yongxin Zhang, Yifeng Liu, Huizhuo Yuan, Mengdi Wang, Quanquan Gu, Andrew Chi-Chih Yao (ByteDance Seed, Princeton, Tsinghua, UCLA, Hyperbolic Labs)  
**Year:** 2026  
**arXiv:** [2608.27763](https://arxiv.org/abs/2608.27763) · [Hugging Face](https://huggingface.co/papers/2608.27763)  
**Local:** [references/memory/fast-weight-attention/fast-weight-attention.md](references/memory/fast-weight-attention/fast-weight-attention.md)  
**MORPH relevance:** Unified framework analyzing recurrent fast weights and selective SSMs under read-after-write autoregressive semantics. Introduces the Falcon family of normalized first-order updates (scalar NLMS, per-column, sliding-window mini-batch) and positive-decay renormalization that stabilize associative memory updates against divergence during autoregressive inference and continual learning.

### Titans — Neural Memory (removed)

**Title:** Titans: Learning to Memorize at Test Time  
**Authors:** Ali Behrouz, Peilin Zhong, Vahab Mirrokni (Google Research)  
**Year:** 2025  
**arXiv:** [2501.00663](https://arxiv.org/abs/2501.00663)  
**MORPH history (removed):** An earlier MORPH version used the Titans Memory-Augmented Context
(MAC) variant: a deep-MLP memory M updated on the forward pass via momentum-accelerated
associative-loss minimization (S_t = η_t·S_{t-1} − θ_t·∇‖M(k)−v‖², M_t = (1−α_t)·M_{t-1} + S_t).
This module was **removed**; any benefits are dubious, instability is common.

**NOTES:** This is extremely unstable. Spent months working with it across various modalities and architectures.  
It is very collapse prone. SigREG helps a lot but the fast weights still tend to collapse all the MLP weights and rely on attention only.  
Then the backbone model attention sinks so heavily on the prepended tokens that it goes totally divergent.  
The worst part is that this behavior is sensitive to the data. If a data mix survives long enough the memory generally won't collapse.

My current thinking is that it needs a better loss function to fight the divergence, or it is related to the decay (RAVEN may work) 

I ablated several JEPA-like hidden state predictors that seemed to help, but were still unstable. It is difficult to have a second  
loss function, as the fast weights update during forward pass and applying a second GD after that is a total lobotomy.  
The 2 loss values must modify the same gradient update. 

### Nested Learning (removed)

**Title:** Nested Learning: The Illusion of Deep Learning Architecture  
**Authors:** Ali Behrouz, Meisam Razaviyayn, Peilin Zhong, Vahab Mirrokni  
**Year:** 2025 (NeurIPS 2025)  
**arXiv:** [2512.24695](https://arxiv.org/abs/2512.24695)  
**MORPH history (removed):** Nested Learning frames optimizers and architectures as multi-level
associative-memory processes (continuum memory systems, self-referential modules). It informed
early MORPH thinking around multi-timescale memory and the Titans lineage, but no Nested Learning
module ships in the current code. Kept as related work for the removed memory stack.  

**NOTES:** This works well, it is just slow. Lots of very interesting things can be done with this optimizer. AdEMAMix beats it outright. Muon generally matches. The CMS used for tile grading came from an implementation of nested learning, it is just an EMA.

---



## 4. Residual Streams



### JPmHC — Jacobian-Preserving Manifold Hyper-Connections (Cayley)

**Title:** JPmHC: Dynamical Isometry via Orthogonal Hyper-Connections  
**Authors:** Biswa Sengupta, Jinhua Wang, Leo Brunswic (JP Morgan Chase LLM Suite Team)  
**Year:** 2026  
**arXiv:** [2602.18308](https://arxiv.org/abs/2602.18308)  
**MORPH uses:** The sole Hyper-Connection residual (selected unconditionally; the old
`residual_mode` config knob was removed). Widens the
residual stream to n parallel C-dim streams with input-dependent H^pre/H^post/H^res mappings.
Constrains H^res to the Stiefel manifold via Cayley transform of a skew-symmetric matrix,
giving exact dynamical isometry (all singular values = 1) without iterative Sinkhorn
normalisation — 5.2× cheaper H^res than the bistochastic variant at equal stream count.
Free-probability analysis predicts Jacobian spectra for structured skips; memory-efficient
implicit differentiation for the Cayley fixed-point projection. MORPH's `hyper_connections.py`
and fused Triton kernel (`fused_hyper_connection.py`) implement this mechanism.

### mHC — Manifold-Constrained Hyper-Connections (related work)

**Title:** mHC: Manifold-Constrained Hyper-Connections  
**Authors:** Zhenda Xie, Yixuan Wei, Huanqi Cao, et al. (DeepSeek-AI)  
**Year:** 2025  
**arXiv:** [2512.24880](https://arxiv.org/abs/2512.24880)  
**Relation to MORPH:** mHC uses n parallel full-C-dim streams with an n×n doubly-stochastic
mixing matrix (Sinkhorn-Knopp, Birkhoff polytope), plus aggregation (H^pre) and distribution
(H^post) vectors with dynamic input-dependent gating. MORPH evaluated this as an alternate
HC arm but **removed** the Sinkhorn variant; the Cayley JPmHC variant is the only residual.

### Hyper-Connections (predecessor to mHC, related work)

**Title:** Hyper-Connections  
**Authors:** Defa Zhu et al. (ByteDance)  
**Year:** 2024 (ICLR 2025)  
**arXiv:** [2409.19606](https://arxiv.org/abs/2409.19606)  
**Relation to MORPH:** Origin of the multi-stream residual concept. HC uses unconstrained n×n
mixing matrices; MORPH's manifold-constrained JPmHC (Cayley) variant descends from this line.
(MORPH's now-removed MRR was a much simpler per-channel-diagonal take on different update rates.)

---



## 5. Embeddings



### Lorentz / Hyperbolic Embeddings

**Title:** Learning Continuous Hierarchies in the Lorentz Model of Hyperbolic Geometry  
**Authors:** Maximilian Nickel, Douwe Kiela (Facebook AI Research)  
**Year:** 2018 (ICML 2018, pp. 3776–3785)  
**arXiv:** [1806.03417](https://arxiv.org/abs/1806.03417)  
**MORPH uses:** The Lorentz (hyperboloid) model of hyperbolic geometry for embedding the
hierarchical component of the hybrid token embedding, enabling compact representation of
power-law / tree-structured semantic relationships that Euclidean embeddings require far more
dimensions to approximate.

**NOTES:** This is very sensitive to quantization for obvious reasons. Even fp8 is a major regression.

### Hybrid (Mixed-Curvature) Embeddings

**Title:** Learning Mixed-Curvature Representations in Products of Model Spaces  
**Authors:** Albert Gu, Frederic Sala, Beliz Gunel, Christopher Ré (Stanford)  
**Year:** 2019 (ICLR 2019)  
**OpenReview:** [HJxeWnCcF7](https://openreview.net/forum?id=HJxeWnCcF7)  
*(No arXiv preprint; canonical reference is OpenReview)*  
**MORPH uses:** The product-manifold formalism combining Euclidean and hyperbolic (Lorentz)
components in a single embedding space, giving the model heterogeneous curvature — flat space
for local syntactic structure, negatively curved space for hierarchical/ontological structure.
MORPH's `embeddings.py` implements this as eucl ⊕ Lorentz with learned mixing weights.

---



## 6. Sparsity & Routing



### Lottery Ticket Hypothesis (LTH)

**Title:** The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks  
**Authors:** Jonathan Frankle, Michael Carbin (MIT CSAIL)  
**Year:** 2019 (ICLR 2019)  
**arXiv:** [1803.03635](https://arxiv.org/abs/1803.03635)  
**MORPH uses:** Conceptual foundation for structured sparsity. LTH shows that dense networks
contain sparse subnetworks ("winning tickets") that match full accuracy when retrained from
early initialization. MORPH does not implement the full iterative prune-and-rewind protocol;
instead CMS selects block-sparse topology (128×128 execution blocks) from importance scores accumulated
during dense pretraining, then compacts to hardware-efficient sparse weights. The hypothesis
motivates why aggressive block pruning can retain capability after the dense→prune→compact
schedule.

### Block-ELL Sparse Format (superseded)

**Source:** NVIDIA cuSPARSE Library + NVIDIA Technical Blog  
**Reference:** "Accelerating Matrix Multiplication with Block Sparse Format and NVIDIA Tensor Cores" — NVIDIA Developer Blog (2023);  
cuSPARSE [Blocked-ELL Storage Format Documentation](https://docs.nvidia.com/cuda/cusparse/storage-formats.html)  
**MORPH history:** Early MORPH pruning used Blocked-Ellpack (Blocked-ELL) tiles with a companion
column-index array. This backend was removed 2026-06-11 in favor of MORTAR BCSR + MegaBlocks STK
kernels (see MegaBlocks entry below).

### MegaBlocks — Block-Sparse GPU Kernels (STK)

**Title:** MegaBlocks: Efficient Sparse Training with Mixture-of-Experts  
**Authors:** Trevor Gale, Deepak Narayanan, Cliff Young, Matei Zaharia (Stanford, Microsoft Research, Google Research)  
**Year:** 2022 (MLSys 2023)  
**arXiv:** [2211.15841](https://arxiv.org/abs/2211.15841)  
**MORPH uses:** The Sparse Toolkit (STK) block-sparse Triton kernels vendored in `morph/sparse/stk`,  
originally developed for dropless MoE routing via blocked-CSR/COO encodings and transpose-index  
tricks. MORPH repurposes these kernels for MORTAR 128×128 BCSR sparse matmul after carve() —  
measured 3.09× faster at 0.25 density, replacing the slower Block-ELL backend.

### ReMoE — Differentiable MoE Routing

**Title:** ReMoE: Fully Differentiable Mixture-of-Experts with ReLU Routing  
**Authors:** Ziteng Wang, Jun Zhu, Jianfei Chen (Tsinghua University)  
**Year:** 2024 (ICLR 2025)  
**arXiv:** [2412.14711](https://arxiv.org/abs/2412.14711)  
**MORPH uses:** ReLU-based continuous routing over contiguous d_ff hidden-neuron clusters
(`TileRouter` in `morph/model/routing.py`), replacing the non-differentiable TopK gate with a
differentiable ReLU gate that naturally produces sparse expert selection without the gradient
discontinuity of standard MoE routing.

**NOTES:** I lit up when I read this paper. I knew the per tile nature of MORPH was ideal for this.  
I have generally seen that this per-token tile-selection routing is superior to full density activation.

The 16x16 tile granularity hits a wall at around 20% density where the model regresses dramatically. 25% is a safe density across tests and is with in error of baseline full density when pruned gradually.

### PEER — Product Key Retrieval

**Title:** Large Memory Layers with Product Keys  
**Authors:** Guillaume Lample, Alexandre Sablayrolles, Marc'Aurelio Ranzato, Ludovic Denoyer,  
Hervé Jégou (Facebook AI Research)  
**Year:** 2019 (NeurIPS 2019)  
**arXiv:** [1907.05242](https://arxiv.org/abs/1907.05242)  
**MORPH uses:** The product-key lookup mechanism (decomposed key = k₁ ⊗ k₂ for O(√N) search)  
as the routing primitive for selecting which d_ff neuron-clusters to activate per token  
(`TileRouter`). MORPH adopts the PEER routing mechanism (not the full PEER layer  
computation — clusters remain full-rank, not rank-k projections).

---



## 7. Regularization & Self-Supervised Objectives



### STP — Semantic Tube Prediction (Geodesic Regularizer) (removed)

**Title:** Semantic Tube Prediction: Beating LLM Data Efficiency with JEPA  
**Authors:** Hai Huang, Yann LeCun, Randall Balestriero (galilai-group / NYU)  
**Year:** 2026  
**arXiv:** [2602.22617](https://arxiv.org/abs/2602.22617)  
**MORPH history (removed):** An earlier MORPH version applied the paper's geodesic smoothness
constraint to hidden-state trajectories during pretraining (not fine-tuning as in the paper)
with a multi-scale scheme (strides 1,2,4,…,τ=64). The regularizer was **removed** along with
`morph/model/prediction.py`; the current training loss is plain next-token cross-entropy. Extensive testing on this showed that potentially applying STP at punctuation boundaries (.,;!?--\n) during pretraining has some benefit to autoregressive generation.

**NOTES**: This was tested in pretraining and sft as well as Step STP in sft, and my own version punc STP (apply STP at punctuation boundaries) during pretraining and sft.  
These work great in SFT, especially punc-STP. I also observe consistent effects in pretraining out to 1B tokens, but its not clear there are down stream benefits. Using any STP during pretraining makes SFT need less data with or with out STP, but still using STP during SFT has massive improvements.

The winning recipe across all the STP/JEPA ablations I did was to do punc-STP during pretraining, then do punc-JEPA in reinforcement learning (it is JEPA like. Predict the final hidden state at next punc boundary from every position in the sequence leading up to it). I think my scale was too small to see major benefits here, I tested LoRA on several models and as I moved up it had stronger effects on reducing repetition and data quantity needed. The hidden state prediction needed the smoothness STP provided to really compound this effect. AR diversity was much better and stayed on topic for several more sentences on average (blind A/B with both human and LLM).

This was all removed because the interp work this needed and the scale testing it needed were too much.  
Punc-STP during pretraining has no noticable effect on ppl or training wall clock. I am considering using it during the cloud training deployement so that the regularization is in the base if I find other uses for it later.

### LeJEPA — Latent Prediction Without Collapse (removed)

**Title:** LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics  
**Authors:** Randall Balestriero, Yann LeCun (galilai-group / NYU)  
**Year:** 2025  
**arXiv:** [2511.08544](https://arxiv.org/abs/2511.08544)  
**MORPH history (removed):** An earlier MORPH version added a split_nsm z-latent prediction
objective (backbone predicts mean(next-segment z_coda); memory predicts the next-segment prelude
state) with the SIGReg anti-collapse regularizer. The z-latent / JEPA objectives were **removed**
(`morph/model/prediction.py` no longer exists). 
Several z-latent objectives were tested with varying success. LLM-JEPA was tested and a synth dataset for pretraining resembling LLM-JEPA was also tested. Results were mixed at this scale.

### SIGReg — Sketched Isotropic Gaussian Regularization (removed)

Introduced in the LeJEPA paper (Balestriero & LeCun, arXiv:2511.08544). SIGReg uses randomized
1D projections and characteristic-function matching to enforce that learned embeddings follow
an isotropic Gaussian distribution, preventing representation collapse with linear time and
memory complexity. MORPH applied SIGReg to z-latent embeddings; **removed** together with the
LeJEPA objective above.

### LLM-JEPA (removed)

**Title:** LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures  
**Authors:** Hai Huang, Yann LeCun, Randall Balestriero (galilai-group)  
**Year:** 2025  
**arXiv:** [2509.14252](https://arxiv.org/abs/2509.14252)  
**MORPH history (removed):** An earlier MORPH version applied the hybrid objective combining
next-token prediction with a JEPA embedding-space prediction loss over related text views
(e.g., code snippet ↔ docstring). **Removed** with the rest of the z-latent / JEPA stack
(`morph/model/prediction.py` no longer exists).

### Semantic Step Prediction (removed lineage)

**Title:** Semantic Step Prediction: Multi-Step Latent Forecasting in LLM Reasoning Trajectories
via Step Sampling  
**Authors:** Yidi Yuan  
**Year:** 2026  
**arXiv:** [2604.18464](https://arxiv.org/abs/2604.18464)  
**MORPH history (removed):** Step-boundary follow-up to STP (arXiv:2602.22617). Argues that
sampling the STP geodesic loss at semantic reasoning-step boundaries (rather than random token
positions) dominates the geometric outcome. MORPH never shipped this variant; it is archived as
related work for the removed STP / latent-prediction stack (`morph/model/prediction.py` no longer exists). Local notes only (no PDF in the archive). Inspired punc-STP.

### Target normalisation in latent prediction (reading, 2026-10-02)

**Sources:** data2vec (arXiv 2202.03555), I-JEPA (arXiv 2301.08243 and its code), BYOL
(arXiv 2006.07733), VICReg (arXiv 2105.04906), MAE (arXiv 2111.06377), Colton 2025 on
I-JEPA's feature normalisation (arXiv 2508.02829).  
**MORPH uses:** The latent-selected loop's target (`pooled_span_states`: EMA prelude twin,
span mean, LayerNorm without affine) follows the data2vec / I-JEPA per-vector LayerNorm.
The reading records what each method normalises and why, and that a per-vector LayerNorm
does not remove a direction every target shares; per-coordinate standardisation with fixed
statistics does (`tul.latent_pre_target_norm: standard` in the stage-1 build). Local
reading: [references/regularization-objectives/target-normalisation/target-normalisation.md](references/regularization-objectives/target-normalisation/target-normalisation.md).

---



## 8. Feed-Forward Networks



### SwiGLU — Gated Feed-Forward Activation

**Title:** GLU Variants Improve Transformer  
**Authors:** Noam Shazeer (Google)  
**Year:** 2020  
**arXiv:** [2002.05202](https://arxiv.org/abs/2002.05202)  
**MORPH uses:** SwiGLU (Swish-gated linear unit) as the MLP activation function in all
feed-forward sublayers — `FFN(x) = (xW₁ ⊙ Swish(xV)) · W₂` — providing a gated nonlinearity
that consistently outperforms GELU/ReLU variants on perplexity at equal parameter count.

---



## 9. Training Objectives



### MTP — Multi-Token Prediction (removed)

**Title:** Better & Faster Large Language Models via Multi-token Prediction  
**Authors:** Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz,
Gabriel Synnaeve (Meta FAIR)  
**Year:** 2024  
**arXiv:** [2404.19737](https://arxiv.org/abs/2404.19737)  
**Status:** Not in the current code — there are no MTP heads in `morph/`; the training loss is
plain single-token next-token cross-entropy. Kept as a citation. Requires larger scale to benefit.

### Multi-objective gradient assignment (TUL, diagnostic — nothing shipped)

Read together, these decide the NEXT move rather than justify a current one. The
TUL core carries several objectives at once — `ce_emit` (direct, one token),
`ce_main` and `ce_plast` (indirect, through the coda's attention over slots), and
the MUX head on the arms that build it. `train.py::_preclip_probe` reads `p.grad`
after the backward of the SUMMED objective, so it cannot tell these three modes
apart, and they take opposite fixes. `lab/divergence/objective_split.py` measures
the split; pre-registration in
`lab/experiments/planned/2026-08-27-objective-split.md`.

| mode | signature | fix, and its paper |
| --- | --- | --- |
| conflict | `cos(g_a, g_b) < 0` | project — PCGrad, CAGrad |
| domination | `cos ≈ 0`, one norm ≫ the other | rescale — GradNorm, MGDA |
| starvation | `cos > 0`, one norm tiny | decouple — spectral decoupling |

**Gradient Starvation: A Learning Proclivity in Neural Networks** — Pezeshki,
Kaba, Bengio, Courville, Precup, Lajoie (NeurIPS 2021),
[2011.09468](https://arxiv.org/abs/2011.09468). Under cross-entropy, features
that explain the target early SUPPRESS the learning of others: they couple
through the logits, and the dominant feature keeps the residual small so nothing
else receives gradient. **TUL relevance:** this is a literal description of
`ce_plast − ce_emit = −0.2191` — the coda's free token path already explains the
next span's first token, so the slot path never gets a residual to learn from.
Their fix, **spectral decoupling**, is an L2 penalty on the LOGITS rather than
the weights, which removes the coupling term. Not tried here.

**Gradient Surgery for Multi-Task Learning (PCGrad)** — Yu, Kumar, Gupta, Levine,
Hausman, Finn (NeurIPS 2020), [2001.06782](https://arxiv.org/abs/2001.06782).
Project one task gradient onto the normal plane of another when their cosine is
negative. **TUL relevance:** the fix IF the split comes back with a negative
cosine, and a no-op if it does not — there is nothing to project away at cos ≈ 0.

**Conflict-Averse Gradient Descent (CAGrad)** — Liu et al. (NeurIPS 2021),
[2110.14048](https://arxiv.org/abs/2110.14048). Unlike PCGrad it provably
converges to a minimum of the AVERAGE loss, which matters here: TUL has one
objective it actually cares about (`ce_main`) and the rest are means to it, so an
arbitrary Pareto point is not an acceptable landing place.

**Adapting Auxiliary Losses Using Gradient Similarity** — Du, Czarnecki,
Jayakumar, Farajtabar, Pascanu, Lakshminarayanan (2018),
[1812.02224](https://arxiv.org/abs/1812.02224). Gate an auxiliary loss on the
cosine between its gradient and the main task's; guaranteed to converge to
critical points of the main task. **TUL relevance:** the cheapest possible use of
the split probe — if `cos(g_mux, g_main) < 0` at some point in training, drop the
head there instead of tuning `mux_beta`.

**Revisiting Locally Supervised Learning (InfoPro)** — Wang, Ni, Song, Yang,
Huang (ICLR 2021), [2101.10832](https://arxiv.org/abs/2101.10832). Training
gradient-isolated modules with a LOCAL loss "tends to collapse task-relevant
information at early layers"; their fix preserves input information alongside the
local objective rather than enlarging the local target. **TUL relevance: the
closest match in the literature to our disease.** `ce_emit` is a local loss on
the core, and "the plan became a one-token predictor" is InfoPro's predicted
outcome, not a surprise. It also argues against the naive fix: a BIGGER local
target is not what worked for them.

**In Defense of the Unitary Scalarization for Deep Multi-Task Learning** — Kurin,
De Palma, Kostrikov, Whiteson, Kumar (NeurIPS 2022),
[2201.04122](https://arxiv.org/abs/2201.04122). Plain summed losses, with
ordinary regularization, match or beat PCGrad/CAGrad/MGDA across their benchmarks
at a fraction of the memory and runtime. **Recorded as the reason NOT to start
with gradient surgery** — it is the counter-evidence to the three rows above, and
it means the split probe must show a real negative cosine before any of them is
worth the per-task gradient cost.

### STE Ternary — Straight-Through Estimator + BitNet b1.58

**Title:** The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits  
**Authors:** Shuming Ma, Hongyu Wang, Lingxiao Ma, Lei Wang, Wenhui Wang, Shaohan Huang,
Li Dong, Ruiping Wang, Jilong Xue, Furu Wei (Microsoft Research)  
**Year:** 2024  
**arXiv:** [2402.17764](https://arxiv.org/abs/2402.17764)  
**MORPH uses:** STE-based ternary quantization via shadow weights: full-precision  
optimizer state maintained in fp32 shadow weights, which are quantized to {−1, 0, +1} for  
the forward pass using absmean scaling, with straight-through gradients flowing back to the  
shadow weights. This is the only ternary training method validated to work reliably at scale  
(8 alternatives tested in prior ablations, STE ternary won).

The implementation covers the backbone scope (`ternary_scope: backbone` — MLP/mix/mhc
projections); attention projections stay bf16.

**NOTES:** I spent a long time trying everything under the sun to keep the weights as ternary with out keeping full shadow weights behind it. Nothing worked. If you know a method, please let me know. I even tried applying EGGROLL to the ternary weights and that didn't work. [https://arxiv.org/abs/2511.16652](https://arxiv.org/abs/2511.16652)

### TWN — Ternary Weight Networks (least-squares scale rule)

**Title:** Ternary Weight Networks  
**Authors:** Fengfu Li, Bin Liu, Xiaoxing Wang, Bo Zhang, Junchi Yan (AMSS CAS + Shanghai
Jiao Tong University)  
**Year:** 2016  
**arXiv:** [1605.04711](https://arxiv.org/abs/1605.04711)  
**The scale rule:** minimizing ‖W − αW̃‖² over a ternary code W̃ ∈ {−1,0,+1} at a fixed
threshold Δ gives a closed-form optimum (§2.3, Eq. 5): α*_Δ = mean of |W_i| over the
entries whose |W_i| exceeds Δ (the nonzero set I_Δ), not the mean over all entries. Their
rule-of-thumb threshold (§2.3, following Eq. 6) is Δ* ≈ 0.75·E(|W|) for Gaussian-assumed
weights (0.6σ for N(0,σ²), which equals 0.75E(|W|); (2/3)E(|W|) for a uniform assumption)
— **0.75, not 0.7.**  
**MORPH relation:** the shipped `symmetric` mode (`morph/model/ternary_qat.py`) follows
BitNet b1.58's rule instead: γ = mean(|W|) over ALL entries at a fixed threshold
0.5·mean(|W|), which averages the zeroed entries into the scale and shrinks a
Gaussian-shaped layer's ternary norm to ~0.67 of the latent (measured 0.668 on the
Parcae-entry core, 2026-09-09). The new `norm_match` mode (γ = ‖W‖/√nnz) is the
norm-preserving cousin of TWN's least-squares α* — it does not restrict itself to the
mean-of-survivors form, but like Eq. 5 it conditions the scale on the surviving (nonzero)
entries rather than the whole tensor.  
**Local copy:** `docs/references/training-objectives/ternary-weight-networks/ternary-weight-networks.md` (full text, equations transcribed section by section); PDF at
`ignored/papers/twn-1605.04711.pdf` (gitignored).

### Token Superposition Training (TST)

**Title:** Efficient Pre-Training with Token Superposition  
**Authors:** Bowen Peng, Théo Gigant, Jeffrey Quesnelle (Nous Research)  
**Year:** 2026  
**arXiv:** [2605.06546](https://arxiv.org/abs/2605.06546)  
**MORPH uses:** Two-phase Token Superposition Training as a drop-in pretraining schedule with no
architecture, tokenizer, or optimizer change. Phase 1 packs `tst_bag_size` contiguous tokens into
one position and trains with multi-hot cross-entropy (MCE) through the existing fused-CE path;
phase 2 recovers with standard next-token prediction (`bag_size=0`). Controlled by
`training.tst_bag_size` and `training.tst_ratio` in `base.yaml` (default bag 6, ratio 0.3 →
superposition for the first 30k of a 100k-step run). Eval and generation always use `bag_size=0`;
`tst_bag_size=0` is bit-identical to the pre-TST baseline. Curriculum configs deliberately disable
TST (`pretrain_curriculum.yaml`).

### DiffusionBlocks — block-wise training via diffusion interpretation (TESTED, REJECTED)

**Title:** DiffusionBlocks: Block-wise Neural Network Training via Diffusion Interpretation  
**Authors:** Makoto Shing, Masanori Koyama, Takuya Akiba (Sakana AI, U. Tokyo)  
**Year:** 2026 (ICLR 2026; v1 2025)  
**arXiv:** [2506.14202](https://arxiv.org/abs/2506.14202)  
**MORPH uses:** NOTHING. Built, trained, measured, rejected 2026-08-21; the implementation was
removed from `master` and parked on `park/db-master-line` and `feat/db-objective-l2`. Verdict and
numbers: `[.agents/notes/rejected/feature/2026-08-21-diffusionblocks-verdict.md](../.agents/notes/rejected/feature/2026-08-21-diffusionblocks-verdict.md)`;
ledger row: `ablation-ledger.md` "Rejected — DiffusionBlocks". Two separable modes.
(a) *Block-wise*: cut `L` layers into `B` σ-range-specialised blocks, each trained by its own
denoising objective, cutting params + grads + **optimizer state** by `B` (unlike gradient
checkpointing, App. G) — but with **no compute saving** (App. H: `L·K` layer evals either way).
(b) *Recurrent-depth* (§5.5, App. E.5): applied to **Huginn**, MORPH's closest published relative
(2 prelude / 4-layer recurrent core / 2 coda vs MORPH's 4:6:4). For that case the paper explicitly
does **NOT** partition into blocks — *"recurrent-depth models do not require block partitioning
since the entire network is applied recurrently"* — it trains the whole net as a single-pass
denoiser at a sampled σ, deleting `K` iterations and truncated BPTT from the training step
(~10× less compute; MAUVE 0.49 → 0.70, but at 3× the epochs and no true perplexity).
Key facts for us: the framework is **optimizer-agnostic** (AdamW throughout, nothing in the theory
needs it — so AdEMAMix is compatible, but every step-counted schedule stretches by `B`); the
inter-block seam is a *prescribed* convex contraction `z_b = α z_{b-1} + (1−α)D`, `α = σ_b/σ_{b-1}`,
which is a `ρ(J_core) ≤ 1` handle of exactly the kind
`Ai-notes/06-19-2026/MORPH-Iterative-Map-Dynamics/MENTAL-MODEL.md` asks for; equi-probability σ
partitioning matters far more than the layer split (FID 38.03 vs 43.53); quality holds to ~8
layers/block and degrades below. Costs: true perplexity becomes uncomputable, the causal-consistency
mask doubles sequence length (colliding with TUL's slot budget), and TUL's 1.6× conditional-compute
win is largely redundant under mode (b).  
**CAUTION:** as rendered in v4, Eq (3)–(5) carry a sign that makes noise *increase* down the
schedule; use the EDM (Karras et al. 2022, Alg. 2) form. See the assessment doc §4.5.

---



## 10. Optimizer



### AdEMAMix — Dual-EMA Adam Variant

**Title:** The AdEMAMix Optimizer: Better, Faster, Older  
**Authors:** Matteo Pagliardini, Pierre Ablin, David Grangier (EPFL, Apple)  
**Year:** 2024 (ICLR 2025)  
**arXiv:** [2409.03137](https://arxiv.org/abs/2409.03137)  
**MORPH uses:** Optional training optimizer (`cfg.training.optimizer: ademamix_b1zero` —
MORPH's β1=0 fork with a fused Triton kernel for 2-buffer 8-bit state and AdamW8bit memory
parity; the stock 3-buffer bitsandbytes `ademamix` path was removed). Extends AdamW with a
second very-slow momentum EMA (decay β3, `base.yaml` default 0.999) mixed into the update via
weight α (default 8.0): `update = (m₁ + α·m₂)/(√ν + ε) + λ·p`. α and β3 require their own warmup
schedulers (`t_alpha`, `t_beta3`) distinct from LR warmup — essential for stability under
MORPH's flat-LR recipe. Includes prune-aware dead-state masking for CMS-carved weights.

Ablated against AdamW, Muon, and Nested Optimizer. Has the best memory footprint and convergence. β1=0 can be unstable. It seems mostly solved.

---



## 11. Tokenization & Data



### StarCoder2 — Tokenizer

**Title:** StarCoder 2 and The Stack v2: The Next Generation  
**Authors:** Anton Lozhkov, Raymond Li, Loubna Ben Allal, et al. (BigCode / HuggingFace)  
**Year:** 2024  
**arXiv:** [2402.19173](https://arxiv.org/abs/2402.19173)  
**MORPH uses:** The StarCoder2 tokenizer (49,152-vocabulary BPE, fill-in-the-middle capable,
600+ programming languages) for code data in MORPH's mixed OpenWebText + code pretraining.
The 49k vocab cleanly stacks with a bigram hash-vocab prefix for rare byte patterns.

**NOTES:** I ablated every tokenizer I am aware of between 16k-128k vocab. Starcoder 2 behaves the best per bit with Granite and Phi right behind. This was tested across 3 seeds to 100m tokens and 1 seed with 2 data mixtures. This tokenizer is particularly strong for math, it subdivides numbers into individual tokens to help the LLM reason about the problem more easily.

---



## 12. Inference Scaling



### Zyphra RSA — Markovian Recurrent Speculative Aggregation

**Title:** ZAYA1-8B Technical Report  
**Authors:** Robert Washbourne, Rishi Iyer, Tomas Figliolia, et al., Beren Millidge (Zyphra)  
**Year:** 2026  
**arXiv:** [2605.05365](https://arxiv.org/abs/2605.05365)  
**MORPH uses:** The Markovian RSA test-time compute scheme: N parallel traces generated
simultaneously, then recursively aggregated; each reasoning chunk operates on a fixed-size
context window (Markovian: only the tail of the previous chunk is carried forward), enabling
unbounded reasoning with constant KV memory. MORPH's outer loop is designed to support RSA
harness deployment after RL training, currently deferred.

---



## 13. TUL — Thought Unpack Loop (latent emission & hierarchy)

TUL thinks once per span. The current TUL is **LXTUL**: one slot of 4 cells per
punctuation-bounded span; only the slots loop the shared Parcae core; after each pass a
router picks one cell and all 4 restart from it; the winner alone is written into the
slot's prefix positions, which later spans' tokens read in the coda. An output-only
pointer head and a DITTO training phase complete the recipe (`morph/configs/lxtul_pointer.yaml`
then `lxtul_pointer_ditto.yaml`; decision record
[2026-10-07 winner note](../.agents/notes/implemented/architecture/2026-10-07-lxtul-pointer-ditto-winner.md)).
`base.yaml` still ships the older paid loop, which is history. The v0.1 spec is
[.agents/specs/tul-spec.md](../.agents/specs/tul-spec.md). A minimal Parcae-based LXTUL
testbed is archived in
[references/looping-depth/parcae/lxtul-testbed/](references/looping-depth/parcae/lxtul-testbed/README.md).
Local copies of every source below live in `references/tul-latent-emission/`; the
per-paper reading notes (31 papers, one templated note each) are in
`ignore/Ai-notes/08-16-2026/prior-art/`. Entries say what TUL takes and, where a paper
argues AGAINST something TUL does, say that too. The first six entries are the pieces of
the 2026-10-07 recipe.

### DITTO — Learning to Break the Loop

**Title:** Learning to Break the Loop: Analyzing and Mitigating Repetitions for Neural Text Generation  
**Authors:** Jin Xu, Xiaojiang Liu, Jianhao Yan, Deng Cai, Huayang Li, Jian Li  
**Year:** 2022 (NeurIPS 2022)  
**arXiv:** [2206.02369](https://arxiv.org/abs/2206.02369)  
**Local:** [references/tul-latent-emission/ditto/ditto.md](references/tul-latent-emission/ditto/ditto.md) (+ PDF)  
**What it is:** a language model's repetition is self-reinforcing: once a sentence repeats,
each copy makes the next more likely. DITTO trains on pseudo-repeated data (a sentence
repeated to fill the context) with Eq. 1, `-log(1 - |p_n - lambda * sg(p_{n-1})|)` on each
token of copy n, lambda 0.5 on Wikitext-103, mixed equally with MLE in a 10k-step fine-tune.
Table 1, greedy: rep-4 44.20 % -> 22.00 % with PPL 25.68 -> 24.33.  
**MORPH uses:** the 1000-step DITTO phase of the TUL recipe
(`morph/model/tul_ditto.py`, `tul_layout.pack_ditto_row`, `lxtul_pointer_ditto.yaml`):
3 of 6 rows per batch are pseudo-repetition rows, lambda 0.5, on the pointer-mixed
probability. Measured: sampled seq_rep_4 0.291 -> 0.140 against its control phase, at
+0.071 nats of trainer val
([filing](../lab/experiments/mixed/2026-10-07-lxtul-pointer-ditto.md)).

### Pointer Sentinel Mixture Models

**Title:** Pointer Sentinel Mixture Models  
**Authors:** Stephen Merity, Caiming Xiong, James Bradbury, Richard Socher (MetaMind / Salesforce)  
**Year:** 2016 (arXiv; the venue is commonly given as ICLR 2017, not confirmed from the paper or arXiv metadata)  
**arXiv:** [1609.07843](https://arxiv.org/abs/1609.07843)  
**Local:** [references/tul-latent-emission/pointer-sentinel/pointer-sentinel.md](references/tul-latent-emission/pointer-sentinel/pointer-sentinel.md) (+ PDF)  
**What it is:** a language model mixes its vocabulary softmax with a pointer over recent
tokens, `p = g p_vocab + (1 - g) p_ptr` (Eq. 6). A learned sentinel vector is appended to
the pointer's scores (Eq. 7), so the gate g is the attention mass the sentinel takes and the
pointer and the vocabulary compete in one normalization.  
**MORPH uses:** the pointer head's learned **null key** is this sentinel: a head's abstain
mass goes back to the model's distribution, so the mixture sums to exactly 1
(`morph/model/tul_pointer.py`, `mix_target`). On the Parcae testbed this normalisation
cut the like-for-like gap from +0.098 to +0.045.

### Get To The Point — pointer-generator networks and coverage

**Title:** Get To The Point: Summarization with Pointer-Generator Networks  
**Authors:** Abigail See, Peter J. Liu, Christopher D. Manning  
**Year:** 2017 (ACL 2017)  
**arXiv:** [1704.04368](https://arxiv.org/abs/1704.04368)  
**Local:** [references/tul-latent-emission/pointer-generator/pointer-generator.md](references/tul-latent-emission/pointer-generator/pointer-generator.md) (+ PDF)  
**What it is:** a generator / copy mixture, `P(w) = p_gen P_vocab(w) + (1 - p_gen) sum_{i: w_i = w} a_i`
(Eq. 9), plus coverage: `c^t = sum_{t' < t} a^{t'}` (Eq. 10) and the loss term
`lambda sum_i min(a_i^t, c_i^t)` (Eq. 13), lambda 1, added in a short final phase.  
**MORPH uses:** the pointer-generator mixture is the shape of the LXTUL pointer head
(`tul.pointer_heads`). Coverage (`tul.pointer_coverage_lambda`) was built and **measured
negative**: sampled repetition rose 29 % (0.291 -> 0.374). Coverage counts attention per
source position; an LM's loop copies from fresh positions, which coverage cannot see
([filing](../lab/experiments/failures/2026-10-07-lxtul-pointer-coverage.md)). It stays in
the tree, default off.

### Pointer Networks

**Title:** Pointer Networks  
**Authors:** Oriol Vinyals, Meire Fortunato, Navdeep Jaitly  
**Year:** 2015 (NIPS 2015)  
**arXiv:** [1506.03134](https://arxiv.org/abs/1506.03134)  
**Local:** [references/tul-latent-emission/pointer-networks/pointer-networks.md](references/tul-latent-emission/pointer-networks/pointer-networks.md) (+ PDF)  
**What it is:** attention used as the OUTPUT distribution: `softmax(u^i)` over input
positions (Eq. 3 and §2.3) selects an input element instead of a vocabulary word.  
**MORPH uses:** the origin of the copy head's mechanism: each pointer head reads its
attention over earlier tokens as a distribution over the token that followed each of them.

### Multiple Choice Learning

**Title:** Multiple Choice Learning: Learning to Produce Multiple Structured Outputs  
**Authors:** Abner Guzman-Rivera, Dhruv Batra, Pushmeet Kohli  
**Year:** 2012 (NIPS 2012)  
**URL:** [papers.nips.cc](https://papers.nips.cc/paper_files/paper/2012/hash/cfbce4c1d7c425baf21d6b6f2babe6be-Abstract.html)  
**Local:** [references/tul-latent-emission/mcl/mcl.md](references/tul-latent-emission/mcl/mcl.md) (+ PDF)  
**What it is:** train M predictors with the oracle set loss `min_m l(y, y_hat_m)` (Eq. 4):
only the best hypothesis of each example is trained.  
**MORPH uses:** the winner-take-all idea behind LXTUL's exit loss: of the 4 final cells,
the one nearest the next span's EMA-prelude latent is the target's owner. The relaxed form
below is the one in the code.

### Relaxed winner-take-all (multiple hypotheses)

**Title:** Learning in an Uncertain World: Representing Ambiguity Through Multiple Hypotheses  
**Authors:** Christian Rupprecht, Iro Laina, Robert DiPietro, Maximilian Baust, Federico Tombari, Nassir Navab, Gregory D. Hager  
**Year:** 2017 (ICCV 2017)  
**arXiv:** [1612.00197](https://arxiv.org/abs/1612.00197)  
**Local:** [references/tul-latent-emission/relaxed-wta/relaxed-wta.md](references/tul-latent-emission/relaxed-wta/relaxed-wta.md) (+ PDF)  
**What it is:** the hard WTA loss (Eq. 11) relaxed so the winner gets weight 1 - eps and
every other hypothesis eps / (M - 1) (Eq. 12), eps 0.05, so no hypothesis drifts off and dies.  
**MORPH uses:** LXTUL's exit loss is this relaxed WTA, eps 0.05 (`lsel_exit_loss`,
`morph/model/tul_fan_route.py`; `tul.fan_lsel_eps`). In the recipe the latent head reads
the cells detached, so the loss trains the head's ranking and sends no latent gradient into
the loop.

### Byte Latent Transformer (BLT)

**Title:** Byte Latent Transformer: Patches Scale Better Than Tokens  
**Authors:** Pagnoni, Pasunuru, Rodriguez, Nguyen, Muller, Li, Zhou, Yu, Weston, Zettlemoyer, Ghosh, Lewis, Holtzman, Iyer (Meta FAIR)  
**Year:** 2024  
**arXiv:** [2412.09871](https://arxiv.org/abs/2412.09871)  
**TUL uses:** the local-encoder / global-latent / local-decoder shape. Eq. 5–7: patch
queries initialised by mean-pooling the patch's byte embeddings, cross-attention over the
patch's bytes — TUL's slot input is the mean-pooled span and the prelude's own attention
over the span is that pooling. Eq. 9: the local decoder is seeded by the local ENCODER's
byte states (`D_0 = h_lE`) — TUL's coda input for token positions is the prelude state.
Table 7: patch vector at all decoder layers 0.846 BPB vs first-layer 0.861 vs none 0.866;
Table 9: 1 encoder + 9 decoder layers beat 5+5 — capacity belongs on the decode side.
§4: rule-based patching is "a very close competitor" to learned entropy patching; fixed
stride is worst.

### MegaByte

**Title:** MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers  
**Authors:** Yu, Simig, Flaherty, Aghajanyan, Zettlemoyer, Lewis (Meta AI)  
**Year:** 2023  
**arXiv:** [2305.07185](https://arxiv.org/abs/2305.07185)  
**TUL uses:** the global-over-patches / small-AR-local-per-token split and the fact that
the global output has no loss of its own. Table 7: removing the local AR model (one-shot
patch emission) 0.687 → 1.263 bpb — the datum behind "never decode a span blind". Eq. 4's
per-offset slices of the global vector are NOT used (weakest injection; see Block
Transformer / Hourglass). MegaByte's local `p = 0` position, which emits the first byte of
the patch from the global state, is TUL's slot label.

### H-Net

[Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](https://arxiv.org/abs/2507.07955)
by Sukjun Hwang, Brandon Wang and Albert Gu, 2025.

In [sections 2.2 to 2.4](https://arxiv.org/html/2507.07955v1), the
router uses the current and previous encoded inputs. Only selected
positions enter the next level. A smoothed representation conditions the
lower level until the next selection. The output remains autoregressive.
The original model uses a ratio loss to control compression.

[Cartesia I](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1)
describes two nested stages with average compression targets of four
and two. Figures 10 and 11 show that familiar terms can take fewer
chunks when they recur. The authors report that the old policy waited
until the next chunk had begun. They do not specify the new router.
[Cartesia II, Table 2](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2)
compares policies in one architecture at matched compression. Learning
the boundaries jointly gave lower validation bits per byte than importing
boundaries from another H-Net. Both beat the entropy proxy. These are
pretraining results. They do not measure TUL generation latency.

[Dynamic Large Concept Models, section 8.1](https://arxiv.org/html/2512.24617v1)
reports a token-level learned router that drifted from roughly fourfold
compression to 1.9-fold. Count realized decisions and forced choices.
A target average alone cannot establish equal work.

For [TUL](tul-policy-2026-12-16.md), the low-cost decoder can change its
condition while the cyclic loop keeps its existing history. This tests
timing. A nested policy would also choose which events form the sequence
processed by the next level. A decision made after token t may first affect
the prediction of token t+1. Check this in the parallel and cached paths.

### Block Transformer

**Title:** Block Transformer: Global-to-Local Language Modeling for Fast Inference  
**Authors:** Ho, Bae, Kim, Ainslie, Lee, Yun, Ye, Kim (KAIST / Google DeepMind)  
**Year:** 2024  
**arXiv:** [2406.02657](https://arxiv.org/abs/2406.02657)  
**TUL uses:** the only BPE-level ablation of global→local injection. Fig 3f: prefix
positions the token decoder can refine (length 2–6) > single prefix > summation ≫
per-layer cross-attention to KV states (−0.18 nats). This is why TUL exposes the slot
state as an attended position rather than a cross-attention branch. Loss is log-linear in
block length (85M: vanilla 2.47, L_B=1/2/4/8 = 2.52/2.65/2.79/2.90); first token of a
block is the hardest position; §4.2 block-level MSE/contrastive losses on the latent HURT
(so TUL's slot-set warm-up is an arm, default off). Needs 2–3× params to match vanilla
PPL, buys 10–20× decode throughput — the honest expectation at 5090 scale.

### Dynamic Token Pooling

**Title:** Efficient Transformers with Dynamic Token Pooling  
**Authors:** Nawrot, Chorowski, Łańcucki, Ponti  
**Year:** 2022  
**arXiv:** [2211.09761](https://arxiv.org/abs/2211.09761)  
**TUL uses:** boundary-rule evidence (character-level): whitespace 1.133 BPC ≈ unigram
1.134 > Gumbel-learned 1.136 (unstable) > entropy 1.138 > vanilla 1.143 > fixed SF2/3/4
1.149/1.155/1.166 (Table 2). Deterministic content-aligned boundaries win; mean-pool >
take-last; boundary placed after the delimiter — all three are TUL's choices.

### Hourglass

**Title:** Hierarchical Transformers Are More Efficient Language Models  
**Authors:** Nawrot, Tworkowski, Tyrolski, Kaiser, Wu, Szegedy, Michalewski  
**Year:** 2021  
**arXiv:** [2110.13711](https://arxiv.org/abs/2110.13711)  
**TUL uses:** the causal-shift argument and Table 6 (1.128 vs 1.460 BPC without a
full-resolution layer after upsampling): position j cannot see positions < j of its own
group from the summary alone — the theory statement of why one-vector-per-span emission
needs a token path. Attention upsampling 1.132 > repeat 1.148 > per-offset linear 1.163.

### Patch-Level Training

**Title:** Patch-Level Training for Large Language Models  
**Authors:** Shao, Meng, Zhou (WeChat AI)  
**Year:** 2024  
**arXiv:** [2407.12665](https://arxiv.org/abs/2407.12665)  
**TUL uses:** the equivalence with MORPH's TST — mean-pooled input bag of K tokens, one
softmax scored on all K next tokens, hard switch to token level; K=2–4 best, K=8 −0.03,
K=16 −0.05 nats; λ optimum ≈ 1/4–3/8 (MORPH's 0.3). Justifies switching TUL on at the
TST boundary and mean-pooling the slot input.

### DeepSeek-V3 (Multi-Token Prediction module only)

**Title:** DeepSeek-V3 Technical Report  
**Authors:** DeepSeek-AI  
**Year:** 2024  
**arXiv:** [2412.19437](https://arxiv.org/abs/2412.19437)  
**TUL uses:** §2.2 as the shipped counter-example to blind multi-token heads: depth k
takes `[RMSNorm(h_{k-1}); RMSNorm(Emb(t_{i+k}))]` — the true previous token is fed back
per depth; helps already at 2.4B active. TUL's coda is token-fed by construction.

### Multi-token prediction (Gloeckle et al.) — see §9 (MTP, removed)

**TUL note:** the blind-heads variant helps only ≥3B (Table S7: worse at 0.3B/0.6B, even at 1.3B) and hurts once next-token circuits form. Cited here as the reason TUL does not decode blind; the entry stays in §9. The literature is pretty mixed on whether blind heads or not are best. The risk is that all the previous computation is just noise and the small stack of layers just learn to fit while ignoring it.

Based on the literature this seems to get worse the more layers there are in the coda.

### Future Lens

**Title:** Future Lens: Anticipating Subsequent Tokens from a Single Hidden State  
**Authors:** Pal, Sun, Yuan, Wallace, Bau (Northeastern)  
**Year:** 2023  
**arXiv:** [2311.04897](https://arxiv.org/abs/2311.04897)  
**TUL uses:** the instrument for "does the slot carry the plan" (linear/soft-prompt
readout on a hidden state, always reported against `teacher_acc` and a bigram floor). Table 2: blind linear probes 0.292/0.190/0.158 at t+2/3/4 (bigram 0.201); the learned-prompt reader 0.484/0.437/0.469 is TOKEN-FED (Eq. 9/11) — evidence for the fed-back decoder, not for blind decode. Fig 4 (read from the PDF): linear t+2 peaks late in the stack; the mid-stack peak belongs to the token-fed reader. 

Used as a probe to confirm behaviors during initial testing.

### ACT — Adaptive Computation Time

**Title:** Adaptive Computation Time for Recurrent Neural Networks  
**Authors:** Alex Graves (DeepMind)  
**Year:** 2016  
**arXiv:** [1603.08983](https://arxiv.org/abs/1603.08983)  
**Local:** [references/tul-latent-emission/act/act.md](references/tul-latent-emission/act/act.md)  
**TUL uses:** The canonical per-token halting / ponder-depth method. TUL's claim is the
opposite grain: depth that buys a deeper thought should be allocated per **span**, not
varied per token inside the span.

### PonderNet

**Title:** PonderNet: Learning to Ponder  
**Authors:** Andrea Banino, Jan Balaguer, Charles Blundell (DeepMind)  
**Year:** 2021  
**arXiv:** [2107.05407](https://arxiv.org/abs/2107.05407)  
**Local:** [references/tul-latent-emission/pondernet/pondernet.md](references/tul-latent-emission/pondernet/pondernet.md)  
**TUL uses:** Probabilistic successor to ACT for adaptive compute. Same contrast: TUL
loops per slot/span; PonderNet (and ACT) still decide how long to think **per token**.

### J-lens / J-space (Anthropic)

**Title:** Verbalizable Representations Form a Global Workspace in Language Models  
**Authors:** Wes Gurnee, Nicholas Sofroniew, et al.; Jack Lindsey (Anthropic)  
**Year:** 2026  
**Writeup:** [transformer-circuits.pub/2026/workspace](https://transformer-circuits.pub/2026/workspace/index.html)  
**Summary:** [anthropic.com/research/global-workspace](https://www.anthropic.com/research/global-workspace)  
**arXiv:** [2607.15495](https://arxiv.org/abs/2607.15495)  
**Local:** [references/tul-latent-emission/j-space/j-space.md](references/tul-latent-emission/j-space/j-space.md)  
**TUL uses:** Jacobian lens (J-lens) reads mid-depth **J-space** — concepts poised for
future verbal report, not only next-token logits. Aligns with Future Lens: middle layers
hold whole semantic thoughts (ST) that stay available across a span while late layers
decode the surface token.

### Blockwise Parallel Decoding

**Title:** Blockwise Parallel Decoding for Deep Autoregressive Models  
**Authors:** Stern, Shazeer, Uszkoreit (Google)  
**Year:** 2018  
**arXiv:** [1811.03115](https://arxiv.org/abs/1811.03115)  
**TUL uses:** the origin of predict-verify-accept from one state; a frozen trunk saturates
at ~1.8 accepted tokens/step for any k, fine-tuning + distillation gives 4.95 (Table 1).
Cited for the ceiling of a blind reader on a next-token-trained state.

### Medusa

**Title:** Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads  
**Authors:** Cai, Li, Geng, Peng, Lee, Chen, Dao  
**Year:** 2024  
**arXiv:** [2401.10774](https://arxiv.org/abs/2401.10774)  
**TUL uses:** nothing directly; cited so nobody anchors on it — the paper has no per-offset
head-accuracy table (only a blog figure). Speculative verification of span drafts is a
deferred emission-path idea, orthogonal to TUL's claims.

### Coconut

**Title:** Training Large Language Models to Reason in a Continuous Latent Space  
**Authors:** Hao, Sukhbaatar, Su, Li, Hu, Weston, Tian (Meta FAIR)  
**Year:** 2024  
**arXiv:** [2412.06769](https://arxiv.org/abs/2412.06769)  
**Local:** [references/tul-latent-emission/coconut/coconut.md](references/tul-latent-emission/coconut/coconut.md)  
**TUL uses:** the latent as an ATTENDED POSITION (thoughts enter as previous positions in
the sequence and later tokens read them through the KV cache) — TUL's slots are positions
for the same reason; loss masked on latent thoughts. Also the warning: without the
language curriculum a slot with only downstream token loss learns nothing (14.4 vs No-CoT
16.5 GSM8k).

### Quiet-STaR

**Title:** Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking  
**Authors:** Zelikman, Harik, Shao, Jayasiri, Haber, Goodman  
**Year:** 2024  
**arXiv:** [2403.09629](https://arxiv.org/abs/2403.09629)  
**Local:** [references/tul-latent-emission/quiet-star/quiet-star.md](references/tul-latent-emission/quiet-star/quiet-star.md)  
**TUL uses:** think-before-speak on ordinary text — rationales inserted before tokens to
improve future-token prediction (not QA-only CoT). Provenance for amortizing thought
over upcoming content; TUL's slots play that role as punctuation-bounded span plans
rather than per-token verbalized rationales.

### AGCLR

**Title:** Why Limit the Residual Stream to Layers and Not Tokens? Persistent Memory for
Continuous Latent Reasoning  
**Authors:** Farhan, Chaudhary  
**Year:** 2026  
**arXiv:** [2606.07720](https://arxiv.org/abs/2606.07720)  
**Local:** [references/tul-latent-emission/agclr/agclr.md](references/tul-latent-emission/agclr/agclr.md)    
**TUL uses:** Adaptive Gated Continuous Latent Reasoning — three learned gates (read /
forget / write) on a persistent concept stream over Coconut-style latent passes. Named
in the compaction-window discipline as the cautionary case where three constants were
mistaken for a mechanism; informs why TUL prefers attended slot positions over an
untargeted gated carry unless an arm proves otherwise.

This was tested on top of TUL direclty to give essentially a decaying tape memory, it doesn't beat just keeping the hidden states from the loop in the sequence. So it doesnt justify the machinery for an already finnicky portion of the model. I think there is some kind of tape system that can beat the naive approach. I think likely though it is just something like, 'at compaction keep all the hidden states and put them at the top of the sequence.' Likely it has some issues with attention sinking. 

## **TODO: attention sinking mitigation ablations**



### CODI / CCoT (latent chain-of-thought)

**Titles:** CODI: Compressing Chain-of-Thought into Continuous Space via Self-Distillation
(Shen et al., 2025, [2502.21074](https://arxiv.org/abs/2502.21074)); Compressed Chain of
Thought (Cheng, Van Durme, 2024, [2412.13171](https://arxiv.org/abs/2412.13171))  
**TUL uses:** the finding that an untargeted latent step needs an intermediate target
(CODI without distillation 24.5 vs 43.7); CCoT: gold hidden states at punctuation
positions (5–10% of a chain) decode the chain losslessly, and feeding the LAST-layer
state back as the next input ≈ no thoughts (use a middle layer). Both inform TUL's
warm-up arms and the choice not to feed `h_i` back as an input.

### Reasoning with Latent Thoughts (looped transformers)

**Title:** Reasoning with Latent Thoughts: On the Power of Looped Transformers  
**Authors:** Saunshi, Dikkala, Li, Kumar, Reddi (Google)  
**Year:** 2025  
**arXiv:** [2502.17416](https://arxiv.org/abs/2502.17416)  
**TUL uses:** depth via looping beats params for reasoning at equal FLOPs ((12×2) 34.3 vs
(24×1) 29.3 math) with worse PPL; middle-loop (prelude/coda around the loop) is better.
Loops hit every token there; per-idea depth (TUL's C1) is untested.

### Latent Reasoning via Sentence Embedding Prediction

**Title:** Latent Reasoning via Sentence Embedding Prediction  
**Authors:** Hwang et al.  
**Year:** 2025  
**arXiv:** [2505.22202](https://arxiv.org/abs/2505.22202)  
**TUL uses:** the closest match at GPT-2 scale — a slot with no next-token loss trained
only by the CE of the step it must produce; one state reconstructs a 6–11 token step at
98.5–100% exact match through a full AR decoder. Also: the gap to CoT widens with model
size, which they name as the reason to move the objective into pretraining.

### Large Concept Models / SONAR

**Titles:** Large Concept Models: Language Modeling in a Sentence Representation Space
(Meta FAIR, 2024, [2412.08821](https://arxiv.org/abs/2412.08821)); SONAR
([2308.11466](https://arxiv.org/abs/2308.11466))  
**TUL uses:** the counter-example — MSE regression onto a fixed sentence embedding fails
(Table 3/4), the frozen SONAR decoder sees one vector and no context, fidelity collapses
past ~250 chars per unit (hence a hard span cap). Table 7: training the decoder on a
NOISED latent lifted AutoBLEU 79.5 → 88.0 (a control TUL keeps).

### CoCoMix

**Title:** LLM Pretraining with Continuous Concepts  
**Authors:** Tack et al. (Meta)  
**Year:** 2025  
**arXiv:** [2502.08524](https://arxiv.org/abs/2502.08524)  
**TUL uses:** Fig 6(d) as the ablation template — loss-only / mechanism-only / both /
neither; each alone near-null, only the pair gains. TUL's arms A0/A2/A4/A1 are that 2×2.
Fig 6b: regressing onto the concept loses.

### Sentence VAEs and posterior collapse

**Titles:** Generating Sentences from a Continuous Space (Bowman et al., 2015,
[1511.06349](https://arxiv.org/abs/1511.06349)); Lagging Inference Networks and Posterior
Collapse (He et al., 2019, [1901.05534](https://arxiv.org/abs/1901.05534)); Optimus (Li et
al., 2020, [2004.04092](https://arxiv.org/abs/2004.04092)); Fast Decoding with Discrete
Latent Variables (Kaiser et al., 2018, [1803.03382](https://arxiv.org/abs/1803.03382))  
**TUL uses:** the collapse recipe. Bowman Table 2: word dropout moves KL 0.01 → 20.9 nats;
the inputless decoder is 380 vs 119 PPL — TUL's token-state dropout is this tax. He §3.1:
the collapsed optimum is stable from init; Fig 5: measure usage with MI, not the loss —
TUL's `plan_nats` ablation. Optimus Fig 5: z as per-layer attendable memory beats
z-on-the-embedding by 0.5–0.8 nats/word. Kaiser Table 4: score reconstruction from the
TRUE code separately from end-to-end — oracle before predicted.

### Non-autoregressive / diffusion decoding

**Titles:** Non-Autoregressive NMT (Gu et al., 2017, [1711.02281](https://arxiv.org/abs/1711.02281));
LLaDA (Nie et al., 2025, [2502.09992](https://arxiv.org/abs/2502.09992)); Block Diffusion
(Arriola et al., 2025, [2503.09573](https://arxiv.org/abs/2503.09573)); Latent Diffusion for
Language Generation (Lovelace et al., 2023, [2212.09462](https://arxiv.org/abs/2212.09462))  
**TUL uses:** the price of parallel emission inside a unit. NAT: positional-only input ~2
BLEU, +4 with informative per-position input, +5 with AR-teacher distillation. BD3-LM
Table 3: PPL monotone in block size even with full-model diffusion and KV cache to past
blocks (AR 22.83 vs L'=4/8/16 = 28.23/29.83/30.60). LD4LG: a latent with no loss of its
own decoded by a pretrained AR decoder via cross-attention reaches Rouge-L 99.2. TUL
keeps AR emission inside the span; distillation from an AR teacher is a fallback if the
first-token position stays weak.

### Explorative Modeling (XM) (REMOVED)

**Title:** Explorative Modeling  
**Authors:** Gladstone, Ji, Du  
**Year:** 2026  
**arXiv:** [2607.27372](https://arxiv.org/abs/2607.27372)  
**TUL uses:** XM was used for testing to see if the latent could directly be targeted for exploration during pretraining. Since this is still next token prediction, there isn't ambiguity that causes exposure bias while under teacher forcing. Hypothetically a specific curriculum could achieve this sort of pretraining exploration of language on the latent directly. The XM paper shows a method using a vector DB for this taht is just not tractable for real training. 

### SpaceByte

**Title:** SpaceByte: Towards Deleting Tokenization from Large Language Modeling  
**Authors:** Slagle  
**Year:** 2024  
**arXiv:** [2404.14408](https://arxiv.org/abs/2404.14408)  
**TUL uses:** the closest published shape to a slot in one stream: global blocks run
only at the FIRST spacelike byte of a space/punctuation run (+BOS), their output is
truncated and residual-added at that same index, and the windowed local layers read it
through attention (Listing 1). Table 1 (1e19 FLOPs): 1.009 / 0.748 / 0.500 bpb
(PG-19 / arXiv / GitHub) vs SentencePiece 0.989 / 0.768 / 0.508; the fixed-stride
control loses 0.10 bpb on PG-19 — TUL's arm A5. Table 6: the global stack is billed at
1/6–1/8 of the byte rate. Cites ACT and Mixture-of-Depths only as generic layer
skipping — no loop at the boundary positions.

### AU-Net (Autoregressive U-Net)

**Title:** From Bytes to Ideas: Language Modeling with Autoregressive U-Nets  
**Authors:** Videau, Idrissi, Haziza, Wehrstedt, Copet, Teytaud, Lopez-Paz  
**Year:** 2025  
**arXiv:** [2506.14761](https://arxiv.org/abs/2506.14761)  
**TUL uses:** where the depth goes. Stage ≥2 keeps only the vector at each pretoken
boundary (the space BEFORE the word); Table 5: 75 % of layers at the coarse stages beats
50 % and 25 % (67.4 / 66.0 / 65.3 HellaSwag) and the byte stage stays at 3 layers to
1e22 FLOPs — depth in the slot loop, prelude/coda thin. Table 2: AU-Net-2 1B 69.9
HellaSwag at 3e21 vs BPE 70.2 at 4e21; TQA/MMLU lag at small scale. The unpool
(`hierarchical.py up()`) REPEATS the coarse vector over the following segment through
one of 16 per-offset linears and ADDS it to the byte skip stream, then 3 causal byte
layers; Table 4: boundary-only scatter (TUL's prefix route) ties at 2 stages (62.9 vs
63.5) and loses 5.4 at 3 — hence TUL's `bcast` arm, off by default. Sec 2.2: the split
must be "stable to rightward insertion" (= causal). Sec 6: byte-level models need
their own batch/LR scaling laws.

### Hierarchical Autoregressive Transformers (HAT)

**Title:** Hierarchical Autoregressive Transformers: Combining Byte- and Word-Level Processing for Robust, Adaptable Language Models  
**Authors:** Neitemeier, Deiseroth, Eichenberg, Balles  
**Year:** 2025  
**arXiv:** [2501.10322](https://arxiv.org/abs/2501.10322)  
**TUL uses:** the explicit-prefix decoder: the backbone output `p^i` is the FIRST
position of a 3–4 layer causal char decoder over word i+1 (Eq. 4). Table 1
(compute-matched vs 64k BPE at 1B / 3B / 7B): word accuracy 35.5 / 37.8 / 39.0 vs
35.3 / 37.7 / 39.2; LAMBADA +68 % relative at 7B; ARC −1..3. MegaByte's fixed 8-byte
split on the same architecture: −2.7 HellaSwag, −8.4 LAMBADA. Fig 3 is the metric
trap TUL avoids: a bigger char decoder raises byte accuracy but not word accuracy —
size the coda by whole-unit or first-token metrics, keep it ~2 % of params. TUL does
NOT copy its context-blind decoder (sees only `p^i` and the current word).

### STP / punc-STP — see §7 (STP, removed)

**TUL note:** the STP paper (2602.22617) has no boundary, no pretraining and no
decodability claim; punc-STP at `.;!?--\n` and the "next token ~80% decodable from the
boundary state" observation are MORPH's own (§7 notes). TUL carries punc-STP on the SLOT
trajectory as an arm (`tul.stp_lambda`), zero parameters.

### Explorative Modeling (XM) — Gladstone, Ji, Du, arXiv:2607.27372 (2026-07-29)

Defines **generative expressivity** `E`: the number of distinct modes a training OBJECTIVE
lets a prediction keep, independent of parameters and data. Direct regressors have `E = 1`
— "even with unlimited parameters and data, their best possible output (loss minimizer) is
still a single blurred mean of all the modes" — because a single input is coupled
one-to-many to valid targets across the dataset. XM factors the TRAINING LOOP instead of
the generation procedure: explore K candidate matches between generation and data, train on
the closest, which raises `E` to at least K.

**Argues against nothing TUL does at the token head**, and MORPH originally dismissed it on
exactly that ground: MORPH trains AR next-token prediction, whose softmax CE already has
`E > 1`. The paper closes that escape clause itself — "factoring generation does not remove
this generative expressivity limitation entirely, as even highly scalable generative
modeling approaches, such as diffusion and autoregression, can leave modes uncaptured when
single predictions inside their factored procedure face many valid targets at once."

**What TUL tried to take, and what survived.** The reading was that the SLOT STATE is such
a single prediction: its own label is 2.8 % of its span's loss weight, so the rest must
arrive as a SUM of per-reader attention gradients onto one vector, and a point estimate
under conflicting demands lands at the compromise. **Measured and refuted the same day** —
normalised reader alignment is 1.36 to 1.45 where 1.0 is random, flat across the whole
onset, and the slot's own label delivers about HALF the gradient reaching `h_i` rather than
3 % of it (loss weight is not gradient share). See
[../.agents/notes/rejected/architecture/2026-08-24-xm-applies-to-the-plan-not-the-head.md](../.agents/notes/rejected/architecture/2026-08-24-xm-applies-to-the-plan-not-the-head.md)
and [experiments/failures/2026-08-24-tul-reader-gradient-conflict.md](../lab/experiments/failures/2026-08-24-tul-reader-gradient-conflict.md).

What is NOT refuted is the across-dataset form: the same slot state serving different
continuations in different EXAMPLES. Teacher forcing hides it from any single-batch probe,
so testing it is a data-construction problem. XM's own escape-clause sentence still applies
to that case and to nothing else here.

---



## Quick Reference Table


| #   | Technique                              | Paper                                     | arXiv                                                                                                                                          |
| --- | -------------------------------------- | ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Parcae Loop                            | Prairie et al. (UCSD+Together, 2026)      | [2604.12946](https://arxiv.org/abs/2604.12946)                                                                                                 |
| 2   | Block-ELL Format (superseded)          | NVIDIA cuSPARSE (2021+)                   | [developer.nvidia.com](https://developer.nvidia.com/blog/accelerating-matrix-multiplication-with-block-sparse-format-and-nvidia-tensor-cores/) |
| 2a  | MegaBlocks / STK                       | Gale et al. (Stanford, 2022)              | [2211.15841](https://arxiv.org/abs/2211.15841)                                                                                                 |
| 3   | CMS Topology                           | Original work — MORPH project             | —                                                                                                                                              |
| 4   | GLA Retention                          | Yang et al. (2023 / ICML 2024)            | [2312.06635](https://arxiv.org/abs/2312.06635)                                                                                                 |
| 4b  | RAVEN (planned on GLA)                    | Afzal, Bick, Xing, Cevher, Gu (2026)                | [goombalab/raven PDF](https://github.com/goombalab/raven/blob/main/raven.pdf)                                                                  |
| 4c  | Fast Weight Attention                     | Zhang et al. (ByteDance/Princeton/Tsinghua, 2026)   | [2608.27763](https://arxiv.org/abs/2608.27763)                                                                                                 |
| 4a  | Neural Memory (Titans) (removed)       | Behrouz, Zhong, Mirrokni (Google, 2025)   | [2501.00663](https://arxiv.org/abs/2501.00663)                                                                                                 |
| 5   | CCA                                    | Figliolia et al. (Zyphra, 2025)           | [2510.04476](https://arxiv.org/abs/2510.04476)                                                                                                 |
| 6   | CSA / HCA                              | DeepSeek-AI (2026)                        | [HF PDF](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf)                                                         |
| 7   | STP (removed)                          | Huang, LeCun, Balestriero (2026)          | [2602.22617](https://arxiv.org/abs/2602.22617)                                                                                                 |
| 8   | LeJEPA (removed)                       | Balestriero, LeCun (2025)                 | [2511.08544](https://arxiv.org/abs/2511.08544)                                                                                                 |
| 9   | SIGReg (removed)                       | Balestriero, LeCun (2025)                 | [2511.08544](https://arxiv.org/abs/2511.08544)                                                                                                 |
| 10  | Lorentz Embeddings                     | Nickel, Kiela (ICML 2018)                 | [1806.03417](https://arxiv.org/abs/1806.03417)                                                                                                 |
| 11  | Hybrid Embeddings                      | Gu, Sala, Gunel, Ré (ICLR 2019)           | [OpenReview](https://openreview.net/forum?id=HJxeWnCcF7)                                                                                       |
| 12  | CoPE (Clipped RoPE)                    | Li, Ren, Yuille, Wang (2026)              | [2602.05258](https://arxiv.org/abs/2602.05258)                                                                                                 |
| 13  | XSA                                    | Zhai (Apple, 2026)                        | [2603.09078](https://arxiv.org/abs/2603.09078)                                                                                                 |
| 14  | Residual Attention                     | Kimi Team (Moonshot AI, 2026)             | [2603.15031](https://arxiv.org/abs/2603.15031)                                                                                                 |
| 15  | SwiGLU                                 | Shazeer (Google, 2020)                    | [2002.05202](https://arxiv.org/abs/2002.05202)                                                                                                 |
| 16  | MTP (deffered, requires greater scale) | Gloeckle et al. (Meta, 2024)              | [2404.19737](https://arxiv.org/abs/2404.19737)                                                                                                 |
| 17  | STE Ternary (BitNet b1.58)             | Ma et al. (Microsoft, 2024)               | [2402.17764](https://arxiv.org/abs/2402.17764)                                                                                                 |
| 18  | ReMoE                                  | Wang, Zhu, Chen (Tsinghua, 2025)          | [2412.14711](https://arxiv.org/abs/2412.14711)                                                                                                 |
| 19  | PEER                                   | Lample et al. (FAIR, 2019)                | [1907.05242](https://arxiv.org/abs/1907.05242)                                                                                                 |
| 20  | mHC                                    | DeepSeek-AI (2025)                        | [2512.24880](https://arxiv.org/abs/2512.24880)                                                                                                 |
| 20a | JPmHC (Cayley HC)                      | Sengupta, Wang, Brunswic (JPMorgan, 2026) | [2602.18308](https://arxiv.org/abs/2602.18308)                                                                                                 |
| 20b | Hyper-Connections                      | Zhu et al. / ByteDance (2024)             | [2409.19606](https://arxiv.org/abs/2409.19606)                                                                                                 |
| 21  | Zyphra RSA (planned)                   | Washbourne et al. (Zyphra, 2026)          | [2605.05365](https://arxiv.org/abs/2605.05365)                                                                                                 |
| 22  | StarCoder2 Tokenizer                   | Lozhkov et al. (BigCode, 2024)            | [2402.19173](https://arxiv.org/abs/2402.19173)                                                                                                 |
| 23  | Nested Learning (removed)              | Behrouz et al. (NeurIPS 2025)             | [2512.24695](https://arxiv.org/abs/2512.24695)                                                                                                 |
| 24  | Poisson Depth Sampling                 | Prairie et al. (Parcae, 2026)             | [2604.12946](https://arxiv.org/abs/2604.12946)                                                                                                 |
| 25  | Attention Sinks (planned)              | Xiao et al. (MIT/Meta, 2023)              | [2309.17453](https://arxiv.org/abs/2309.17453)                                                                                                 |
| 26  | Value Shift                            | Figliolia et al. (Zyphra, 2025)           | [2510.04476](https://arxiv.org/abs/2510.04476)                                                                                                 |
| 27  | LLM-JEPA (removed)                     | Huang, LeCun, Balestriero (2025)          | [2509.14252](https://arxiv.org/abs/2509.14252)                                                                                                 |
| 28  | Lottery Ticket Hypothesis              | Frankle, Carbin (MIT, 2019)               | [1803.03635](https://arxiv.org/abs/1803.03635)                                                                                                 |
| 29  | AdEMAMix Optimizer                     | Pagliardini et al. (EPFL/Apple, 2024)     | [2409.03137](https://arxiv.org/abs/2409.03137)                                                                                                 |
| 30  | Token Superposition Training (TST)     | Peng, Gigant, Quesnelle (Nous, 2026)      | [2605.06546](https://arxiv.org/abs/2605.06546)                                                                                                 |
| 31  | Semantic Step Prediction (removed)     | Yuan (2026)                               | [2604.18464](https://arxiv.org/abs/2604.18464)                                                                                                 |
| 32  | BLT (TUL)                              | Pagnoni et al. (Meta FAIR, 2024)          | [2412.09871](https://arxiv.org/abs/2412.09871)                                                                                                 |
| 33  | MegaByte (TUL)                         | Yu et al. (Meta AI, 2023)                 | [2305.07185](https://arxiv.org/abs/2305.07185)                                                                                                 |
| 34  | H-Net (TUL)                            | Hwang et al. (CMU/Cartesia, 2025)         | [2507.07955](https://arxiv.org/abs/2507.07955)                                                                                                 |
| 35  | Block Transformer (TUL)                | Ho et al. (KAIST/GDM, 2024)               | [2406.02657](https://arxiv.org/abs/2406.02657)                                                                                                 |
| 36  | Dynamic Token Pooling (TUL)            | Nawrot et al. (2022)                      | [2211.09761](https://arxiv.org/abs/2211.09761)                                                                                                 |
| 37  | Hourglass (TUL)                        | Nawrot et al. (2021)                      | [2110.13711](https://arxiv.org/abs/2110.13711)                                                                                                 |
| 38  | Patch-Level Training (TUL)             | Shao, Meng, Zhou (2024)                   | [2407.12665](https://arxiv.org/abs/2407.12665)                                                                                                 |
| 39  | DeepSeek-V3 MTP module (TUL)           | DeepSeek-AI (2024)                        | [2412.19437](https://arxiv.org/abs/2412.19437)                                                                                                 |
| 40  | Future Lens (TUL)                      | Pal et al. (Northeastern, 2023)           | [2311.04897](https://arxiv.org/abs/2311.04897)                                                                                                 |
| 41  | Blockwise Parallel Decoding (TUL)      | Stern, Shazeer, Uszkoreit (2018)          | [1811.03115](https://arxiv.org/abs/1811.03115)                                                                                                 |
| 42  | Medusa (TUL, cited only)               | Cai et al. (2024)                         | [2401.10774](https://arxiv.org/abs/2401.10774)                                                                                                 |
| 43  | Coconut (TUL)                          | Hao et al. (Meta FAIR, 2024)              | [2412.06769](https://arxiv.org/abs/2412.06769)                                                                                                 |
| 44  | CODI (TUL)                             | Shen et al. (2025)                        | [2502.21074](https://arxiv.org/abs/2502.21074)                                                                                                 |
| 45  | CCoT (TUL)                             | Cheng, Van Durme (2024)                   | [2412.13171](https://arxiv.org/abs/2412.13171)                                                                                                 |
| 46  | Looped Transformers (TUL)              | Saunshi et al. (Google, 2025)             | [2502.17416](https://arxiv.org/abs/2502.17416)                                                                                                 |
| 47  | Sentence Embedding Prediction (TUL)    | Hwang et al. (2025)                       | [2505.22202](https://arxiv.org/abs/2505.22202)                                                                                                 |
| 48  | Large Concept Models (TUL, counter)    | Meta FAIR (2024)                          | [2412.08821](https://arxiv.org/abs/2412.08821)                                                                                                 |
| 48a | SONAR (TUL, supporting)                | Duquenne et al. (Meta, 2023)              | [2308.11466](https://arxiv.org/abs/2308.11466)                                                                                                 |
| 49  | CoCoMix (TUL)                          | Tack et al. (Meta, 2025)                  | [2502.08524](https://arxiv.org/abs/2502.08524)                                                                                                 |
| 50  | Sentence VAE (TUL)                     | Bowman et al. (2015)                      | [1511.06349](https://arxiv.org/abs/1511.06349)                                                                                                 |
| 51  | Lagging Inference / collapse (TUL)     | He et al. (2019)                          | [1901.05534](https://arxiv.org/abs/1901.05534)                                                                                                 |
| 52  | Optimus (TUL)                          | Li et al. (Microsoft, 2020)               | [2004.04092](https://arxiv.org/abs/2004.04092)                                                                                                 |
| 53  | Latent Transformer / discrete codes (TUL) | Kaiser et al. (Google, 2018)           | [1803.03382](https://arxiv.org/abs/1803.03382)                                                                                                 |
| 54  | Non-Autoregressive NMT (TUL)           | Gu et al. (2017)                          | [1711.02281](https://arxiv.org/abs/1711.02281)                                                                                                 |
| 55  | LLaDA (TUL)                            | Nie et al. (2025)                         | [2502.09992](https://arxiv.org/abs/2502.09992)                                                                                                 |
| 56  | Block Diffusion / BD3-LM (TUL)         | Arriola et al. (2025)                     | [2503.09573](https://arxiv.org/abs/2503.09573)                                                                                                 |
| 57  | Latent Diffusion for Language (TUL)    | Lovelace et al. (2023)                    | [2212.09462](https://arxiv.org/abs/2212.09462)                                                                                                 |
| 58  | Explorative Modeling (TUL)             | Gladstone, Ji, Du (2026)                  | [2607.27372](https://arxiv.org/abs/2607.27372)                                                                                                 |
| 59  | SpaceByte (TUL)                        | Slagle (2024)                             | [2404.14408](https://arxiv.org/abs/2404.14408)                                                                                                 |
| 60  | AU-Net (TUL)                           | Videau et al. (Meta FAIR, 2025)           | [2506.14761](https://arxiv.org/abs/2506.14761)                                                                                                 |
| 61  | Hierarchical AT (TUL)                  | Neitemeier et al. (Aleph Alpha, 2025)     | [2501.10322](https://arxiv.org/abs/2501.10322)                                                                                                 |
| 62  | Gradient Starvation (TUL, diagnostic)  | Pezeshki et al. (NeurIPS 2021)            | [2011.09468](https://arxiv.org/abs/2011.09468)                                                                                                 |
| 63  | PCGrad (TUL, diagnostic)               | Yu et al. (NeurIPS 2020)                  | [2001.06782](https://arxiv.org/abs/2001.06782)                                                                                                 |
| 64  | CAGrad (TUL, diagnostic)               | Liu et al. (NeurIPS 2021)                 | [2110.14048](https://arxiv.org/abs/2110.14048)                                                                                                 |
| 65  | Auxiliary loss gating (TUL, diagnostic)| Du et al. (2018)                          | [1812.02224](https://arxiv.org/abs/1812.02224)                                                                                                 |
| 66  | InfoPro / local supervision (TUL)      | Wang et al. (ICLR 2021)                   | [2101.10832](https://arxiv.org/abs/2101.10832)                                                                                                 |
| 67  | Unitary scalarization (TUL, counter)   | Kurin et al. (NeurIPS 2022)               | [2201.04122](https://arxiv.org/abs/2201.04122)                                                                                                 |
| 68  | MUX multiplexed latent tokens (TUL/GL) | Suleymanzade et al. (2026)                | [2607.18264](https://arxiv.org/abs/2607.18264)                                                                                                 |
| 69  | Gated Recurrent Transformers (loop)    | Hegazy, Alanwar, Elhoushi (2026)          | [2608.15062](https://arxiv.org/abs/2608.15062)                                                                                                 |
| 70  | DITTO repetition loss (TUL)            | Xu et al. (NeurIPS 2022)                  | [2206.02369](https://arxiv.org/abs/2206.02369)                                                                                                 |
| 71  | Pointer Sentinel (TUL, null key)       | Merity et al. (2016)                      | [1609.07843](https://arxiv.org/abs/1609.07843)                                                                                                 |
| 72  | Pointer-generator + coverage (TUL)     | See, Liu, Manning (ACL 2017)              | [1704.04368](https://arxiv.org/abs/1704.04368)                                                                                                 |
| 73  | Pointer Networks (TUL)                 | Vinyals, Fortunato, Jaitly (NIPS 2015)    | [1506.03134](https://arxiv.org/abs/1506.03134)                                                                                                 |
| 74  | Multiple Choice Learning (TUL)         | Guzman-Rivera, Batra, Kohli (NIPS 2012)   | [papers.nips.cc](https://papers.nips.cc/paper_files/paper/2012/hash/cfbce4c1d7c425baf21d6b6f2babe6be-Abstract.html)                            |
| 75  | Relaxed WTA (TUL exit loss)            | Rupprecht et al. (ICCV 2017)              | [1612.00197](https://arxiv.org/abs/1612.00197)                                                                                                 |



### MUX — Continuous Reasoning via Multiplexed Tokens (row 68, read 2026-08-29, full text verified)

The write-target prescription for the GL arc. A latent token's training target is a
POSITION-WEIGHTED CONVEX COMBINATION of the span's one-hot subwords on the vocab
simplex (Eq. 2), supervised by KL through the model's OWN TIED unembedding at
temperature τ (Eqs. 3–4). Injective iff the weights' subset-sum separation E(α)>0
(Prop. 3/Def. 2 — geometric ρ∈(0,1) qualifies for practical ρ), so the target is
provably span-distinctive; driving the local KL low FORCES realized latents apart
(Prop. 9) and provably preserves the attention-routing margin onto the latents
(Prop. 16). Fig. 3: 32.7%→48.2% as local distillation covers 0→6 latent tokens —
the local span-level loss IS the payload; γ=0 (no global/teacher term) still beats
SIM-CoT in 23/24. Beats every latent-reasoning baseline in all 32 settings; does
NOT beat explicit SFT-CoT above 1B (15/32 overall). Caveats for us: LoRA on
pretrained LMs (only a toy model from scratch), math-reasoning scope, latents
replace a CoT trace rather than serve as long-context memory. The digest's
"decay factors degrade long-range tracking" failure mode is FABRICATED — not in
the paper (grep-verified). Also adopt §8.3's attention-lift diagnostic: separates
"coda routes attention to slots" from "slot content matters" — the split our
worth_shuffle alone cannot make.


### Gated Recurrent Transformers (row 69, added 2026-08-30; close read of the PDF done 2026-08-30 — Eqs. 2-5 verified)

Prelude/core/coda looped transformer (Geiping lineage) where each iteration is a
GATED convex blend (Eq. 4) `h = g (*) h_prev + (1-g) (*) o`, g in [0,1]^{T x d}
elementwise. Verified detail: the gate (Eq. 5) is g = sigmoid(f_g([LN(h_prev),
LN(h_pre)])/tau + eps_g) — a TWO-LAYER SiLU MLP (hidden dim d) over the
layer-normed state AND layer-normed prelude, with per-scalar gate noise in
training; second linear's bias init +4 (g~0.98, copy branch dominates at start).
Their own ablation sweeps bias in {-2,0,+2,+4}: spread 0.019 nats — the init is
NOT load-bearing. Eq. 2 additionally re-injects the prelude every step
(h_tilde = W_proj[h_prev + eps_x, h_pre], ~10d^2/step); MORPH's core already
injects the prelude per iteration, so a MORPH arm adds only the gate (see
.agents/notes/proposed/architecture/2026-08-30-gate-ladder-program.md).
Contractivity control by architecture — the disease our l2cap treats with the
post-step sigma<=1.5 projection. Everything in Eqs. 2-5 is state/prelude-keyed;
no iteration index anywhere, so it passes the cond-zero constraint by
construction. Depth sampled UNIFORM {1..R} in training -> every depth trained, free
early-exit, no per-iteration losses. Beats MoR / heavy-tail Poisson / approaches
RRT across 9 isoFLOPs/isoParams cells (GPT-2 family). Their main tax — R x KV
expansion — mostly does not apply to TUL (loop runs on <=64 slots). Why it is in
the pile: (1) the natural post-DB-fix ladder is CAP vs GATE vs BOTH on the TUL
loop; (2) uniform depth sampling vs our clamped Poisson(6) that almost never
trains depth 1-2; (3) their stated limits (fixed R, no halting) are exactly where
TUL-gate/halt already goes further. Mirror:
`docs/references/looping-depth/gated-recurrent-transformers/` (PDF, arXiv v3).
