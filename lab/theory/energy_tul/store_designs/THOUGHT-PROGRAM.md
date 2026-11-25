# The thought as a program for the decoder

Lean file: `lab/theory/tul_exploration/TulExploration/Energy/ThoughtProgram.lean`,
namespace `TulExploration.ThoughtProgram`. 58 theorems. No `sorry`, no new axioms. The 40
main theorems are listed in `Axioms.lean`. Each one depends on `[propext, Classical.choice,
Quot.sound]` or on a subset of them.

Build (one core), 2026-11-24:

```sh
export PATH=$HOME/.elan/bin:$PATH
nice -n 19 taskset -c 14 env LEAN_NUM_THREADS=1 lake build TulExploration.Energy.ThoughtProgram
# last line: Build completed successfully (8562 jobs).   (no warnings from ThoughtProgram.lean)
```

Words used below:

- **Context** `x`: the local context embedding the decoder sees at one position.
- **Vector thought** `z`: a vector added to the decoder's hidden state, `logits = Eᵀ(W₀ x + z)`.
- **Program thought** `ΔW`: a matrix added to the decoder's weights, `logits = Eᵀ(W₀ + ΔW) x`.
  A rank-`r` program is `Σ_k U_k W_kᵀ`. The `U_k` are value directions and the `W_k` are key
  directions (`prog U W` in Lean).
- **Exact-logit form**: the decoder must produce given logit vectors.
- **Argmax form**: the decoder must make a given token the strict argmax.
- **Store**: a matrix (or a softmax read) that the loop applies once per pass.

## Read this first: which results are artefacts of the model

| Result | What carries it | Artefact? |
|---|---|---|
| A vector cannot do two context-dependent corrections | the decoder is ADDITIVE in `z`, then linear | Yes. One multiplicative interaction removes it (item 1b). |
| Rank `r` holds exactly `r` transitions | the EXACT-LOGIT form | Yes. In argmax form rank 2 holds any number (item 2). |
| Spread keys raise capacity | Hebbian (outer-product) write | Partly. Spread buys margin, not count. A pseudo-inverse write needs only independent keys. |
| One more pass is one more hop | the state is ONE key (or finite precision) | Yes. A superposed query plus an exact readout reads the whole table in one pass (item 4). |
| Auto-association gives a pass no job | orthonormal patterns, `β > 0` | No for "which pattern". Passes never change the answer. They do sharpen confidence on ambiguous queries. |
| Two-level nesting saves passes for free | the token table factors through the span map | No. That condition is necessary, and Lean proves both directions. |

## 1. Vector thought against program thought

### 1a. Linear decoder (machine checked)

- `vecDec_shift`: `vecDec E W₀ z x = vecDec E W₀ 0 x + Eᵀ z`. An additive thought moves the
  logits by the same vector at every context.
- `vec_no_reversal`: suppose one `z` makes `b` the strict argmax at context `a` and makes
  `d ≠ b` the strict argmax at context `c`. Then the BASE decoder must already prefer `d`
  over `b` more at `c` than at `a`. A vector thought cannot create a preference that depends
  on the context. It only moves all contexts together.
- `vec_fails_same_base`: if the base logits at `a` and `c` are equal (for example `W₀ = 0`),
  no `z` does both corrections.
- `prog_realises`: let `a` and `c` have dual keys (`ã·a = 1`, `ã·c = 0`, `c̃·a = 0`,
  `c̃·c = 1`). These exist exactly when `a` and `c` are linearly independent. Then the rank-2
  program `ua ãᵀ + uc c̃ᵀ` adds `ua` at `a` and `uc` at `c`. The reachable logit changes are
  the same set as for a vector thought (`Eᵀ` of a hidden vector). The difference is that the
  program can choose a different change for each context.
- `separation`: the two facts side by side, argmax form, with `W₀ = 0`, `E = 1` and
  orthonormal `a, c`. No vector thought works for any `E`. `e_b aᵀ + e_d cᵀ` (rank 2) works.
- `collinear_no_linear`: for `c = t a` with `t > 0`, NO linear decoder makes `b` win at `a`
  and `d ≠ b` win at `c`. **Correction to the brief:** the hypothesis "`a ≠ c`" is not
  enough. Linear independence is the right hypothesis. (For `c = -a` a rank-1 program does
  separate the two contexts. That case is not proved in Lean.)

Form used: both forms. `prog_realises` is the exact form in hidden space. `separation` is
the argmax form.

### 1b. Nonlinear decoders: is "program, not vector" a real distinction?

**Answer: no.** The distinction is "multiplicative in `(x, z)`" against "additive in `z`".
As soon as the decoder has one product of a `z`-term and an `x`-term, a vector thought
emulates a program. The only question left is how many numbers it needs.

- `bilinear_needs_full_dim`: take a decoder that is linear in `x` for fixed `z` and linear in
  `z` for fixed `x`, `(W₀ + A z) x`. If it reproduces EVERY rank-1 program at every context,
  then `dim z ≥ |V|·|n|`. Rank-1 matrices span all matrices, so `A` must be onto. A bilinear
  decoder cannot store a low-rank program compactly.
- `bilinear_full_suffices`: `|V|·|n|` numbers are enough for every program of every rank.
- `gated_emulates`: copy the context `r` times and gate it elementwise with `z`. Then read
  the result with fixed weights `W' v (k, i) = U_k v`. The output is `Σ_k U_k (z_k · x)`.
  This is a rank-`r` program with FREE key directions and FIXED value directions. It uses
  `dim z = r·|n|` and one multiplication.
- `gated_full`: with `|V|` copies (the value directions are the basis), the gate emulates
  every program, using `|V|·|n|` numbers.
- `relu_selects`: an additive `z` followed by a ReLU can turn hidden units on (`z_j = 0`) or
  off (`z_j = -B`). So an additive thought reaches `2^H` programs from a fixed dictionary,
  but not a continuum of programs.
- Not in Lean, but immediate: a decoder that is quadratic in `z`,
  `Σ_k U_k(z) (W_k(z) · x)`, emulates every rank-`r` program with `r(|V| + |n|)` numbers.
  That is the parameter count of the program itself.

What this means for the design: a thought that the coda reads through cross-attention is
already multiplicative. One attention head over `r` cells gives
`Σ_k softmax_k(q(x)·key_k(z)) value_k(z)`, which is a softmax-normalised rank-`r` program
(this is a paper argument, not checked by Lean). So "make the thought a program" is a real
change only for paths that ADD the thought into the hidden state and read it linearly. It is
not a new kind of object.

## 2. Capacity of a program

- `hebbian_exact`, `prog_rank_le`: orthonormal keys, rank `r`, any `r` exact corrections
  (`Σ_i δ_i k_iᵀ` returns `δ_j` at `k_j`).
- `rank_lower`: `r + 1` contexts with distinct one-hot targets force rank `≥ r + 1`. The
  contexts can be ANY vectors. Lean does not need orthonormality here. The proof uses only
  `Bᵀ B = I` for the target matrix.
- **`rank2_argmax_any` (this changes the conclusion):** in argmax form, rank 2 realises ANY
  number of transitions on orthonormal keys. The values are `2t_v` and `-t_v²`, with
  `t : V → ℝ` injective. The keys are `Σ_i t(b_i) k_i` and `Σ_i k_i`. The logit at `k_j` is
  `t(b_j)² - (t_v - t(b_j))²`, so `b_j` is the strict argmax. The price is margin. With
  `t_v = v` the margin is 1 but the logits grow like `|V|²`, so the margin relative to the
  logit size is about `1/|V|²` (paper estimate). **So "capacity = rank" is true only in
  exact-logit form.**
- `crosstalk`: take unit keys with pairwise overlaps `|k_i·k_j| ≤ μ` and the Hebbian store.
  The logit error at `k_j` on token `v` is at most `μ Σ_{i≠j} |δ_i v|`. For bounded targets
  this is `μ (r - 1) max|δ|`. So the exact-logit capacity at tolerance `ε` is about
  `ε / (μ max|δ|)`.
- `hebbian_argmax_distinct`: the targets are distinct one-hot tokens (`b` injective). Then
  `μ < 1` ALONE gives the right argmax at every key, for any number of keys. More keys than
  dimensions are allowed. The margin is `1 - μ`. This is nearest-key lookup.
- `pinv_exact`: the pseudo-inverse write `D (KᵀK)⁻¹ Kᵀ` is exact on any linearly
  independent keys. It needs no spread condition.

What the bound supports for a "spread keys" training term: spreading keys lowers `μ`. Lower
`μ` gives more margin for distinct targets and less crosstalk for regression targets. It
does not raise the argmax count, because that count is already unlimited for distinct
targets with `μ < 1`. A delta-rule (pseudo-inverse-like) write makes the spread term
unnecessary for exactness, as long as the keys stay independent. Under noise, the conditioning
of `KᵀK` then sets the error. That claim is not in Lean.

## 3. Auto-association gives a pass no job (mostly)

- `proj_second_pass`, `proj_iterate`: the projector store `P = Σ k_i k_iᵀ` with orthonormal
  keys gives `P (P x) = P x`. Pass 2 equals pass 1, and every later pass too.
- `hstep2_margin` (two orthonormal patterns, exact): one update `ξ' = X softmax(β Xᵀ ξ)`
  maps the overlap margin `Δ = x₁·ξ - x₂·ξ` to `tanh(βΔ/2)`. `hstep2_iterate`: after `t`
  updates the margin is the `t`-fold iterate of `Δ ↦ tanh(βΔ/2)`.
- `hstep2_err`: the squared distance to `x₁` after an update is `(1 - Δ')²/2`, where `Δ'`
  is the new margin.
- `hstep2_err_bound`: `1 - Δ₁ ≤ 2 exp(-β Δ₀)`. `second_pass_gain_le`: the second pass gains at
  most `2 exp(-β Δ₀)` in margin. That bound goes to 0 as `β → ∞` at a fixed `Δ₀ > 0`.
- `sw_tail_le`, `hstepN_err_le` (`N` orthonormal patterns): if every other overlap is at
  least `Δ` below pattern `a`, the squared error after one update is at most
  `2 ((N - 1) e^{-βΔ})²`. The exact value is `(1 - p_a)² + Σ_{i≠a} p_i²`.
- **`hstepN_order`:** for `β > 0` an update never changes the ORDER of the overlaps. So the
  nearest pattern is the same after every pass. Passes can only sharpen a decision that the
  first read already made.

Where the clean version fails (the margin recursion is exact; these numbers are computed
from it):

| β | Δ₀ | Δ after passes 1..5 | Reading |
|---|---|---|---|
| 20 | 0.3 | 0.995, 1.000, ... | pass 1 finishes the job |
| 8 | 0.05 | 0.197, 0.658, 0.990, 0.999, 0.999 | passes 2 and 3 matter (an ambiguous query) |
| 20 | 0.01 | 0.100, 0.760, 1.000 | passes 2 and 3 matter |
| 3 | 0.5 | 0.635, 0.741, 0.805, 0.836, 0.849 | slow approach to the fixed point near 0.86 |
| 1.5 | 0.5 | 0.358, 0.263, 0.194, 0.145, 0.108 | passes ERASE the preference (`β ≤ 2`) |

So the second pass matters when `βΔ₀` is small and `β > 2`. In that case the margin grows by
about a factor `β/2` per pass, and the loop needs about `log(1/Δ₀) / log(β/2)` passes. That
job is clean-up of an ambiguous query. It never changes which pattern wins
(`hstepN_order`). When `β ≤ 2` the passes push the margin toward 0. That last fact is not in
Lean: it needs `tanh y ≤ y`, which Mathlib does not have.

## 4. Transition store: one hop per pass, and the squaring alternative

- `chainStore_step`, `chainStore_pow`: `T = Σ_{i<n} k_{i+1} k_iᵀ` with orthonormal keys gives
  `T^m k_0 = k_m` for `m ≤ n`.
- `iterate_readout_lower`: take `m < n` and ANY fixed readout `ρ` of the state after `m`
  applications from `k_0`. Then some orthonormal chain in `ℝ^{n+2}` makes `ρ` wrong. The two
  witness chains agree on `k_0..k_{n-1}` and differ at `k_n`.
- `permStore_pow_basis`: on a key state, one application is one table lookup. Iterating
  from a key state is `Prog.hop`, so `hop_lower_bound` and `passes_needed` (`Hops.lean`)
  bound every adaptive program that reads ONE key per application. I reused these and did
  not prove them again.
- **`one_matvec_reads_all` (the honesty check):** take the query `q_i = i`. One application
  to it gives `T q`, whose entries are `σ⁻¹(i)`. An exact real readout recovers the whole
  table `σ` from that, and then gives the `n`-th hop with no more applications. So "one hop
  per pass" is a property of key-like states (or of finite precision). It is not a property
  of linear stores. With `b`-bit entries, one width-`d` read carries about `d·b` bits, and the
  table has about `N log₂ N` bits (paper estimate).
- `squaring_pow`: `t` squarings give `T^(2^t)`. `mul_pow_succ_eq`: `(A B)^(m+1) = A (B A)^m
  B`, so the powers of a rank-`r` store `V Kᵀ` live in its `r × r` core `KᵀV`.
- `crossover` (exact, `w > 0`): `Q` queries share one store, the hop count is `2^t`, and `w`
  is the width the hop runs in.
  - iterate: `Q·2^t·w²` (one width-`w` matrix-vector product per hop per query)
  - square: `t·w³ + Q·w²` (`t` matrix products, then one application per query)
  - **iterating is cheaper if and only if `Q (2^t - 1) < t w`.**

How to read the crossover:

- Dense store: `w` is the model width `k`. Low-rank store: `w` is the rank `r`, because the
  core is `r × r`.
- Pointer table with `N` entries: divide both costs by `w²`. Squaring a table costs `N`
  lookups and iterating costs `Q·n`. The same inequality holds with `w` replaced by `N`.
- General `n` (not a power of 2): binary powering uses `⌊log₂ n⌋` squarings plus
  `popcount(n) - 1` extra products. The paper crossover is
  `Q (n - 1) < w (⌊log₂ n⌋ + popcount(n) - 1)`. It is not in Lean.
- Serial depth: squaring takes `log₂ n` steps and iterating takes `n`. Squaring always wins
  on latency.
- One store shared by many queries (a row-level thought map read at about 1000 positions):
  squaring wins for any `n ≥ 2` unless `w` is large. For example `Q = 1024`, `r = 64`,
  `n = 4`: `3072 < 128` is false.
- A store private to one query (`Q = 1`, a slot iterating its own thought): iterating wins
  whenever `n - 1 < w log₂ n`. For `w ≥ 64` that holds for every practical `n`.

So iterating the thought, rather than squaring the store, pays off exactly when the store is
private to one query. That is the regime of a per-span thought. It does not pay off for a
store that many positions share.

## 5. Nesting

- `span_hops`: suppose the token table is semiconjugate to a span table, `π(f x) = F(π x)`.
  Then `p` span hops give the span of the `p`-th token hop.
- `span_state_suffices_iff`: a span-level state suffices for the `p`-th hop's span if and
  only if that span depends only on the start span.
- `span_state_fails`: suppose two tokens of one span have successors in different spans. Then
  every span-level transition is wrong on one of the two tokens.
- `lift_iterate`: for lifted tables `f(s, j) = (F s, j)`, the two-level answer (`p` span
  hops, then emit offset `j`) equals the flat answer (`p` token hops). So the saving is free
  for this family. Both schemes still need `p` hops, by `hop_lower_bound` on `F`.
- `nest_cost`: two-level `M p + M L` is less than flat `M L p` iff `p + L < L p`, that is
  `(p - 1)(L - 1) > 1`. (`M` spans of `L` tokens, `N = M L`.)

Not in Lean, but it matters: for a semiconjugate table that also moves offsets,
`f(s, j) = (F s, g_s(j))`, the offset after `p` hops is the composition
`g_{F^{p-1}s} ∘ … ∘ g_s`. Then the level-1 state must carry that composed offset map, which
is a level-0 program. Composing two offset maps costs `L` lookups, so the cost goes back to
about `N p`. The nesting saving is free only when the level-0 programs compose cheaply (the
identity, shifts, or a small group).

## What is not proved

- `tanh y ≤ y` for `y ≥ 0`, so the `β ≤ 2` "passes erase the preference" claim has only a
  numeric check.
- The general-`n` crossover (binary powering) and the finite-precision bandwidth estimate in
  item 4.
- That one attention head over `r` cells is a rank-`r` program (item 1b), and the
  quadratic-in-`z` emulation count `r(|V| + |n|)`.
- The `c = -a` rank-1 separation, and the margin `1/|V|²` estimate for `rank2_argmax_any`.
- The offset-cocycle cost in item 5.
- Anything about what gradient descent finds. Every result here is about what a model of
  the given form CAN represent and at what cost.
