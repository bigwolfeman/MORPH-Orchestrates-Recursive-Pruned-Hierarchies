/-
Copyright (c) 2026 MORPH contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: MORPH theory agent (thought programs, 2026-11-24)
-/
import Mathlib
import TulExploration.Hops
import TulExploration.Energy.StoreDesigns

/-!
# The thought as a program for the decoder

A looped model computes one latent thought per span and a cheap decoder emits the span's
tokens from it.  This file asks what kind of object the thought must be, in the smallest
linear models that can answer, and it marks which conclusions come from the model.

Conventions.  Logits are vectors `V → ℝ`.  A context is `x : n → ℝ`.  A rank-`r` program is
`prog U W = Σ_k U_k W_kᵀ` (`U_k` value directions, `W_k` key directions).  `StrictArgmax y b`
says `y v < y b` for every `v ≠ b`.

## Main results

1. Vector thought against program thought (linear decoder).
   * `vecDec_shift`: an additive thought `z` moves the logits by `Eᵀ z` at EVERY context.
   * `vec_no_reversal`, `vec_fails_same_base`: so it cannot create a context-dependent
     preference; with a base that ranks `b` against `d` the same at `a` and `c` (e.g.
     `W₀ = 0`) no `z` makes `b` win at `a` and `d` win at `c`.
   * `prog_realises`: a rank-2 program realises ANY two hidden corrections at two contexts
     that have dual keys (linearly independent contexts).
   * `separation`: the two facts side by side in argmax form.
   * `collinear_no_linear`: for `c = t a` with `t > 0`, NO linear decoder separates; the
     right hypothesis is linear independence, not `a ≠ c`.
   * Nonlinear counterpart: `bilinear_needs_full_dim` (a decoder linear in `z` and in `x`
     that emulates every rank-1 program needs `dim z ≥ |V|·|n|`), `bilinear_full_suffices`,
     `gated_emulates` (ONE elementwise gate on `r` copies of the context emulates every
     rank-`r` program with fixed value directions, `dim z = r·|n|`), `gated_full`,
     `relu_selects` (additive `z` before a ReLU selects a program from a fixed dictionary).
2. Capacity.
   * `hebbian_exact`, `prog_rank_le`: orthonormal keys, rank `r`, any `r` exact corrections.
   * `rank_lower`: `r + 1` distinct one-hot targets force rank `≥ r + 1`, for ANY keys.
   * `rank2_argmax_any`: in argmax form rank 2 realises any number of transitions on
     orthonormal keys.  The rank-`r` capacity is a property of the exact-logit form.
   * `crosstalk`: keys with overlaps `≤ μ`, the Hebbian store's logit error is at most
     `μ Σ_{i≠j} |δ_i v|`.  `hebbian_argmax_distinct`: with distinct one-hot targets,
     `μ < 1` alone gives the right argmax for any number of keys.
   * `pinv_exact`: a pseudo-inverse write is exact on any linearly independent keys.
3. Auto-association.
   * `proj_second_pass`, `proj_iterate`: a projector store, pass 2 = pass 1.
   * `hstep2_margin`, `hstep2_err`, `hstep2_iterate`: two orthonormal patterns, one softmax
     update maps the overlap margin `Δ ↦ tanh(βΔ/2)` exactly; squared error `(1 - Δ)²/2`.
   * `hstep2_err_bound`, `second_pass_gain_le`: `1 - Δ₁ ≤ 2 exp(-βΔ₀)`, and pass 2's gain
     in margin is at most that.
   * `sw_tail_le`, `hstepN_err_le`: `N` orthonormal patterns, squared error after one update
     `≤ 2 ((N - 1) e^{-βΔ})²`.  `hstepN_order`: an update never changes which pattern is
     nearest.
4. Transition store.
   * `chainStore_step`, `chainStore_pow`: `n` applications reach `k_n`.
   * `iterate_readout_lower`: after `m < n` applications from `k_0`, no fixed readout finds
     `k_n` on every orthonormal chain.
   * `permStore_pow_basis`: on a key state one application is one table lookup
     (`hop_lower_bound` of `Hops.lean` then applies to single-key programs).
   * `one_matvec_reads_all`: one application to a SUPERPOSED query plus an exact real readout
     gives the `n`-th hop of every permutation table.  The pass lower bound needs single-key
     (or finite-precision) states.
   * `squaring_pow`, `mul_pow_succ_eq`: `t` squarings give `T^(2^t)`; a rank-`r` store's
     powers live in an `r × r` core.
   * `crossover`: iterating `Q` queries for `2^t` hops costs `Q 2^t w²`, squaring costs
     `t w³ + Q w²`; iterating is cheaper iff `Q (2^t - 1) < t w`.
5. Nesting.
   * `span_hops`: if the token table is semiconjugate to a span table over the span map,
     `p` span hops give the span of the `p`-th token hop.
   * `span_state_suffices_iff`, `span_state_fails`: a span-level state suffices exactly when
     the hop's span depends only on the start span.
   * `lift_iterate`: on lifted tables the two-level and flat answers agree.
   * `nest_cost`: `M p + M L < M L p ↔ p + L < L p`.

Plain-English summary: `lab/theory/energy_tul/store_designs/THOUGHT-PROGRAM.md`.
-/

namespace TulExploration.ThoughtProgram

open Matrix Finset TulExploration.StoreDesigns

/-- `b` is the strict argmax of the logit vector `y`. -/
def StrictArgmax {V : Type*} (y : V → ℝ) (b : V) : Prop := ∀ v, v ≠ b → y v < y b

theorem StrictArgmax.unique {V : Type*} {y : V → ℝ} {b d : V} (hb : StrictArgmax y b)
    (hd : StrictArgmax y d) : b = d := by
  by_contra h
  exact lt_asymm (hb d (Ne.symm h)) (hd b h)

/-! ## 0. Rank-`r` programs -/

section Programs

variable {V n : Type*} [Fintype n]

/-- The rank-`r` program `Σ_k U_k W_kᵀ`. -/
def prog {r : ℕ} (U : Fin r → V → ℝ) (W : Fin r → n → ℝ) : Matrix V n ℝ :=
  Matrix.of fun v i => ∑ k, U k v * W k i

theorem prog_mulVec {r : ℕ} (U : Fin r → V → ℝ) (W : Fin r → n → ℝ) (x : n → ℝ) :
    prog U W *ᵥ x = ∑ k, (W k ⬝ᵥ x) • U k := by
  ext v
  simp only [prog, mulVec, dotProduct, of_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul,
    Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun i _ => by ring

theorem prog_rank_le {r : ℕ} (U : Fin r → V → ℝ) (W : Fin r → n → ℝ) : (prog U W).rank ≤ r := by
  have h : prog U W = (Matrix.of fun v k => U k v) * (Matrix.of fun k i => W k i) := by
    ext v i
    simp [prog, mul_apply]
  rw [h]
  exact (rank_mul_le_left _ _).trans ((rank_le_card_width _).trans_eq (Fintype.card_fin r))

end Programs

/-! ## 1. Vector thought against program thought -/

section VectorVsProgram

variable {V m n : Type*} [Fintype m] [Fintype n]

/-- Vector thought: `logits(x) = Eᵀ (W₀ x + z)`. -/
def vecDec (E : Matrix m V ℝ) (W₀ : Matrix m n ℝ) (z : m → ℝ) (x : n → ℝ) : V → ℝ :=
  Eᵀ *ᵥ (W₀ *ᵥ x + z)

/-- Program thought: `logits(x) = Eᵀ (W₀ + ΔW) x`. -/
def progDec (E : Matrix m V ℝ) (W₀ ΔW : Matrix m n ℝ) (x : n → ℝ) : V → ℝ :=
  Eᵀ *ᵥ ((W₀ + ΔW) *ᵥ x)

/-- **An additive thought moves every context's logits by the same vector `Eᵀ z`.** -/
theorem vecDec_shift (E : Matrix m V ℝ) (W₀ : Matrix m n ℝ) (z : m → ℝ) (x : n → ℝ) :
    vecDec E W₀ z x = vecDec E W₀ 0 x + Eᵀ *ᵥ z := by
  simp [vecDec, mulVec_add]

/-- **No preference reversal from a vector thought.**  If one `z` makes `b` the strict
argmax at context `a` and `d ≠ b` the strict argmax at context `c`, then the BASE decoder
already prefers `d` over `b` more at `c` than at `a`. -/
theorem vec_no_reversal (E : Matrix m V ℝ) (W₀ : Matrix m n ℝ) (z : m → ℝ) (a c : n → ℝ)
    {b d : V} (hbd : b ≠ d) (ha : StrictArgmax (vecDec E W₀ z a) b)
    (hc : StrictArgmax (vecDec E W₀ z c) d) :
    vecDec E W₀ 0 a d - vecDec E W₀ 0 a b < vecDec E W₀ 0 c d - vecDec E W₀ 0 c b := by
  have h1 := ha d hbd.symm
  have h2 := hc b hbd
  rw [vecDec_shift] at h1 h2
  simp only [Pi.add_apply] at h1 h2
  linarith

/-- **A vector thought fails two corrections the base does not already separate.**  If the
base logits at `a` and `c` are equal (for instance `W₀ = 0`, or `W₀ a = W₀ c`), no `z` makes
`b` win at `a` and `d ≠ b` win at `c`. -/
theorem vec_fails_same_base (E : Matrix m V ℝ) (W₀ : Matrix m n ℝ) (a c : n → ℝ)
    (hbase : vecDec E W₀ 0 a = vecDec E W₀ 0 c) {b d : V} (hbd : b ≠ d) (z : m → ℝ) :
    ¬ (StrictArgmax (vecDec E W₀ z a) b ∧ StrictArgmax (vecDec E W₀ z c) d) := by
  rintro ⟨ha, hc⟩
  have := vec_no_reversal E W₀ z a c hbd ha hc
  rw [hbase] at this
  exact lt_irrefl _ this

/-- **A rank-2 program realises any two hidden corrections.**  Given dual keys
(`ã·a = 1, ã·c = 0, c̃·a = 0, c̃·c = 1`, which exist iff `a, c` are linearly independent), the
program `ua ãᵀ + uc c̃ᵀ` adds `ua` at context `a` and `uc` at context `c`: the logits move by
`Eᵀ ua` at `a` and `Eᵀ uc` at `c`, the same reachable set as a vector thought but chosen per
context. -/
theorem prog_realises (E : Matrix m V ℝ) (W₀ : Matrix m n ℝ) (a c a' c' : n → ℝ)
    (h1 : a' ⬝ᵥ a = 1) (h2 : a' ⬝ᵥ c = 0) (h3 : c' ⬝ᵥ a = 0) (h4 : c' ⬝ᵥ c = 1)
    (ua uc : m → ℝ) :
    (prog ![ua, uc] ![a', c']).rank ≤ 2 ∧
      progDec E W₀ (prog ![ua, uc] ![a', c']) a = vecDec E W₀ 0 a + Eᵀ *ᵥ ua ∧
      progDec E W₀ (prog ![ua, uc] ![a', c']) c = vecDec E W₀ 0 c + Eᵀ *ᵥ uc := by
  refine ⟨prog_rank_le _ _, ?_, ?_⟩ <;>
  · simp only [progDec, vecDec, add_mulVec, prog_mulVec, Fin.sum_univ_two, Matrix.cons_val_zero,
      Matrix.cons_val_one, h1, h2, h3, h4, one_smul, zero_smul, add_zero, zero_add, mulVec_add]

/-- **The separation, argmax form.**  Hidden space = vocabulary, `E = 1`, `W₀ = 0`,
orthonormal contexts `a, c`, targets `b ≠ d`.  No vector thought (any `E`, any `z`) makes `b`
win at `a` and `d` win at `c`; the rank-2 program `e_b aᵀ + e_d cᵀ` does. -/
theorem separation [Fintype V] [DecidableEq V] (a c : n → ℝ) (haa : a ⬝ᵥ a = 1) (hac : a ⬝ᵥ c = 0)
    (hcc : c ⬝ᵥ c = 1) {b d : V} (hbd : b ≠ d) :
    (∀ {m' : Type*} [Fintype m'] (E : Matrix m' V ℝ) (z : m' → ℝ),
        ¬ (StrictArgmax (vecDec E 0 z a) b ∧ StrictArgmax (vecDec E 0 z c) d)) ∧
      (prog ![e b, e d] ![a, c]).rank ≤ 2 ∧
      StrictArgmax (progDec (1 : Matrix V V ℝ) 0 (prog ![e b, e d] ![a, c]) a) b ∧
      StrictArgmax (progDec (1 : Matrix V V ℝ) 0 (prog ![e b, e d] ![a, c]) c) d := by
  have hca : c ⬝ᵥ a = 0 := by rw [dotProduct_comm]; exact hac
  obtain ⟨hr, hpa, hpc⟩ := prog_realises (1 : Matrix V V ℝ) 0 a c a c haa hac hca hcc (e b) (e d)
  refine ⟨fun E z => vec_fails_same_base E 0 a c (by simp [vecDec]) hbd z, hr, ?_, ?_⟩
  · rw [hpa]
    intro v hv
    simp [vecDec, e, hv]
  · rw [hpc]
    intro v hv
    simp [vecDec, e, hv]

/-- **Collinear contexts: no linear decoder separates.**  For `t > 0` every linear decoder
`M` has the same strict argmax at `a` and at `t a`, so `b ≠ d` cannot both win.  The
hypothesis the separation needs is linear independence of the contexts, not `a ≠ c`. -/
theorem collinear_no_linear (M : Matrix V n ℝ) (a : n → ℝ) {t : ℝ} (ht : 0 < t) {b d : V}
    (hbd : b ≠ d) : ¬ (StrictArgmax (M *ᵥ a) b ∧ StrictArgmax (M *ᵥ (t • a)) d) := by
  rintro ⟨ha, hc⟩
  have hc' : StrictArgmax (M *ᵥ a) d := by
    intro v hv
    have := hc v hv
    rw [mulVec_smul] at this
    simp only [Pi.smul_apply, smul_eq_mul] at this
    exact lt_of_mul_lt_mul_left this ht.le
  exact hbd (ha.unique hc')

/-! ### Nonlinear decoders: when a vector emulates a program -/

/-- **A decoder bilinear in `(x, z)` needs `dim z ≥ |V|·|n|` to emulate every rank-1
program.**  The decoder is `(W₀ + A z) x` with `A` linear in `z`: every decoder that is linear
in `x` for fixed `z` and linear in `z` for fixed `x` has this form.  If it reproduces every
rank-1 program at every context, then `A` is onto, since rank-1 matrices span all
matrices. -/
theorem bilinear_needs_full_dim [Fintype V] {D : ℕ}
    (A : (Fin D → ℝ) →ₗ[ℝ] Matrix V n ℝ) (W₀ : Matrix V n ℝ)
    (h : ∀ (u : V → ℝ) (w : n → ℝ), ∃ z, ∀ x, (W₀ + A z) *ᵥ x = (W₀ + vecMulVec u w) *ᵥ x) :
    Fintype.card V * Fintype.card n ≤ D := by
  classical
  have hrank1 : ∀ (u : V → ℝ) (w : n → ℝ), vecMulVec u w ∈ LinearMap.range A := by
    intro u w
    obtain ⟨z, hz⟩ := h u w
    refine ⟨z, ext_of_mulVec_single fun i => ?_⟩
    have := hz (Pi.single i 1)
    rw [add_mulVec, add_mulVec] at this
    exact add_left_cancel this
  have htop : LinearMap.range A = ⊤ := by
    rw [eq_top_iff]
    intro M _
    rw [matrix_eq_sum_single M]
    refine Submodule.sum_mem _ fun i _ => Submodule.sum_mem _ fun j _ => ?_
    have hs : single i j (M i j) = M i j • single i j (1 : ℝ) := by
      rw [smul_single, smul_eq_mul, mul_one]
    rw [hs, single_eq_single_vecMulVec_single]
    exact Submodule.smul_mem _ _ (hrank1 _ _)
  have h1 := LinearMap.finrank_range_le A
  rw [htop, finrank_top, Module.finrank_matrix, Module.finrank_self, mul_one,
    Module.finrank_fin_fun] at h1
  exact h1

/-- **The bound is met.**  With `z` indexed by `V × n` (that is `|V|·|n|` numbers) and
`A z = z` reshaped, the bilinear decoder realises every program, of every rank. -/
theorem bilinear_full_suffices (W₀ ΔW : Matrix V n ℝ) :
    ∃ z : V × n → ℝ, ∀ x, (W₀ + Matrix.of fun v i => z (v, i)) *ᵥ x = (W₀ + ΔW) *ᵥ x :=
  ⟨fun p => ΔW p.1 p.2, fun _ => rfl⟩

/-- Gated decoder: features `φ x` gated elementwise by `g`, then read by a fixed `W'`. -/
def gatedDec {H : Type*} [Fintype H] (W' : Matrix V H ℝ) (φ : (n → ℝ) → H → ℝ) (g : H → ℝ)
    (x : n → ℝ) : V → ℝ :=
  W' *ᵥ fun h => φ x h * g h

/-- **One multiplicative gate emulates a rank-`r` program.**  Copy the context `r` times
(`φ x (k, i) = x i`), gate it elementwise with `g (k, i) = w_k i`, read with fixed
`W' v (k, i) = U_k v`.  The output is `Σ_k U_k (w_k · x)`: the rank-`r` program with free key
directions `w` and fixed value directions `U`.  The thought `g` has `r·|n|` numbers. -/
theorem gated_emulates {r : ℕ} (U : Fin r → V → ℝ) (w : Fin r → n → ℝ) (x : n → ℝ) :
    gatedDec (Matrix.of fun v (p : Fin r × n) => U p.1 v) (fun x p => x p.2)
      (fun p => w p.1 p.2) x = prog U w *ᵥ x := by
  rw [prog_mulVec]
  ext v
  simp only [gatedDec, mulVec, dotProduct, of_apply, Finset.sum_apply, Pi.smul_apply,
    smul_eq_mul]
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- **With `|V|` copies the gate emulates every program.**  `W' v (v', i) = [v = v']`,
`φ x (v', i) = x i`, gate `g (v', i) = ΔW v' i`: `|V|·|n|` numbers, as in
`bilinear_needs_full_dim`. -/
theorem gated_full [Fintype V] [DecidableEq V] (ΔW : Matrix V n ℝ) (x : n → ℝ) :
    gatedDec (Matrix.of fun v (p : V × n) => if v = p.1 then (1 : ℝ) else 0)
      (fun x p => x p.2) (fun p => ΔW p.1 p.2) x = ΔW *ᵥ x := by
  ext v
  simp only [gatedDec, mulVec, dotProduct]
  rw [Fintype.sum_prod_type, Finset.sum_eq_single v]
  · exact Finset.sum_congr rfl fun i _ => by simp; ring
  · intro b _ hb
    exact Finset.sum_eq_zero fun i _ => by simp [Ne.symm hb]
  · intro h; exact absurd (mem_univ v) h

/-- **Additive thought before a ReLU selects a program from a fixed dictionary.**  Hidden
units `h_j(x) ≤ B`, output `Σ_j relu(h_j + z_j) U_j`.  The bias `z_j = 0` keeps unit `j`,
`z_j = -B` turns it off.  So an additive `z` reaches `2^|H|` fixed programs, not a continuum
of rank-`r` programs. -/
theorem relu_selects {H : Type*} [Fintype H] [DecidableEq H] (U : H → V → ℝ) (h : H → ℝ)
    (B : ℝ) (hB : ∀ j, h j ≤ B) (S : Finset H) :
    ∑ j, max (h j + (if j ∈ S then 0 else -B)) 0 • U j = ∑ j ∈ S, max (h j) 0 • U j := by
  rw [← Finset.sum_subset (Finset.subset_univ S)]
  · exact Finset.sum_congr rfl fun j hj => by simp [hj]
  · intro j _ hj
    have : h j + -B ≤ 0 := by linarith [hB j]
    simp [hj, max_eq_right this]

end VectorVsProgram

/-! ## 2. Capacity of a program -/

section Capacity

variable {V n : Type*} [Fintype n]

/-- **Exact capacity, upper side.**  Orthonormal keys `k`, any targets `δ`: the Hebbian store
`Σ_i δ_i k_iᵀ` has rank `≤ r` and returns `δ_j` at `k_j`. -/
theorem hebbian_exact {r : ℕ} (δ : Fin r → V → ℝ) (k : Fin r → n → ℝ)
    (hk : ∀ i j, k i ⬝ᵥ k j = if i = j then 1 else 0) (j : Fin r) :
    (prog δ k).rank ≤ r ∧ prog δ k *ᵥ k j = δ j := by
  refine ⟨prog_rank_le _ _, ?_⟩
  rw [prog_mulVec]
  simp [hk]

/-- **Exact capacity, lower side.**  `r + 1` contexts (ANY vectors, no orthonormality) whose
required outputs are distinct one-hot vectors force rank `≥ r + 1`. -/
theorem rank_lower [Finite V] [DecidableEq V] {r : ℕ} (ΔW : Matrix V n ℝ) (k : Fin (r + 1) → n → ℝ)
    (b : Fin (r + 1) → V) (hb : Function.Injective b) (h : ∀ i, ΔW *ᵥ k i = e (b i)) :
    r + 1 ≤ ΔW.rank := by
  have := Fintype.ofFinite V
  set K : Matrix n (Fin (r + 1)) ℝ := Matrix.of fun x i => k i x
  set B : Matrix V (Fin (r + 1)) ℝ := Matrix.of fun v i => e (b i) v
  have hWK : ΔW * K = B := by
    ext v i
    have := congrFun (h i) v
    simpa [K, B, mul_apply, mulVec, dotProduct] using this
  have hBB : Bᵀ * B = 1 := by
    ext i j
    simp only [B, mul_apply, transpose_apply, of_apply, one_apply]
    have : ∑ x, e (b i) x * e (b j) x = e (b i) ⬝ᵥ e (b j) := rfl
    rw [this, e_dot]
    by_cases hij : i = j
    · subst hij; simp [e]
    · have : b i ≠ b j := fun h => hij (hb h)
      simp [e, this, hij]
  have h1 : (Bᵀ * B).rank ≤ B.rank := rank_mul_le_right _ _
  rw [hBB, rank_one, Fintype.card_fin, ← hWK] at h1
  exact h1.trans (rank_mul_le_left _ _)

/-- **Argmax capacity: rank 2 realises any number of transitions.**  Orthonormal keys
`k_1..k_M`, any targets `b_j`, an injective score `t : V → ℝ`.  The rank-2 program with
values `2t` and `-t²` and keys `Σ_i t(b_i) k_i`, `Σ_i k_i` gives the logit
`t(b_j)² - (t_v - t(b_j))²` at `k_j`, strictly largest at `v = b_j`. -/
theorem rank2_argmax_any {M : ℕ} (t : V → ℝ) (ht : Function.Injective t) (k : Fin M → n → ℝ)
    (hk : ∀ i j, k i ⬝ᵥ k j = if i = j then 1 else 0) (b : Fin M → V) :
    ∃ ΔW : Matrix V n ℝ, ΔW.rank ≤ 2 ∧ ∀ j, StrictArgmax (ΔW *ᵥ k j) (b j) := by
  refine ⟨prog ![fun v => 2 * t v, fun v => -(t v) ^ 2] ![∑ i, t (b i) • k i, ∑ i, k i],
    prog_rank_le _ _, fun j => ?_⟩
  have hd1 : (∑ i, t (b i) • k i) ⬝ᵥ k j = t (b j) := by
    simp [sum_dotProduct, smul_dotProduct, hk]
  have hd2 : (∑ i, k i) ⬝ᵥ k j = 1 := by
    simp [sum_dotProduct, hk]
  intro v hv
  simp only [prog_mulVec, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, hd1, hd2,
    Pi.add_apply, Pi.smul_apply, smul_eq_mul, one_mul]
  have h0 : t v - t (b j) ≠ 0 := sub_ne_zero.2 fun h => hv (ht h)
  have := lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 h0))
  nlinarith

/-- **Crosstalk of the Hebbian store.**  Unit keys with pairwise overlaps `|k_i·k_j| ≤ μ`:
the logit error at key `k_j` on token `v` is at most `μ Σ_{i≠j} |δ_i v|`. -/
theorem crosstalk {r : ℕ} (δ : Fin r → V → ℝ) (k : Fin r → n → ℝ) {μ : ℝ}
    (hunit : ∀ i, k i ⬝ᵥ k i = 1) (hμ : ∀ i j, i ≠ j → |k i ⬝ᵥ k j| ≤ μ) (j : Fin r) (v : V) :
    |(prog δ k *ᵥ k j) v - δ j v| ≤ μ * ∑ i ∈ univ.erase j, |δ i v| := by
  rw [prog_mulVec, Finset.sum_apply, ← Finset.add_sum_erase _ _ (mem_univ j)]
  simp only [Pi.smul_apply, smul_eq_mul, hunit, one_mul, add_sub_cancel_left]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i hi => ?_
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_right (hμ i j (Finset.ne_of_mem_erase hi)) (abs_nonneg _)

/-- **Distinct one-hot targets need only `μ < 1`.**  With an injective target map, the
Hebbian store `Σ_i e_{b_i} k_iᵀ` on unit keys whose overlaps are `≤ μ < 1` makes `b_j` the
strict argmax at `k_j`, for ANY number of keys (more keys than dimensions included).  The
margin is `1 - μ`: spreading keys buys margin, not count. -/
theorem hebbian_argmax_distinct [DecidableEq V] {r : ℕ} (b : Fin r → V)
    (hb : Function.Injective b) (k : Fin r → n → ℝ) (hunit : ∀ i, k i ⬝ᵥ k i = 1) {μ : ℝ}
    (hμ1 : μ < 1) (hμ : ∀ i j, i ≠ j → k i ⬝ᵥ k j ≤ μ) (j : Fin r) :
    StrictArgmax (prog (fun i => e (b i)) k *ᵥ k j) (b j) := by
  have hval : ∀ v, (prog (fun i => e (b i)) k *ᵥ k j) v =
      ∑ i, (k i ⬝ᵥ k j) * (if v = b i then 1 else 0) := by
    intro v
    rw [prog_mulVec, Finset.sum_apply]
    exact Finset.sum_congr rfl fun i _ => by simp [e, Pi.single_apply]
  have hbj : (prog (fun i => e (b i)) k *ᵥ k j) (b j) = 1 := by
    rw [hval, Finset.sum_eq_single j]
    · simp [hunit]
    · intro i _ hij
      have : b j ≠ b i := fun h => hij (hb h).symm
      simp [this]
    · intro h; exact absurd (mem_univ j) h
  intro v hv
  rw [hbj, hval]
  by_cases hex : ∃ i, b i = v
  · obtain ⟨i, rfl⟩ := hex
    have hij : i ≠ j := fun h => hv (h ▸ rfl)
    rw [Finset.sum_eq_single i]
    · simpa using lt_of_le_of_lt (hμ i j hij) hμ1
    · intro i' _ hi'
      have : b i ≠ b i' := fun h => hi' (hb h).symm
      simp [this]
    · intro h; exact absurd (mem_univ i) h
  · push Not at hex
    rw [Finset.sum_eq_zero fun i _ => by simp [Ne.symm (hex i)]]
    exact one_pos

/-- **A pseudo-inverse write is exact on any linearly independent keys.**  `K` holds the keys
as columns, `D` the targets.  If `KᵀK` is invertible (the keys are independent), the store
`D (KᵀK)⁻¹ Kᵀ` returns `D` on `K`: no spread condition. -/
theorem pinv_exact {r : ℕ} (K : Matrix n (Fin r) ℝ) (D : Matrix V (Fin r) ℝ)
    (hK : IsUnit (Kᵀ * K).det) : (D * (Kᵀ * K)⁻¹ * Kᵀ) * K = D := by
  rw [Matrix.mul_assoc, Matrix.mul_assoc, nonsing_inv_mul _ hK, Matrix.mul_one]

end Capacity

/-! ## 3. Auto-association gives a pass no job -/

section AutoAssoc

variable {d : Type*} [Fintype d]

/-- The projector store `Σ_i k_i k_iᵀ`. -/
def projStore {r : ℕ} (k : Fin r → d → ℝ) : Matrix d d ℝ := ∑ i, vecMulVec (k i) (k i)

theorem projStore_mulVec {r : ℕ} (k : Fin r → d → ℝ) (x : d → ℝ) :
    projStore k *ᵥ x = ∑ i, (k i ⬝ᵥ x) • k i := by
  rw [projStore, sum_mulVec]
  simp_rw [vecMulVec_mulVec']

/-- **A projector store: the second pass returns the first pass.** -/
theorem proj_second_pass {r : ℕ} (k : Fin r → d → ℝ)
    (hk : ∀ i j, k i ⬝ᵥ k j = if i = j then 1 else 0) (x : d → ℝ) :
    projStore k *ᵥ (projStore k *ᵥ x) = projStore k *ᵥ x := by
  rw [projStore_mulVec k (projStore k *ᵥ x), projStore_mulVec]
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 1
  simp [dotProduct_sum, dotProduct_smul, hk]

theorem proj_iterate {r : ℕ} (k : Fin r → d → ℝ)
    (hk : ∀ i j, k i ⬝ᵥ k j = if i = j then 1 else 0) (x : d → ℝ) :
    ∀ t, (fun y => projStore k *ᵥ y)^[t + 1] x = projStore k *ᵥ x
  | 0 => rfl
  | t + 1 => by
    rw [Function.iterate_succ_apply', proj_iterate k hk x t, proj_second_pass k hk]

/-- Softmax weight of the first of two scores. -/
noncomputable def p1 (a b : ℝ) : ℝ := Real.exp a / (Real.exp a + Real.exp b)

/-- Softmax weight of the second of two scores. -/
noncomputable def p2 (a b : ℝ) : ℝ := Real.exp b / (Real.exp a + Real.exp b)

theorem p1_add_p2 (a b : ℝ) : p1 a b + p2 a b = 1 := by
  rw [p1, p2, ← add_div, div_self (by positivity)]

theorem p1_sub_p2 (a b : ℝ) : p1 a b - p2 a b = Real.tanh ((a - b) / 2) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, p1, p2]
  have ha : Real.exp a = Real.exp ((a + b) / 2) * Real.exp ((a - b) / 2) := by
    rw [← Real.exp_add]; ring_nf
  have hb : Real.exp b = Real.exp ((a + b) / 2) * Real.exp (-((a - b) / 2)) := by
    rw [← Real.exp_add]; ring_nf
  rw [ha, hb]
  have h1 : 0 < Real.exp ((a + b) / 2) := Real.exp_pos _
  have h2 : 0 < Real.exp ((a - b) / 2) := Real.exp_pos _
  have h3 : 0 < Real.exp (-((a - b) / 2)) := Real.exp_pos _
  field_simp

/-- One modern-Hopfield update over two patterns: `ξ' = X softmax(β Xᵀ ξ)`. -/
noncomputable def hstep2 (β : ℝ) (x₁ x₂ ξ : d → ℝ) : d → ℝ :=
  p1 (β * (x₁ ⬝ᵥ ξ)) (β * (x₂ ⬝ᵥ ξ)) • x₁ + p2 (β * (x₁ ⬝ᵥ ξ)) (β * (x₂ ⬝ᵥ ξ)) • x₂

/-- The overlap margin toward the first pattern. -/
def mg (x₁ x₂ ξ : d → ℝ) : ℝ := x₁ ⬝ᵥ ξ - x₂ ⬝ᵥ ξ

section Two

variable {x₁ x₂ : d → ℝ} (h11 : x₁ ⬝ᵥ x₁ = 1) (h22 : x₂ ⬝ᵥ x₂ = 1) (h12 : x₁ ⬝ᵥ x₂ = 0)
include h11 h22 h12

theorem span2_dot (α γ α' γ' : ℝ) :
    (α • x₁ + γ • x₂) ⬝ᵥ (α' • x₁ + γ' • x₂) = α * α' + γ * γ' := by
  have h21 : x₂ ⬝ᵥ x₁ = 0 := by rw [dotProduct_comm]; exact h12
  simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, h11, h22, h12,
    h21, smul_eq_mul]
  ring

omit h22 in
theorem dot1 (α γ : ℝ) : x₁ ⬝ᵥ (α • x₁ + γ • x₂) = α := by
  simp only [dotProduct_add, dotProduct_smul, h11, h12, smul_eq_mul]
  ring

omit h11 in
theorem dot2 (α γ : ℝ) : x₂ ⬝ᵥ (α • x₁ + γ • x₂) = γ := by
  have h21 : x₂ ⬝ᵥ x₁ = 0 := by rw [dotProduct_comm]; exact h12
  simp only [dotProduct_add, dotProduct_smul, h22, h21, smul_eq_mul]
  ring

/-- **One update maps the margin `Δ ↦ tanh(βΔ/2)`, exactly.** -/
theorem hstep2_margin (β : ℝ) (ξ : d → ℝ) :
    mg x₁ x₂ (hstep2 β x₁ x₂ ξ) = Real.tanh (β * mg x₁ x₂ ξ / 2) := by
  rw [mg, hstep2, dot1 h11 h12, dot2 h22 h12, p1_sub_p2, mg]
  congr 1
  ring

/-- **The squared error after one update is `(1 - Δ')²/2`**, `Δ'` the new margin. -/
theorem hstep2_err (β : ℝ) (ξ : d → ℝ) :
    (hstep2 β x₁ x₂ ξ - x₁) ⬝ᵥ (hstep2 β x₁ x₂ ξ - x₁) =
      (1 - mg x₁ x₂ (hstep2 β x₁ x₂ ξ)) ^ 2 / 2 := by
  set P := p1 (β * (x₁ ⬝ᵥ ξ)) (β * (x₂ ⬝ᵥ ξ))
  set R := p2 (β * (x₁ ⬝ᵥ ξ)) (β * (x₂ ⬝ᵥ ξ))
  have hPR : P + R = 1 := p1_add_p2 _ _
  have hs : hstep2 β x₁ x₂ ξ - x₁ = (P - 1) • x₁ + R • x₂ := by
    rw [hstep2, sub_smul, one_smul]; abel
  have hm : mg x₁ x₂ (hstep2 β x₁ x₂ ξ) = P - R := by
    rw [mg, hstep2, dot1 h11 h12, dot2 h22 h12]
  rw [hs, span2_dot h11 h22 h12, hm]
  have : P = 1 - R := by linarith
  rw [this]
  ring

/-- **After `t` updates the margin is the `t`-fold iterate of `Δ ↦ tanh(βΔ/2)`.** -/
theorem hstep2_iterate (β : ℝ) (ξ : d → ℝ) :
    ∀ t, mg x₁ x₂ ((hstep2 β x₁ x₂)^[t] ξ) = (fun Δ => Real.tanh (β * Δ / 2))^[t] (mg x₁ x₂ ξ)
  | 0 => rfl
  | t + 1 => by
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply',
      hstep2_margin h11 h22 h12, hstep2_iterate β ξ t]

/-- **One update leaves margin deficit at most `2 exp(-βΔ₀)`.** -/
theorem hstep2_err_bound (β : ℝ) (ξ : d → ℝ) :
    1 - mg x₁ x₂ (hstep2 β x₁ x₂ ξ) ≤ 2 * Real.exp (-(β * mg x₁ x₂ ξ)) := by
  have key : Real.tanh (β * mg x₁ x₂ ξ / 2) =
      p1 (β * (x₁ ⬝ᵥ ξ)) (β * (x₂ ⬝ᵥ ξ)) - p2 (β * (x₁ ⬝ᵥ ξ)) (β * (x₂ ⬝ᵥ ξ)) := by
    rw [p1_sub_p2, mg]; congr 1; ring
  rw [hstep2_margin h11 h22 h12, key]
  · have hPR := p1_add_p2 (β * (x₁ ⬝ᵥ ξ)) (β * (x₂ ⬝ᵥ ξ))
    have hle : p2 (β * (x₁ ⬝ᵥ ξ)) (β * (x₂ ⬝ᵥ ξ)) ≤ Real.exp (-(β * mg x₁ x₂ ξ)) := by
      rw [p2, mg, show -(β * (x₁ ⬝ᵥ ξ - x₂ ⬝ᵥ ξ)) = β * (x₂ ⬝ᵥ ξ) - β * (x₁ ⬝ᵥ ξ) by ring,
        Real.exp_sub]
      exact div_le_div_of_nonneg_left (Real.exp_pos _).le (Real.exp_pos _)
        (le_add_of_nonneg_right (Real.exp_pos _).le)
    linarith

/-- **The second pass gains at most what the first pass left: `2 exp(-βΔ₀)` in margin.**
This vanishes as `β → ∞` at fixed initial margin `Δ₀ > 0`. -/
theorem second_pass_gain_le (β : ℝ) (ξ : d → ℝ) :
    mg x₁ x₂ (hstep2 β x₁ x₂ (hstep2 β x₁ x₂ ξ)) - mg x₁ x₂ (hstep2 β x₁ x₂ ξ) ≤
      2 * Real.exp (-(β * mg x₁ x₂ ξ)) := by
  have h1 := hstep2_err_bound h11 h22 h12 β ξ
  have h2 : mg x₁ x₂ (hstep2 β x₁ x₂ (hstep2 β x₁ x₂ ξ)) < 1 := by
    rw [hstep2_margin h11 h22 h12]; exact Real.tanh_lt_one _
  linarith

end Two

section HopfieldN

variable {N : ℕ}

/-- Softmax weights. -/
noncomputable def sw (z : Fin N → ℝ) (i : Fin N) : ℝ := Real.exp (z i) / ∑ j, Real.exp (z j)

theorem sw_nonneg (z : Fin N → ℝ) (i : Fin N) : 0 ≤ sw z i :=
  div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)

theorem sw_sum (z : Fin N → ℝ) (a : Fin N) : ∑ i, sw z i = 1 := by
  have hpos : 0 < ∑ j, Real.exp (z j) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨a, mem_univ a⟩
  simp only [sw]
  rw [← Finset.sum_div, div_self hpos.ne']

theorem sw_tail_eq (z : Fin N → ℝ) (a : Fin N) : ∑ i ∈ univ.erase a, sw z i = 1 - sw z a := by
  have := sw_sum z a
  rw [← Finset.add_sum_erase _ _ (mem_univ a)] at this
  linarith

/-- **Softmax tail.**  If every other score is at least `Δ` below score `a`, the weight off
`a` is at most `(N - 1) exp(-Δ)`. -/
theorem sw_tail_le (z : Fin N → ℝ) (a : Fin N) {Δ : ℝ} (hΔ : ∀ i, i ≠ a → z i ≤ z a - Δ) :
    1 - sw z a ≤ ((N : ℝ) - 1) * Real.exp (-Δ) := by
  have hpos : 0 < ∑ j, Real.exp (z j) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨a, mem_univ a⟩
  have hden : Real.exp (z a) ≤ ∑ j, Real.exp (z j) :=
    Finset.single_le_sum (fun j _ => (Real.exp_pos (z j)).le) (mem_univ a)
  rw [← sw_tail_eq]
  have hb : ∀ i ∈ univ.erase a, sw z i ≤ Real.exp (-Δ) := by
    intro i hi
    have hia := Finset.ne_of_mem_erase hi
    calc sw z i ≤ Real.exp (z i) / Real.exp (z a) :=
          div_le_div_of_nonneg_left (Real.exp_pos _).le (Real.exp_pos _) hden
      _ = Real.exp (z i - z a) := (Real.exp_sub _ _).symm
      _ ≤ Real.exp (-Δ) := Real.exp_le_exp.2 (by linarith [hΔ i hia])
  refine (Finset.sum_le_card_nsmul _ _ _ hb).trans (le_of_eq ?_)
  rw [Finset.card_erase_of_mem (mem_univ a), Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hN : 1 ≤ N := Nat.one_le_iff_ne_zero.2 (fun h => (h ▸ a).elim0)
  rw [Nat.cast_sub hN, Nat.cast_one]

variable {d : Type*} [Fintype d]

/-- One modern-Hopfield update over `N` patterns: `ξ' = Σ_i softmax(β x_i·ξ)_i x_i`. -/
noncomputable def hstepN (β : ℝ) (x : Fin N → d → ℝ) (ξ : d → ℝ) : d → ℝ :=
  ∑ i, sw (fun j => β * (x j ⬝ᵥ ξ)) i • x i

theorem combo_sq (x : Fin N → d → ℝ) (hk : ∀ i j, x i ⬝ᵥ x j = if i = j then 1 else 0)
    (c : Fin N → ℝ) : (∑ i, c i • x i) ⬝ᵥ (∑ i, c i • x i) = ∑ i, c i ^ 2 := by
  simp only [sum_dotProduct, dotProduct_sum, smul_dotProduct, dotProduct_smul, hk, smul_eq_mul,
    mul_ite, mul_one, mul_zero]
  exact Finset.sum_congr rfl fun i _ => by simp [Finset.sum_ite_eq', sq]

/-- **`N` orthonormal patterns: one update lands within `2 ((N-1) e^{-βΔ})²` (squared) of
the nearest pattern**, `Δ` the overlap margin of the query.  Exactly, the squared error is
`(1 - p_a)² + Σ_{i≠a} p_i² ≤ 2 (1 - p_a)²`. -/
theorem hstepN_err_le (β : ℝ) (hβ : 0 ≤ β) (x : Fin N → d → ℝ)
    (hk : ∀ i j, x i ⬝ᵥ x j = if i = j then 1 else 0) (ξ : d → ℝ) (a : Fin N) {Δ : ℝ}
    (hΔ : ∀ i, i ≠ a → x i ⬝ᵥ ξ ≤ x a ⬝ᵥ ξ - Δ) :
    (hstepN β x ξ - x a) ⬝ᵥ (hstepN β x ξ - x a) ≤
      2 * (((N : ℝ) - 1) * Real.exp (-(β * Δ))) ^ 2 := by
  set z : Fin N → ℝ := fun j => β * (x j ⬝ᵥ ξ)
  set p := sw z
  have hxa : x a = ∑ i, (if i = a then (1 : ℝ) else 0) • x i := by
    simp [ite_smul, Finset.sum_ite_eq']
  have hdiff : hstepN β x ξ - x a = ∑ i, (p i - if i = a then 1 else 0) • x i := by
    rw [hstepN, hxa, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => (sub_smul _ _ _).symm
  rw [hdiff, combo_sq x hk, ← Finset.add_sum_erase _ _ (mem_univ a)]
  have hoff : ∑ i ∈ univ.erase a, (p i - if i = a then 1 else 0) ^ 2 =
      ∑ i ∈ univ.erase a, p i ^ 2 :=
    Finset.sum_congr rfl fun i hi => by rw [if_neg (Finset.ne_of_mem_erase hi), sub_zero]
  rw [hoff, if_pos rfl]
  have htail := sw_tail_eq z a
  have hsq : ∑ i ∈ univ.erase a, p i ^ 2 ≤ (1 - p a) ^ 2 := by
    rw [← htail, sq, Finset.sum_mul]
    refine Finset.sum_le_sum fun i hi => ?_
    rw [sq]
    exact mul_le_mul_of_nonneg_left
      (Finset.single_le_sum (fun j _ => sw_nonneg z j) hi) (sw_nonneg z i)
  have hbound : 1 - p a ≤ ((N : ℝ) - 1) * Real.exp (-(β * Δ)) :=
    sw_tail_le z a fun i hi => by
      have := hΔ i hi
      change β * (x i ⬝ᵥ ξ) ≤ β * (x a ⬝ᵥ ξ) - β * Δ
      nlinarith
  have hpa : 0 ≤ 1 - p a := by
    rw [← htail]; exact Finset.sum_nonneg fun j _ => sw_nonneg z j
  have : (1 - p a) ^ 2 ≤ (((N : ℝ) - 1) * Real.exp (-(β * Δ))) ^ 2 :=
    pow_le_pow_left₀ hpa hbound 2
  nlinarith

/-- After one update the overlap with pattern `j` is its softmax weight. -/
theorem hstepN_overlap (β : ℝ) (x : Fin N → d → ℝ)
    (hk : ∀ i j, x i ⬝ᵥ x j = if i = j then 1 else 0) (ξ : d → ℝ) (j : Fin N) :
    x j ⬝ᵥ hstepN β x ξ = sw (fun i => β * (x i ⬝ᵥ ξ)) j := by
  rw [hstepN, dotProduct_sum]
  simp only [dotProduct_smul, hk, smul_eq_mul, mul_ite, mul_one, mul_zero]
  simp

/-- **An update never changes which pattern is nearest.**  For `β > 0` and orthonormal
patterns, the order of the overlaps is the same before and after every update: the pass only
sharpens the decision the first read already made. -/
theorem hstepN_order (β : ℝ) (hβ : 0 < β) (x : Fin N → d → ℝ)
    (hk : ∀ i j, x i ⬝ᵥ x j = if i = j then 1 else 0) (ξ : d → ℝ) (i j : Fin N) :
    x i ⬝ᵥ hstepN β x ξ < x j ⬝ᵥ hstepN β x ξ ↔ x i ⬝ᵥ ξ < x j ⬝ᵥ ξ := by
  rw [hstepN_overlap β x hk, hstepN_overlap β x hk, sw, sw]
  have hpos : 0 < ∑ l, Real.exp (β * (x l ⬝ᵥ ξ)) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, mem_univ i⟩
  rw [div_lt_div_iff_of_pos_right hpos, Real.exp_lt_exp]
  exact mul_lt_mul_iff_of_pos_left hβ

end HopfieldN

end AutoAssoc

/-! ## 4. The transition store: one hop per pass, and the squaring alternative -/

section Chain

variable {d : Type*} [Fintype d]

/-- Keys `k_0..k_n` are orthonormal. -/
def OrthoUpTo (k : ℕ → d → ℝ) (n : ℕ) : Prop :=
  ∀ i ≤ n, ∀ j ≤ n, k i ⬝ᵥ k j = if i = j then 1 else 0

/-- The chain store `Σ_{i<n} k_{i+1} k_iᵀ`. -/
def chainStore (k : ℕ → d → ℝ) (n : ℕ) : Matrix d d ℝ :=
  ∑ i ∈ range n, vecMulVec (k (i + 1)) (k i)

/-- **One application is one hop.** -/
theorem chainStore_step {k : ℕ → d → ℝ} {n : ℕ} (hk : OrthoUpTo k n) {j : ℕ} (hj : j < n) :
    chainStore k n *ᵥ k j = k (j + 1) := by
  rw [chainStore, sum_mulVec]
  simp_rw [vecMulVec_mulVec']
  rw [Finset.sum_eq_single j]
  · rw [hk j hj.le j hj.le, if_pos rfl, one_smul]
  · intro i hi hij
    rw [hk i (mem_range.1 hi).le j hj.le, if_neg hij, zero_smul]
  · intro h; exact absurd (mem_range.2 hj) h

/-- **`m ≤ n` applications from `k_0` reach `k_m`.** -/
theorem chainStore_pow [DecidableEq d] {k : ℕ → d → ℝ} {n : ℕ} (hk : OrthoUpTo k n) :
    ∀ m ≤ n, (chainStore k n ^ m) *ᵥ k 0 = k m
  | 0, _ => by simp
  | m + 1, hm => by
    rw [pow_succ', ← mulVec_mulVec, chainStore_pow hk m (by omega),
      chainStore_step hk (by omega)]

/-- Basis keys of `ℝ^{Fin N}` indexed by naturals (zero past the end). -/
def bkey (N i : ℕ) : Fin N → ℝ := if h : i < N then Pi.single ⟨i, h⟩ 1 else 0

theorem bkey_dot {N i j : ℕ} (hi : i < N) (hj : j < N) :
    bkey N i ⬝ᵥ bkey N j = if i = j then 1 else 0 := by
  simp only [bkey, dif_pos hi, dif_pos hj]
  rw [single_dotProduct, one_mul, Pi.single_apply]
  simp [Fin.ext_iff]

theorem ortho_of_inj (N : ℕ) (g : ℕ → ℕ) (n : ℕ) (hg : ∀ i ≤ n, g i < N)
    (hinj : ∀ i ≤ n, ∀ j ≤ n, g i = g j → i = j) : OrthoUpTo (fun i => bkey N (g i)) n := by
  intro i hi j hj
  simp only
  rw [bkey_dot (hg i hi) (hg j hj)]
  by_cases h : i = j
  · simp [h]
  · have : g i ≠ g j := fun e => h (hinj i hi j hj e)
    simp [h, this]

/-- **Fewer than `n` applications cannot reach `k_n`.**  For `m < n` and any readout `ρ` that
is a fixed function of the state after `m` applications from `k_0`, some orthonormal chain
`k_0 → … → k_n` in `ℝ^{n+2}` makes `ρ` wrong.  The two witness chains share `k_0..k_{n-1}`
and differ at `k_n`. -/
theorem iterate_readout_lower (n m : ℕ) (hm : m < n)
    (ρ : (Fin (n + 2) → ℝ) → Fin (n + 2) → ℝ) :
    ∃ k : ℕ → Fin (n + 2) → ℝ, OrthoUpTo k n ∧ ρ ((chainStore k n ^ m) *ᵥ k 0) ≠ k n := by
  have h1 : OrthoUpTo (fun i => bkey (n + 2) (id i)) n :=
    ortho_of_inj (n + 2) id n (fun i hi => by simp; omega) (fun i _ j _ h => h)
  have h2 : OrthoUpTo (fun i => bkey (n + 2) (if i = n then n + 1 else i)) n :=
    ortho_of_inj (n + 2) (fun i => if i = n then n + 1 else i) n
      (fun i hi => by split_ifs <;> omega)
      (fun i hi j hj h => by split_ifs at h <;> omega)
  by_contra hcon
  push Not at hcon
  have e1 := hcon _ h1
  have e2 := hcon _ h2
  rw [chainStore_pow h1 m hm.le] at e1
  rw [chainStore_pow h2 m hm.le] at e2
  simp only [id, if_neg (Nat.ne_of_lt hm)] at e1 e2
  have := congrFun (e1.symm.trans e2) ⟨n, by omega⟩
  simp [bkey] at this

/-- The permutation store: `T e_j = e_{σ j}`. -/
def permStore {N : ℕ} (σ : Equiv.Perm (Fin N)) : Matrix (Fin N) (Fin N) ℝ :=
  Matrix.of fun i j => if σ j = i then 1 else 0

theorem permStore_mulVec {N : ℕ} (σ : Equiv.Perm (Fin N)) (q : Fin N → ℝ) (i : Fin N) :
    (permStore σ *ᵥ q) i = q (σ.symm i) := by
  simp only [permStore, mulVec, dotProduct, of_apply, ite_mul, one_mul, zero_mul]
  rw [Finset.sum_eq_single (σ.symm i)]
  · simp
  · intro j _ hj
    rw [if_neg]
    intro h
    exact hj (by rw [← h]; simp)
  · intro h; exact absurd (mem_univ _) h

theorem permStore_basis {N : ℕ} (σ : Equiv.Perm (Fin N)) (j : Fin N) :
    permStore σ *ᵥ e j = e (σ j) := by
  ext i
  rw [permStore_mulVec]
  simp only [e, Pi.single_apply, Equiv.symm_apply_eq]

/-- **On a key state, one application is one table lookup**; `m` applications are `m`
lookups.  Iterating the store from a key state is `Prog.hop`, so `hop_lower_bound` and
`passes_needed` (`Hops.lean`) bound every program that reads one key per application. -/
theorem permStore_pow_basis {N : ℕ} (σ : Equiv.Perm (Fin N)) (j : Fin N) :
    ∀ m, (permStore σ ^ m) *ᵥ e j = e ((⇑σ)^[m] j)
  | 0 => by simp
  | m + 1 => by
    rw [pow_succ', ← mulVec_mulVec, permStore_pow_basis σ j m, permStore_basis,
      Function.iterate_succ_apply']

/-- **One application to a superposed query reads the whole table.**  The query
`q_i = i` and an exact real readout recover `σ` from `T q` (its entries are `σ⁻¹ i`), then
compute the `n`-th hop with no further application.  So "one hop per pass" is a property of
key-like (or finite-precision) states, not of linear stores. -/
theorem one_matvec_reads_all (N n : ℕ) (x₀ : Fin N) :
    ∃ (q : Fin N → ℝ) (ρ : (Fin N → ℝ) → Fin N → ℝ),
      ∀ σ : Equiv.Perm (Fin N), ρ (permStore σ *ᵥ q) = e ((⇑σ)^[n] x₀) := by
  classical
  set q : Fin N → ℝ := fun i => ((i : ℕ) : ℝ)
  have hinj : ∀ σ τ : Equiv.Perm (Fin N), permStore σ *ᵥ q = permStore τ *ᵥ q → σ = τ := by
    intro σ τ h
    have hs : σ.symm = τ.symm := Equiv.ext fun i => Fin.ext (by
      have := congrFun h i
      simpa [permStore_mulVec, q] using this)
    simpa using congrArg Equiv.symm hs
  refine ⟨q, fun y => if h : ∃ σ : Equiv.Perm (Fin N), permStore σ *ᵥ q = y then
    e ((⇑(Classical.choose h))^[n] x₀) else 0, fun σ => ?_⟩
  have hex : ∃ τ : Equiv.Perm (Fin N), permStore τ *ᵥ q = permStore σ *ᵥ q := ⟨σ, rfl⟩
  dsimp only
  rw [dif_pos hex, hinj _ _ (Classical.choose_spec hex)]

/-- **Squaring: `t` products give the `2^t`-th power.** -/
theorem squaring_pow {M : Type*} [Monoid M] (a : M) : ∀ t, (fun b => b * b)^[t] a = a ^ (2 ^ t)
  | 0 => by simp
  | t + 1 => by
    rw [Function.iterate_succ_apply', squaring_pow a t, ← pow_add]
    congr 1
    ring

/-- **A rank-`r` store's powers live in its `r × r` core**: `(A B)^(m+1) = A (B A)^m B`. -/
theorem mul_pow_succ_eq {M : Type*} [Monoid M] (a b : M) :
    ∀ m, (a * b) ^ (m + 1) = a * (b * a) ^ m * b
  | 0 => by simp
  | m + 1 => by
    rw [pow_succ, mul_pow_succ_eq a b m, pow_succ]
    simp only [mul_assoc]

/-- Cost of iterating: `Q` queries, `n` hops, one width-`w` matrix-vector product each. -/
def iterCost (Q n w : ℕ) : ℕ := Q * n * w ^ 2

/-- Cost of squaring: `t` width-`w` matrix products, then one product per query. -/
def squareCost (Q t w : ℕ) : ℕ := t * w ^ 3 + Q * w ^ 2

/-- **The exact crossover.**  For `2^t` hops, iterating is cheaper than squaring iff
`Q (2^t - 1) < t w`. -/
theorem crossover (Q t w : ℕ) (hw : 0 < w) :
    iterCost Q (2 ^ t) w < squareCost Q t w ↔ Q * (2 ^ t - 1) < t * w := by
  obtain ⟨P, hP⟩ : ∃ P, 2 ^ t = P + 1 :=
    ⟨2 ^ t - 1, by have := Nat.one_le_two_pow (n := t); omega⟩
  rw [iterCost, squareCost, hP, Nat.add_sub_cancel]
  have e1 : Q * (P + 1) * w ^ 2 = Q * P * w ^ 2 + Q * w ^ 2 := by ring
  have e2 : t * w ^ 3 = t * w * w ^ 2 := by ring
  rw [e1, e2, Nat.add_lt_add_iff_right, Nat.mul_lt_mul_right (by positivity)]

end Chain

/-! ## 5. Nesting -/

section Nest

variable {X S : Type*}

/-- **Span hops compute token-hop spans when the table is semiconjugate.**  If
`π (f x) = F (π x)` (the span of a token's successor depends only on the token's span), then
`p` span-level hops give the span of the `p`-th token-level hop. -/
theorem span_hops (π : X → S) (f : X → X) (F : S → S) (h : ∀ x, π (f x) = F (π x)) (p : ℕ)
    (x : X) : π (f^[p] x) = F^[p] (π x) :=
  Function.Semiconj.iterate_right h p x

/-- **A span-level state suffices exactly when the hop's span depends only on the start
span.** -/
theorem span_state_suffices_iff (π : X → S) (f : X → X) (p : ℕ) :
    (∃ G : S → S, ∀ x, π (f^[p] x) = G (π x)) ↔
      ∀ x y, π x = π y → π (f^[p] x) = π (f^[p] y) := by
  classical
  constructor
  · rintro ⟨G, hG⟩ x y hxy
    rw [hG, hG, hxy]
  · intro h
    refine ⟨fun s => if hs : ∃ x, π x = s then π (f^[p] hs.choose) else s, fun x => ?_⟩
    have hs : ∃ x', π x' = π x := ⟨x, rfl⟩
    dsimp only
    rw [dif_pos hs]
    exact h _ _ hs.choose_spec.symm

/-- **One span pointer cannot follow a token table that splits a span.**  If two tokens of
one span have successors in different spans, every span-level transition is wrong on one of
them. -/
theorem span_state_fails (π : X → S) (f : X → X) {x y : X} (hxy : π x = π y)
    (hf : π (f x) ≠ π (f y)) (F : S → S) : F (π x) ≠ π (f x) ∨ F (π y) ≠ π (f y) := by
  by_contra h
  push Not at h
  exact hf (by rw [← h.1, ← h.2, hxy])

/-- The token table lifted from a span table: offset kept, span moved. -/
def lift {L : ℕ} (F : S → S) : S × Fin L → S × Fin L := fun x => (F x.1, x.2)

/-- **Two-level equals flat on lifted tables**: `p` token hops are `p` span hops, offset
kept. -/
theorem lift_iterate {L : ℕ} (F : S → S) : ∀ (p : ℕ) (x : S × Fin L),
    (lift F)^[p] x = (F^[p] x.1, x.2)
  | 0, _ => rfl
  | p + 1, x => by
    rw [Function.iterate_succ_apply', lift_iterate F p x, Function.iterate_succ_apply']
    rfl

/-- **Nesting cost.**  `M` spans of `L` tokens, `p` passes: two-level `M p + M L` against flat
`M L p`. -/
theorem nest_cost (M L p : ℕ) (hM : 0 < M) : M * p + M * L < M * L * p ↔ p + L < L * p := by
  rw [← Nat.mul_add, Nat.mul_assoc]
  exact Nat.mul_lt_mul_left hM

end Nest

end TulExploration.ThoughtProgram
