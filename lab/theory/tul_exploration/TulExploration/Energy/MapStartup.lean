/-
Copyright (c) 2026 MORPH contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: MORPH theory agent
-/
import Mathlib
import TulExploration.Energy.ThoughtAlgebra
import TulExploration.Energy.StoreDesigns

/-!
# Map start-up: what each part of a thought map learns at the start

The thought map of `StoreDesigns.lean` §2: one write is `C = I + b (s - a) aᵀ` (gate `b`, write
key `a`, source key `s`), a block is an ordered product of writes, and a read with key `q` is
`u = C q`.  A map head scores candidate `j` with `z_j = β (u · c_j)`; a plain head gives a fixed
`p_plain`; the output is `p = m p_map + (1 - m) p_plain` and the loss is `-log p(y)`.  This file
matches the toy code in `lab/thought_map_toy`.

Names: `w = m p_map(y)/p(y)` is `resp` (the map's responsibility for `y`) and
`cbar = c_y - Σ_j p_map(j) c_j` is `cbar`.  Every gradient is stated as an exact
`HasDerivAt`; a vector gradient `g` is stated as "the directional derivative along `v` is
`g · v`" (the ambient gradient, before any normalisation of the keys).

## Main results

1. `hasDerivAt_loss`: the chain rule through softmax and the mixture.  `grad_mix`:
   `∂L/∂m = -(p_map(y) - p_plain(y))/p(y)`.  `resp_bounds`, `resp_tendsto_zero`:
   `0 ≤ w ≤ m/((1-m) p_plain(y))`, so every map-side gradient is `O(m)`.
2. `grad_gate`, `grad_writeKey`, `grad_sourceKey`, `grad_readKey`: exact gradients for one
   write at any position of a block (`Lm · C · Rm`); `*_one` the one-write forms.
   `grad_gate_one_orth`: the gate gets no gradient when `a · q = 0`.
3. `pmap_add_common`, `cbar_add_common`, `dot_common`, `selection_lower`,
   `selection_nonmatch`, `read_logit_common`, `grad_gate_common`: a common part `α e` in every
   key drops out of the candidate side and enters ONLY through the selection scalar
   `a · q = α² + a' · q'`.
4. `grad_gate_block`, `grad_gate_at_zero`, `two_hop_*`: several writes; the second hop's gate
   gradient is exactly `b₁ ·` (something), so it is 0 at `b₁ = 0`.
5. `hasDerivAt_fetch`, `grad_fetch_score(_one)`: the softmax-fetch read selector.
6. `read_basis`, `read_blind`, `support_collision`, `single_key_collision`,
   `equal_weight_collision`, `weighted_read_injective`, `all_reads_determine`,
   `codeProj_injective`, `linear_decoder_dim`, `linear_decoder_tight`: what a slot must read
   to recover a block's pointer map.

Not proved here: the running-key read (design iii of item 1e) and anything about what
gradient descent does over many steps.  Plain-English summary with the start-up table:
`lab/theory/energy_tul/store_designs/MAP-STARTUP.md`.
-/

namespace TulExploration.MapStartup

open Matrix TulExploration.StoreDesigns

/-! ## 0. The model -/

section Model

variable {n ι : Type*} [Fintype n] [Fintype ι]

/-- Softmax. -/
noncomputable def smax (z : ι → ℝ) (j : ι) : ℝ := Real.exp (z j) / ∑ i, Real.exp (z i)

/-- The map head's logits: `z_j = β (u · c_j)`. -/
def logits (β : ℝ) (c : ι → n → ℝ) (u : n → ℝ) : ι → ℝ := fun j => β * (u ⬝ᵥ c j)

/-- The map head's distribution over candidates. -/
noncomputable def pmap (β : ℝ) (c : ι → n → ℝ) (u : n → ℝ) : ι → ℝ := smax (logits β c u)

/-- The output probability of `y`: `m p_map(y) + (1 - m) p_plain(y)`. -/
noncomputable def mixP (m β : ℝ) (c : ι → n → ℝ) (pp : ι → ℝ) (y : ι) (u : n → ℝ) : ℝ :=
  m * pmap β c u y + (1 - m) * pp y

/-- The loss `-log p(y)`. -/
noncomputable def loss (m β : ℝ) (c : ι → n → ℝ) (pp : ι → ℝ) (y : ι) (u : n → ℝ) : ℝ :=
  -Real.log (mixP m β c pp y u)

/-- The centred answer key `c_y - Σ_j p_map(j) c_j`. -/
noncomputable def cbar (β : ℝ) (c : ι → n → ℝ) (y : ι) (u : n → ℝ) : n → ℝ :=
  c y - ∑ j, pmap β c u j • c j

/-- The map's responsibility for `y`: `m p_map(y) / p(y)`. -/
noncomputable def resp (m β : ℝ) (c : ι → n → ℝ) (pp : ι → ℝ) (y : ι) (u : n → ℝ) : ℝ :=
  m * pmap β c u y / mixP m β c pp y u

theorem sum_exp_pos [Nonempty ι] (z : ι → ℝ) : 0 < ∑ i, Real.exp (z i) :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

theorem smax_pos [Nonempty ι] (z : ι → ℝ) (j : ι) : 0 < smax z j :=
  div_pos (Real.exp_pos _) (sum_exp_pos z)

theorem smax_le_one (z : ι → ℝ) (j : ι) : smax z j ≤ 1 := by
  have hS : 0 < ∑ i, Real.exp (z i) :=
    haveI : Nonempty ι := ⟨j⟩
    sum_exp_pos z
  rw [smax, div_le_one hS]
  exact Finset.single_le_sum (f := fun i => Real.exp (z i)) (fun i _ => (Real.exp_pos _).le)
    (Finset.mem_univ j)

theorem smax_sum [Nonempty ι] (z : ι → ℝ) : ∑ j, smax z j = 1 := by
  simp only [smax, ← Finset.sum_div]
  exact div_self (sum_exp_pos z).ne'

/-- Softmax is invariant under adding one constant to every logit. -/
theorem smax_add_const (z : ι → ℝ) (κ : ℝ) : smax (fun j => z j + κ) = smax z := by
  funext j
  simp only [smax, Real.exp_add, ← Finset.sum_mul]
  rw [mul_div_mul_right _ _ (Real.exp_pos κ).ne']

/-- The derivative of softmax along a path of logits:
`d p_j = p_j (z'_j - Σ_l p_l z'_l)`. -/
theorem hasDerivAt_smax [Nonempty ι] {z : ℝ → ι → ℝ} {z' : ι → ℝ} {t₀ : ℝ}
    (hz : ∀ j, HasDerivAt (fun t => z t j) (z' j) t₀) (j : ι) :
    HasDerivAt (fun t => smax (z t) j)
      (smax (z t₀) j * (z' j - ∑ l, smax (z t₀) l * z' l)) t₀ := by
  have he : ∀ l, HasDerivAt (fun t => Real.exp (z t l)) (Real.exp (z t₀ l) * z' l) t₀ :=
    fun l => (hz l).exp
  have hS : HasDerivAt (fun t => ∑ l, Real.exp (z t l)) (∑ l, Real.exp (z t₀ l) * z' l) t₀ :=
    HasDerivAt.fun_sum (fun l _ => he l)
  have h := (he j).div hS (sum_exp_pos (z t₀)).ne'
  have h' : HasDerivAt (fun t => smax (z t) j) _ t₀ := h
  refine h'.congr_deriv ?_
  have hS0 := (sum_exp_pos (z t₀)).ne'
  have hsum : ∑ l, smax (z t₀) l * z' l =
      (∑ l, Real.exp (z t₀ l) * z' l) / ∑ l, Real.exp (z t₀ l) := by
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun l _ => by simp only [smax]; ring
  rw [hsum]
  simp only [smax]
  field_simp

omit [Fintype ι] in
/-- The logits' derivative along a path of read vectors. -/
theorem hasDerivAt_logits {u : ℝ → n → ℝ} {u' : n → ℝ} {t₀ : ℝ} (hu : HasDerivAt u u' t₀)
    (β : ℝ) (c : ι → n → ℝ) (j : ι) :
    HasDerivAt (fun t => logits β c (u t) j) (β * (u' ⬝ᵥ c j)) t₀ := by
  have hi : ∀ i, HasDerivAt (fun t => u t i) (u' i) t₀ := hasDerivAt_pi.1 hu
  have hs : HasDerivAt (fun t => ∑ i, u t i * c j i) (∑ i, u' i * c j i) t₀ :=
    HasDerivAt.fun_sum (fun i _ => (hi i).mul_const (c j i))
  exact hs.const_mul β

/-- **The chain rule for the whole head.**  Along any path `u(t)` of the read vector, the loss
moves at rate `-(m p_map(y)/p(y)) · β · (u' · (c_y - Σ_j p_map(j) c_j))`. -/
theorem hasDerivAt_loss {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι}
    {u : ℝ → n → ℝ} {u' : n → ℝ} {t₀ : ℝ} (hu : HasDerivAt u u' t₀)
    (hp : 0 < mixP m β c pp y (u t₀)) :
    HasDerivAt (fun t => loss m β c pp y (u t))
      (-(resp m β c pp y (u t₀)) * β * (u' ⬝ᵥ cbar β c y (u t₀))) t₀ := by
  haveI : Nonempty ι := ⟨y⟩
  have hP := hasDerivAt_smax (fun j => hasDerivAt_logits hu β c j) y
  have hM := (hP.const_mul m).add_const ((1 - m) * pp y)
  have hL := (hM.log hp.ne').neg
  have hL' : HasDerivAt (fun t => loss m β c pp y (u t)) _ t₀ := hL
  refine hL'.congr_deriv ?_
  have hc : u' ⬝ᵥ cbar β c y (u t₀) =
      u' ⬝ᵥ c y - ∑ l, pmap β c (u t₀) l * (u' ⬝ᵥ c l) := by
    simp only [cbar, dotProduct_sub, dotProduct_sum, dotProduct_smul, smul_eq_mul]
  have hb : ∑ l, smax (logits β c (u t₀)) l * (β * (u' ⬝ᵥ c l)) =
      β * ∑ l, pmap β c (u t₀) l * (u' ⬝ᵥ c l) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun l _ => by simp only [pmap]; ring
  rw [hc, hb]
  simp only [resp, mixP, pmap]
  field_simp

end Model

/-! ## 1. Paths and the one-write gradients -/

section Grad

variable {n ι : Type*} [Fintype n] [Fintype ι]

omit [Fintype n] in
theorem hasDerivAt_affine_path (u0 u1 : n → ℝ) (t₀ : ℝ) :
    HasDerivAt (fun t : ℝ => u0 + t • u1) u1 t₀ := by
  rw [hasDerivAt_pi]
  intro i
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  simpa using ((hasDerivAt_id' t₀).mul_const (u1 i)).const_add (u0 i)

omit [Fintype n] in
theorem hasDerivAt_quad_path (u0 u1 u2 : n → ℝ) :
    HasDerivAt (fun t : ℝ => u0 + t • u1 + (t ^ 2) • u2) u1 0 := by
  rw [hasDerivAt_pi]
  intro i
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  have h := (((hasDerivAt_id' (0 : ℝ)).mul_const (u1 i)).const_add (u0 i)).add
    ((hasDerivAt_pow 2 (0 : ℝ)).mul_const (u2 i))
  refine h.congr_deriv ?_
  simp

/-- `M (v(t))` moves at `M v'`. -/
theorem hasDerivAt_mulVec (M : Matrix n n ℝ) {v : ℝ → n → ℝ} {v' : n → ℝ} {t₀ : ℝ}
    (hv : HasDerivAt v v' t₀) : HasDerivAt (fun t => M *ᵥ v t) (M *ᵥ v') t₀ := by
  rw [hasDerivAt_pi]
  intro i
  have hi : ∀ j, HasDerivAt (fun t => v t j) (v' j) t₀ := hasDerivAt_pi.1 hv
  exact HasDerivAt.fun_sum (fun j _ => (hi j).const_mul (M i j))

/-- **Item 1a, the mix share.** `∂L/∂m = -(p_map(y) - p_plain(y)) / p(y)`. -/
theorem grad_mix {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι} {u : n → ℝ}
    (hp : 0 < mixP m β c pp y u) :
    HasDerivAt (fun m' => loss m' β c pp y u) (-(pmap β c u y - pp y) / mixP m β c pp y u) m := by
  have h1 := ((hasDerivAt_id' m).mul_const (pmap β c u y)).add
    (((hasDerivAt_id' m).const_sub 1).mul_const (pp y))
  have h2 := (h1.log hp.ne').neg
  have h2' : HasDerivAt (fun m' => loss m' β c pp y u) _ m := h2
  refine h2'.congr_deriv ?_
  simp only [mixP, Pi.add_apply]
  ring

/-- **Item 1a, the weight.** The map's responsibility `m p_map(y)/p(y)` lies in
`[0, m / ((1 - m) p_plain(y))]`: every map-side gradient below carries it, so each is `O(m)`. -/
theorem resp_bounds {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι} {u : n → ℝ}
    (hm0 : 0 ≤ m) (hm1 : m < 1) (hq : 0 < pp y) :
    0 ≤ resp m β c pp y u ∧ resp m β c pp y u ≤ m / ((1 - m) * pp y) := by
  haveI : Nonempty ι := ⟨y⟩
  have hP0 : 0 < pmap β c u y := smax_pos _ _
  have hP1 : pmap β c u y ≤ 1 := smax_le_one _ _
  have hD : 0 < (1 - m) * pp y := mul_pos (by linarith) hq
  have hM : 0 < mixP m β c pp y u := by
    simp only [mixP]; nlinarith [mul_nonneg hm0 hP0.le]
  refine ⟨div_nonneg (mul_nonneg hm0 hP0.le) hM.le, ?_⟩
  simp only [resp]
  rw [div_le_div_iff₀ hM hD]
  simp only [mixP]
  nlinarith [mul_le_mul_of_nonneg_left hP1 (mul_nonneg hm0 hD.le), mul_nonneg hm0 hP0.le,
    mul_nonneg (mul_nonneg hm0 hm0) hP0.le]

/-- **Item 1a, the limit.** The responsibility tends to 0 with the mix share. -/
theorem resp_tendsto_zero {β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι} {u : n → ℝ}
    (hq : 0 < pp y) :
    Filter.Tendsto (fun m => resp m β c pp y u) (nhds 0) (nhds 0) := by
  have hc : ContinuousAt (fun m : ℝ => m * pmap β c u y / (m * pmap β c u y + (1 - m) * pp y))
      0 := by
    apply ContinuousAt.div (by fun_prop) (by fun_prop)
    simp only [zero_mul, sub_zero, one_mul, zero_add]
    exact hq.ne'
  simpa [resp, mixP] using hc.tendsto

/-- **Read key, any block map `M`.** `g = -w β (cbarᵀ M)`. -/
theorem grad_readKey {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι}
    (M : Matrix n n ℝ) (q v : n → ℝ) (hp : 0 < mixP m β c pp y (M *ᵥ q)) :
    HasDerivAt (fun t : ℝ => loss m β c pp y (M *ᵥ (q + t • v)))
      (((-(resp m β c pp y (M *ᵥ q)) * β) • (cbar β c y (M *ᵥ q) ᵥ* M)) ⬝ᵥ v) 0 := by
  have hpath : HasDerivAt (fun t : ℝ => M *ᵥ (q + t • v)) (M *ᵥ v) 0 :=
    hasDerivAt_mulVec M (hasDerivAt_affine_path q v 0)
  have h := hasDerivAt_loss hpath (by simpa using hp)
  simp only [zero_smul, add_zero] at h
  refine h.congr_deriv ?_
  rw [smul_dotProduct, smul_eq_mul, dotProduct_comm (M *ᵥ v), dotProduct_mulVec,
    dotProduct_comm (cbar β c y (M *ᵥ q) ᵥ* M) v]

variable [DecidableEq n]

theorem sandwich_mulVec (Lm Rm : Matrix n n ℝ) (a s q : n → ℝ) (b : ℝ) :
    (Lm * keyWrite a s b * Rm) *ᵥ q =
      Lm *ᵥ (Rm *ᵥ q) + (b * (a ⬝ᵥ (Rm *ᵥ q))) • (Lm *ᵥ (s - a)) := by
  rw [← mulVec_mulVec, ← mulVec_mulVec, keyWrite_mulVec, mulVec_add, mulVec_smul]

omit [Fintype ι] [DecidableEq n] in
theorem lmv_dot (Lm : Matrix n n ℝ) (v cb : n → ℝ) : (Lm *ᵥ v) ⬝ᵥ cb = (cb ᵥ* Lm) ⬝ᵥ v := by
  rw [dotProduct_comm, dotProduct_mulVec]

omit [Fintype ι] in
theorem vecMul_keyWrite (x a s : n → ℝ) (b : ℝ) :
    x ᵥ* keyWrite a s b = x + (b * (x ⬝ᵥ (s - a))) • a := by
  unfold keyWrite
  rw [vecMul_add, vecMul_one, vecMul_smul, vecMul_vecMulVec, smul_smul]

/-- **Write gate, any position in a block.** The block is `Lm · C(a, s, b) · Rm` and the read is
`u = (Lm C Rm) q`.  Then `∂L/∂b = -w β (a · Rm q) ((Lm (s - a)) · cbar)` with
`w = m p_map(y)/p(y)`. -/
theorem grad_gate {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι}
    (Lm Rm : Matrix n n ℝ) (a s q : n → ℝ) (b : ℝ)
    (hp : 0 < mixP m β c pp y ((Lm * keyWrite a s b * Rm) *ᵥ q)) :
    HasDerivAt (fun b' => loss m β c pp y ((Lm * keyWrite a s b' * Rm) *ᵥ q))
      (-(resp m β c pp y ((Lm * keyWrite a s b * Rm) *ᵥ q)) * β *
        ((a ⬝ᵥ (Rm *ᵥ q)) *
          ((Lm *ᵥ (s - a)) ⬝ᵥ cbar β c y ((Lm * keyWrite a s b * Rm) *ᵥ q)))) b := by
  have hpath : HasDerivAt (fun b' => (Lm * keyWrite a s b' * Rm) *ᵥ q)
      ((a ⬝ᵥ (Rm *ᵥ q)) • (Lm *ᵥ (s - a))) b := by
    have e : (fun b' => (Lm * keyWrite a s b' * Rm) *ᵥ q) =
        fun b' => Lm *ᵥ (Rm *ᵥ q) + (b' * (a ⬝ᵥ (Rm *ᵥ q))) • (Lm *ᵥ (s - a)) :=
      funext fun b' => sandwich_mulVec Lm Rm a s q b'
    rw [e]
    simpa using
      (((hasDerivAt_id' b).mul_const (a ⬝ᵥ (Rm *ᵥ q))).smul_const (Lm *ᵥ (s - a))).const_add
        (Lm *ᵥ (Rm *ᵥ q))
  refine (hasDerivAt_loss hpath hp).congr_deriv ?_
  rw [smul_dotProduct, smul_eq_mul]

/-- **Write key, any position in a block** (ambient gradient, no normalisation).  With
`r = Rm q`, the directional derivative along `v` is `g · v` for
`g = -w β b [((Lm (s - a)) · cbar) r - (a · r) (cbarᵀ Lm)]`. -/
theorem grad_writeKey {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι}
    (Lm Rm : Matrix n n ℝ) (a s q v : n → ℝ) (b : ℝ)
    (hp : 0 < mixP m β c pp y ((Lm * keyWrite a s b * Rm) *ᵥ q)) :
    HasDerivAt (fun t : ℝ => loss m β c pp y ((Lm * keyWrite (a + t • v) s b * Rm) *ᵥ q))
      (((-(resp m β c pp y ((Lm * keyWrite a s b * Rm) *ᵥ q)) * β * b) •
        (((Lm *ᵥ (s - a)) ⬝ᵥ cbar β c y ((Lm * keyWrite a s b * Rm) *ᵥ q)) • (Rm *ᵥ q) -
          (a ⬝ᵥ (Rm *ᵥ q)) • (cbar β c y ((Lm * keyWrite a s b * Rm) *ᵥ q) ᵥ* Lm))) ⬝ᵥ v) 0 := by
  set r := Rm *ᵥ q with hr
  set r1 : n → ℝ := (b * (v ⬝ᵥ r)) • (s - a) - (b * (a ⬝ᵥ r)) • v
  have hpath :
      HasDerivAt (fun t : ℝ => (Lm * keyWrite (a + t • v) s b * Rm) *ᵥ q) (Lm *ᵥ r1) 0 := by
    have e : (fun t : ℝ => (Lm * keyWrite (a + t • v) s b * Rm) *ᵥ q) =
        fun t => Lm *ᵥ (r + (b * (a ⬝ᵥ r)) • (s - a)) + t • (Lm *ᵥ r1) +
          (t ^ 2) • (Lm *ᵥ (-((b * (v ⬝ᵥ r)) • v))) := by
      funext t
      rw [sandwich_mulVec, ← mulVec_smul, ← mulVec_smul, ← mulVec_smul, ← mulVec_add,
        ← mulVec_add, ← mulVec_add]
      congr 1
      funext i
      simp only [r1, add_dotProduct, smul_dotProduct, smul_eq_mul, Pi.add_apply, Pi.smul_apply,
        Pi.sub_apply, Pi.neg_apply]
      ring
    rw [e]
    exact hasDerivAt_quad_path _ _ _
  have h := hasDerivAt_loss hpath (by simpa using hp)
  simp only [zero_smul, add_zero] at h
  refine h.congr_deriv ?_
  set cb := cbar β c y ((Lm * keyWrite a s b * Rm) *ᵥ q)
  simp only [r1, mulVec_sub, mulVec_smul, sub_dotProduct, smul_dotProduct, smul_eq_mul]
  rw [lmv_dot Lm v cb, dotProduct_comm v r]
  ring

/-- **Source key, any position in a block.** `g = -w β b (a · r) (cbarᵀ Lm)`, `r = Rm q`. -/
theorem grad_sourceKey {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι}
    (Lm Rm : Matrix n n ℝ) (a s q v : n → ℝ) (b : ℝ)
    (hp : 0 < mixP m β c pp y ((Lm * keyWrite a s b * Rm) *ᵥ q)) :
    HasDerivAt (fun t : ℝ => loss m β c pp y ((Lm * keyWrite a (s + t • v) b * Rm) *ᵥ q))
      (((-(resp m β c pp y ((Lm * keyWrite a s b * Rm) *ᵥ q)) * β * b * (a ⬝ᵥ (Rm *ᵥ q))) •
        (cbar β c y ((Lm * keyWrite a s b * Rm) *ᵥ q) ᵥ* Lm)) ⬝ᵥ v) 0 := by
  have hpath : HasDerivAt (fun t : ℝ => (Lm * keyWrite a (s + t • v) b * Rm) *ᵥ q)
      ((b * (a ⬝ᵥ (Rm *ᵥ q))) • (Lm *ᵥ v)) 0 := by
    have e : (fun t : ℝ => (Lm * keyWrite a (s + t • v) b * Rm) *ᵥ q) =
        fun t => (Lm * keyWrite a s b * Rm) *ᵥ q + t • ((b * (a ⬝ᵥ (Rm *ᵥ q))) • (Lm *ᵥ v)) := by
      funext t
      rw [sandwich_mulVec, sandwich_mulVec, add_assoc]
      congr 1
      rw [show s + t • v - a = (s - a) + t • v by abel, mulVec_add, mulVec_smul, smul_add,
        smul_comm (b * (a ⬝ᵥ (Rm *ᵥ q))) t]
    rw [e]
    exact hasDerivAt_affine_path _ _ _
  have h := hasDerivAt_loss hpath (by simpa using hp)
  simp only [zero_smul, add_zero] at h
  refine h.congr_deriv ?_
  rw [smul_dotProduct, smul_dotProduct, smul_eq_mul, smul_eq_mul, lmv_dot]
  ring

/-! ### One write (`Lm = Rm = 1`) -/

/-- **Item 1b.** One write: `∂L/∂b = -w β (a · q) ((s - a) · cbar)`. -/
theorem grad_gate_one {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι} (a s q : n → ℝ) (b : ℝ)
    (hp : 0 < mixP m β c pp y (keyWrite a s b *ᵥ q)) :
    HasDerivAt (fun b' => loss m β c pp y (keyWrite a s b' *ᵥ q))
      (-(resp m β c pp y (keyWrite a s b *ᵥ q)) * β *
        ((a ⬝ᵥ q) * ((s - a) ⬝ᵥ cbar β c y (keyWrite a s b *ᵥ q)))) b := by
  have h := grad_gate (m := m) (β := β) (c := c) (pp := pp) (y := y) 1 1 a s q b
    (by simpa using hp)
  simpa using h

/-- **Item 1b.** The gate gets no gradient when the read key is orthogonal to the write key,
whatever the other parameters. -/
theorem grad_gate_one_orth {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι} (a s q : n → ℝ)
    (b : ℝ) (hp : 0 < mixP m β c pp y (keyWrite a s b *ᵥ q)) (h : a ⬝ᵥ q = 0) :
    HasDerivAt (fun b' => loss m β c pp y (keyWrite a s b' *ᵥ q)) 0 b := by
  have := grad_gate_one (m := m) (β := β) (c := c) (pp := pp) (y := y) a s q b hp
  rw [h] at this
  simpa using this

/-- One write, write key: `g = -w β b [((s - a) · cbar) q - (a · q) cbar]`. -/
theorem grad_writeKey_one {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι} (a s q v : n → ℝ)
    (b : ℝ) (hp : 0 < mixP m β c pp y (keyWrite a s b *ᵥ q)) :
    HasDerivAt (fun t : ℝ => loss m β c pp y (keyWrite (a + t • v) s b *ᵥ q))
      (((-(resp m β c pp y (keyWrite a s b *ᵥ q)) * β * b) •
        (((s - a) ⬝ᵥ cbar β c y (keyWrite a s b *ᵥ q)) • q -
          (a ⬝ᵥ q) • cbar β c y (keyWrite a s b *ᵥ q))) ⬝ᵥ v) 0 := by
  have h := grad_writeKey (m := m) (β := β) (c := c) (pp := pp) (y := y) 1 1 a s q v b
    (by simpa using hp)
  simpa using h

/-- One write, source key: `g = -w β b (a · q) cbar`. -/
theorem grad_sourceKey_one {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι} (a s q v : n → ℝ)
    (b : ℝ) (hp : 0 < mixP m β c pp y (keyWrite a s b *ᵥ q)) :
    HasDerivAt (fun t : ℝ => loss m β c pp y (keyWrite a (s + t • v) b *ᵥ q))
      (((-(resp m β c pp y (keyWrite a s b *ᵥ q)) * β * b * (a ⬝ᵥ q)) •
        cbar β c y (keyWrite a s b *ᵥ q)) ⬝ᵥ v) 0 := by
  have h := grad_sourceKey (m := m) (β := β) (c := c) (pp := pp) (y := y) 1 1 a s q v b
    (by simpa using hp)
  simpa using h

/-- One write, read key: `g = -w β [cbar + b ((s - a) · cbar) a]`.  At `b = 0` it is
`-w β cbar`: the read key is pushed straight at the answer key, with no map involved. -/
theorem grad_readKey_one {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι} (a s q v : n → ℝ)
    (b : ℝ) (hp : 0 < mixP m β c pp y (keyWrite a s b *ᵥ q)) :
    HasDerivAt (fun t : ℝ => loss m β c pp y (keyWrite a s b *ᵥ (q + t • v)))
      (((-(resp m β c pp y (keyWrite a s b *ᵥ q)) * β) •
        (cbar β c y (keyWrite a s b *ᵥ q) +
          (b * ((s - a) ⬝ᵥ cbar β c y (keyWrite a s b *ᵥ q))) • a)) ⬝ᵥ v) 0 := by
  have h := grad_readKey (m := m) (β := β) (c := c) (pp := pp) (y := y) (keyWrite a s b) q v hp
  rw [vecMul_keyWrite, dotProduct_comm _ (s - a)] at h
  exact h

end Grad

/-! ## 2. The common part (item 1c) -/

section Common

variable {n ι : Type*} [Fintype n] [Fintype ι]

/-- Adding one vector `d` to every candidate key does not change the map head: the logits all
move by `β (u · d)` and softmax ignores a common shift. -/
theorem pmap_add_common (β : ℝ) (c : ι → n → ℝ) (d u : n → ℝ) :
    pmap β (fun j => d + c j) u = pmap β c u := by
  have h : logits β (fun j => d + c j) u = fun j => logits β c u j + β * (u ⬝ᵥ d) := by
    funext j
    simp only [logits, dotProduct_add]
    ring
  simp only [pmap, h, smax_add_const]

theorem pmap_sum [Nonempty ι] (β : ℝ) (c : ι → n → ℝ) (u : n → ℝ) : ∑ j, pmap β c u j = 1 :=
  smax_sum _

/-- The common part cancels inside `c_y - Σ_j p_map(j) c_j`. -/
theorem cbar_add_common (β : ℝ) (c : ι → n → ℝ) (d u : n → ℝ) (y : ι) :
    cbar β (fun j => d + c j) y u = cbar β c y u := by
  haveI : Nonempty ι := ⟨y⟩
  simp only [cbar, pmap_add_common, smul_add, Finset.sum_add_distrib, ← Finset.sum_smul,
    pmap_sum, one_smul]
  abel

theorem resp_add_common (m β : ℝ) (c : ι → n → ℝ) (pp : ι → ℝ) (y : ι) (d u : n → ℝ) :
    resp m β (fun j => d + c j) pp y u = resp m β c pp y u := by
  simp only [resp, mixP, pmap_add_common]

theorem loss_add_common (m β : ℝ) (c : ι → n → ℝ) (pp : ι → ℝ) (y : ι) (d u : n → ℝ) :
    loss m β (fun j => d + c j) pp y u = loss m β c pp y u := by
  simp only [loss, mixP, pmap_add_common]

/-- **Item 1c, the selection factor.** With a shared unit direction `e` and parts orthogonal to
it, `(α e + a') · (α e + q') = α² + a' · q'`. -/
theorem dot_common (α : ℝ) (e a' q' : n → ℝ) (he : e ⬝ᵥ e = 1) (ha : a' ⬝ᵥ e = 0)
    (hq : q' ⬝ᵥ e = 0) : (α • e + a') ⬝ᵥ (α • e + q') = α ^ 2 + a' ⬝ᵥ q' := by
  have hq' : e ⬝ᵥ q' = 0 := by rw [dotProduct_comm]; exact hq
  simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, he,
    ha, hq']
  ring

theorem dot_self_nonneg (x : n → ℝ) : 0 ≤ x ⬝ᵥ x :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (x i)

/-- **Item 1c, the inequality.** For unit keys that share the common part `α e`, EVERY write
key scores at least `2α² - 1` against the read key, while the matching one scores 1 and an
orthogonal-part one scores exactly `α²` (`selection_nonmatch`).  So the selection contrast
between the right writer and any other is at most `2 - 2α²`. -/
theorem selection_lower (α : ℝ) (e a' q' : n → ℝ) (he : e ⬝ᵥ e = 1) (ha : a' ⬝ᵥ e = 0)
    (hq : q' ⬝ᵥ e = 0) (hau : (α • e + a') ⬝ᵥ (α • e + a') = 1)
    (hqu : (α • e + q') ⬝ᵥ (α • e + q') = 1) :
    2 * α ^ 2 - 1 ≤ (α • e + a') ⬝ᵥ (α • e + q') := by
  rw [dot_common α e a' a' he ha ha] at hau
  rw [dot_common α e q' q' he hq hq] at hqu
  rw [dot_common α e a' q' he ha hq]
  have h := dot_self_nonneg (a' + q')
  simp only [add_dotProduct, dotProduct_add] at h
  rw [dotProduct_comm q' a'] at h
  linarith

theorem selection_nonmatch (α : ℝ) (e a' q' : n → ℝ) (he : e ⬝ᵥ e = 1) (ha : a' ⬝ᵥ e = 0)
    (hq : q' ⬝ᵥ e = 0) (h : a' ⬝ᵥ q' = 0) : (α • e + a') ⬝ᵥ (α • e + q') = α ^ 2 := by
  rw [dot_common α e a' q' he ha hq, h, add_zero]

variable [DecidableEq n]

/-- **Item 1c, the read.** The logit of every candidate's own part `c'_j ⟂ e` depends on the
common part only through `α²`: `u · c'_j = q' · c'_j + b (α² + a' · q') ((s' - a') · c'_j)`. -/
theorem read_logit_common (α b : ℝ) (e a' s' q' cj : n → ℝ) (he : e ⬝ᵥ e = 1)
    (ha : a' ⬝ᵥ e = 0) (hq : q' ⬝ᵥ e = 0) (hc : e ⬝ᵥ cj = 0) :
    (keyWrite (α • e + a') (α • e + s') b *ᵥ (α • e + q')) ⬝ᵥ cj =
      q' ⬝ᵥ cj + b * (α ^ 2 + a' ⬝ᵥ q') * ((s' - a') ⬝ᵥ cj) := by
  rw [keyWrite_mulVec, dot_common α e a' q' he ha hq,
    show α • e + s' - (α • e + a') = s' - a' by abel]
  simp only [add_dotProduct, smul_dotProduct, smul_eq_mul, hc]
  ring

/-- **Item 1c, the gate.** With every key carrying the common part `α e` (candidates
`c_j = α e + c'_j`), the gate's gradient is
`-w β (α² + a' · q') ((s' - a') · (c'_y - Σ_j p_map(j) c'_j))`, and `w`, `p_map` are those of
the candidates' own parts. -/
theorem grad_gate_common {m β : ℝ} {c' : ι → n → ℝ} {pp : ι → ℝ} {y : ι} (α b : ℝ)
    (e a' s' q' : n → ℝ) (he : e ⬝ᵥ e = 1) (ha : a' ⬝ᵥ e = 0) (hq : q' ⬝ᵥ e = 0)
    (hp : 0 < mixP m β (fun j => α • e + c' j) pp y
      (keyWrite (α • e + a') (α • e + s') b *ᵥ (α • e + q'))) :
    HasDerivAt (fun b' => loss m β (fun j => α • e + c' j) pp y
        (keyWrite (α • e + a') (α • e + s') b' *ᵥ (α • e + q')))
      (-(resp m β c' pp y (keyWrite (α • e + a') (α • e + s') b *ᵥ (α • e + q'))) * β *
        ((α ^ 2 + a' ⬝ᵥ q') *
          ((s' - a') ⬝ᵥ
            cbar β c' y (keyWrite (α • e + a') (α • e + s') b *ᵥ (α • e + q'))))) b := by
  have h := grad_gate_one (m := m) (β := β) (c := fun j => α • e + c' j) (pp := pp) (y := y)
    (α • e + a') (α • e + s') (α • e + q') b hp
  rw [resp_add_common, cbar_add_common, dot_common α e a' q' he ha hq,
    show α • e + s' - (α • e + a') = s' - a' by abel] at h
  exact h

end Common

/-! ## 3. Several writes in a block (item 1d) -/

section Block

variable {n ι : Type*} [Fintype n] [Fintype ι] [DecidableEq n]

/-- The block map of a list of writes `(a, s, b)`; the FIRST write is the LEFT factor, as in
`StoreDesigns.spanMap`. -/
def blockMat (ws : List ((n → ℝ) × (n → ℝ) × ℝ)) : Matrix n n ℝ :=
  (ws.map fun w => keyWrite w.1 w.2.1 w.2.2).prod

omit [Fintype n] in
theorem keyWrite_zero (a s : n → ℝ) : keyWrite a s 0 = 1 := by simp [keyWrite]

theorem blockMat_cons (w : (n → ℝ) × (n → ℝ) × ℝ) (ws : List ((n → ℝ) × (n → ℝ) × ℝ)) :
    blockMat (w :: ws) = keyWrite w.1 w.2.1 w.2.2 * blockMat ws := by
  simp [blockMat]

theorem blockMat_append (u v : List ((n → ℝ) × (n → ℝ) × ℝ)) :
    blockMat (u ++ v) = blockMat u * blockMat v := by
  simp [blockMat, List.prod_append]

theorem blockMat_zero : ∀ ws : List ((n → ℝ) × (n → ℝ) × ℝ), (∀ w ∈ ws, w.2.2 = 0) →
    blockMat ws = 1
  | [], _ => by simp [blockMat]
  | w :: ws, h => by
    rw [blockMat_cons, h w (by simp), keyWrite_zero,
      blockMat_zero ws (fun x hx => h x (by simp [hx])), one_mul]

theorem blockMat_split (pre post : List ((n → ℝ) × (n → ℝ) × ℝ)) (a s : n → ℝ) (b : ℝ) :
    blockMat (pre ++ (a, s, b) :: post) = blockMat pre * keyWrite a s b * blockMat post := by
  rw [blockMat_append, blockMat_cons, mul_assoc]

/-- **Item 1d, exact.** The gate of one write inside a block of any length:
`∂L/∂b_t = -w β (a_t · P_{>t} q) ((P_{<t} (s_t - a_t)) · cbar)`, where `P_{<t}` is the product
of the writes before it (left) and `P_{>t}` of those after it (right). -/
theorem grad_gate_block {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι}
    (pre post : List ((n → ℝ) × (n → ℝ) × ℝ)) (a s q : n → ℝ) (b : ℝ)
    (hp : 0 < mixP m β c pp y (blockMat (pre ++ (a, s, b) :: post) *ᵥ q)) :
    HasDerivAt (fun b' => loss m β c pp y (blockMat (pre ++ (a, s, b') :: post) *ᵥ q))
      (-(resp m β c pp y (blockMat (pre ++ (a, s, b) :: post) *ᵥ q)) * β *
        ((a ⬝ᵥ (blockMat post *ᵥ q)) *
          ((blockMat pre *ᵥ (s - a)) ⬝ᵥ cbar β c y (blockMat (pre ++ (a, s, b) :: post) *ᵥ q))))
      b := by
  simp only [blockMat_split] at hp ⊢
  exact grad_gate _ _ a s q b hp

/-- **Item 1d, at the start.** With every OTHER gate at 0 and this gate at 0, the gradient is
`-w β (a_t · q) ((s_t - a_t) · cbar)` at `u = q`: the factor `a_t · q` picks the writer. -/
theorem grad_gate_at_zero {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι}
    (pre post : List ((n → ℝ) × (n → ℝ) × ℝ)) (a s q : n → ℝ)
    (hpre : ∀ w ∈ pre, w.2.2 = 0) (hpost : ∀ w ∈ post, w.2.2 = 0)
    (hp : 0 < mixP m β c pp y q) :
    HasDerivAt (fun b' => loss m β c pp y (blockMat (pre ++ (a, s, b') :: post) *ᵥ q))
      (-(resp m β c pp y q) * β * ((a ⬝ᵥ q) * ((s - a) ⬝ᵥ cbar β c y q))) 0 := by
  have h := grad_gate_block (m := m) (β := β) (c := c) (pp := pp) (y := y) pre post a s q 0
    (by rwa [blockMat_split, blockMat_zero pre hpre, blockMat_zero post hpost, keyWrite_zero,
      one_mul, one_mul, one_mulVec])
  simp only [blockMat_split, blockMat_zero pre hpre, blockMat_zero post hpost, keyWrite_zero,
    one_mul, mul_one, one_mulVec] at h ⊢
  exact h

/-! ### Two hops: `u = C₂ C₁ q`, the answer needs write 2's key to match write 1's source -/

theorem two_hop_select (a₁ s₁ a₂ q : n → ℝ) (b₁ : ℝ) (horth : a₂ ⬝ᵥ q = 0) :
    a₂ ⬝ᵥ (keyWrite a₁ s₁ b₁ *ᵥ q) = b₁ * (a₁ ⬝ᵥ q) * (a₂ ⬝ᵥ (s₁ - a₁)) := by
  rw [keyWrite_mulVec, dotProduct_add, dotProduct_smul, horth, smul_eq_mul]
  ring

/-- **Item 1d, two hops, second-hop gate.** If the second writer's key is orthogonal to the read
key, its gate gradient is exactly `-w β b₁ (a₁ · q) (a₂ · (s₁ - a₁)) ((s₂ - a₂) · cbar)`:
proportional to the FIRST hop's gate. -/
theorem two_hop_gate {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι}
    (a₁ s₁ a₂ s₂ q : n → ℝ) (b₁ b₂ : ℝ) (horth : a₂ ⬝ᵥ q = 0)
    (hp : 0 < mixP m β c pp y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q)) :
    HasDerivAt (fun b' => loss m β c pp y ((keyWrite a₂ s₂ b' * keyWrite a₁ s₁ b₁) *ᵥ q))
      (-(resp m β c pp y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q)) * β *
        (b₁ * (a₁ ⬝ᵥ q) * (a₂ ⬝ᵥ (s₁ - a₁)) *
          ((s₂ - a₂) ⬝ᵥ cbar β c y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q)))) b₂ := by
  have h := grad_gate (m := m) (β := β) (c := c) (pp := pp) (y := y) 1 (keyWrite a₁ s₁ b₁)
    a₂ s₂ q b₂ (by simpa using hp)
  simp only [one_mul, one_mulVec] at h
  rw [two_hop_select a₁ s₁ a₂ q b₁ horth] at h
  exact h

/-- **Item 1d, two hops.** At `b₁ = 0` the second hop's gate has gradient exactly 0, for every
`b₂`. -/
theorem two_hop_gate_zero {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι}
    (a₁ s₁ a₂ s₂ q : n → ℝ) (b₂ : ℝ) (horth : a₂ ⬝ᵥ q = 0)
    (hp : 0 < mixP m β c pp y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ 0) *ᵥ q)) :
    HasDerivAt (fun b' => loss m β c pp y ((keyWrite a₂ s₂ b' * keyWrite a₁ s₁ 0) *ᵥ q))
      0 b₂ := by
  have h := two_hop_gate (m := m) (β := β) (c := c) (pp := pp) (y := y) a₁ s₁ a₂ s₂ q 0 b₂
    horth hp
  simpa using h

/-- **Item 1d, two hops, second-hop source key.** `g = -w β b₂ b₁ (a₁ · q) (a₂ · (s₁ - a₁)) cbar`:
a product of BOTH gates. -/
theorem two_hop_source2 {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι}
    (a₁ s₁ a₂ s₂ q v : n → ℝ) (b₁ b₂ : ℝ) (horth : a₂ ⬝ᵥ q = 0)
    (hp : 0 < mixP m β c pp y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q)) :
    HasDerivAt
      (fun t : ℝ => loss m β c pp y ((keyWrite a₂ (s₂ + t • v) b₂ * keyWrite a₁ s₁ b₁) *ᵥ q))
      (((-(resp m β c pp y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q)) * β * b₂ *
          (b₁ * (a₁ ⬝ᵥ q) * (a₂ ⬝ᵥ (s₁ - a₁)))) •
        cbar β c y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q)) ⬝ᵥ v) 0 := by
  have h := grad_sourceKey (m := m) (β := β) (c := c) (pp := pp) (y := y) 1 (keyWrite a₁ s₁ b₁)
    a₂ s₂ q v b₂ (by simpa using hp)
  simp only [one_mul, vecMul_one] at h
  rw [two_hop_select a₁ s₁ a₂ q b₁ horth] at h
  exact h

/-- **Item 1d, two hops, first-hop gate.** `∂L/∂b₁ = -w β (a₁ · q) [((s₁ - a₁) · cbar) +
b₂ (a₂ · (s₁ - a₁)) ((s₂ - a₂) · cbar)]`: an order-1 term that only sees the intermediate key
`s₁`, and the chain term, which carries `b₂`. -/
theorem two_hop_first_gate {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι}
    (a₁ s₁ a₂ s₂ q : n → ℝ) (b₁ b₂ : ℝ)
    (hp : 0 < mixP m β c pp y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q)) :
    HasDerivAt (fun b' => loss m β c pp y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b') *ᵥ q))
      (-(resp m β c pp y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q)) * β *
        ((a₁ ⬝ᵥ q) *
          ((s₁ - a₁) ⬝ᵥ cbar β c y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q) +
            b₂ * (a₂ ⬝ᵥ (s₁ - a₁)) *
              ((s₂ - a₂) ⬝ᵥ cbar β c y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q))))) b₁ := by
  have h := grad_gate (m := m) (β := β) (c := c) (pp := pp) (y := y) (keyWrite a₂ s₂ b₂) 1
    a₁ s₁ q b₁ (by simpa using hp)
  simp only [mul_one, one_mulVec] at h
  rw [keyWrite_mulVec, add_dotProduct, smul_dotProduct, smul_eq_mul] at h
  refine h.congr_deriv ?_
  ring

/-- **Item 1d, two hops, first-hop source key.** `g = -w β b₁ (a₁ · q) [cbar +
b₂ ((s₂ - a₂) · cbar) a₂]`: the part that turns `s₁` toward `a₂` (builds the chain) carries
`b₁ b₂`; the part that turns `s₁` straight at the answer carries only `b₁`. -/
theorem two_hop_first_source {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι}
    (a₁ s₁ a₂ s₂ q v : n → ℝ) (b₁ b₂ : ℝ)
    (hp : 0 < mixP m β c pp y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q)) :
    HasDerivAt
      (fun t : ℝ => loss m β c pp y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ (s₁ + t • v) b₁) *ᵥ q))
      (((-(resp m β c pp y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q)) * β * b₁ * (a₁ ⬝ᵥ q)) •
        (cbar β c y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q) +
          (b₂ * (cbar β c y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q) ⬝ᵥ (s₂ - a₂))) • a₂))
        ⬝ᵥ v) 0 := by
  have h := grad_sourceKey (m := m) (β := β) (c := c) (pp := pp) (y := y) (keyWrite a₂ s₂ b₂) 1
    a₁ s₁ q v b₁ (by simpa using hp)
  simp only [mul_one, one_mulVec] at h
  rw [vecMul_keyWrite] at h
  exact h

/-- **Item 1d, two hops, second-hop write key.** `g = -w β b₂ [((s₂ - a₂) · cbar) (q +
b₁ (a₁ · q) (s₁ - a₁)) - b₁ (a₁ · q) (a₂ · (s₁ - a₁)) cbar]`: the part that turns `a₂` toward
the read key `q` (a one-hop shortcut) carries `b₂`; the part toward `s₁` (the chain) carries
`b₂ b₁`. -/
theorem two_hop_writeKey2 {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι}
    (a₁ s₁ a₂ s₂ q v : n → ℝ) (b₁ b₂ : ℝ) (horth : a₂ ⬝ᵥ q = 0)
    (hp : 0 < mixP m β c pp y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q)) :
    HasDerivAt
      (fun t : ℝ => loss m β c pp y ((keyWrite (a₂ + t • v) s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q))
      (((-(resp m β c pp y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q)) * β * b₂) •
        (((s₂ - a₂) ⬝ᵥ cbar β c y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q)) •
            (q + (b₁ * (a₁ ⬝ᵥ q)) • (s₁ - a₁)) -
          (b₁ * (a₁ ⬝ᵥ q) * (a₂ ⬝ᵥ (s₁ - a₁))) •
            cbar β c y ((keyWrite a₂ s₂ b₂ * keyWrite a₁ s₁ b₁) *ᵥ q))) ⬝ᵥ v) 0 := by
  have h := grad_writeKey (m := m) (β := β) (c := c) (pp := pp) (y := y) 1 (keyWrite a₁ s₁ b₁)
    a₂ s₂ q v b₂ (by simpa using hp)
  simp only [one_mul, one_mulVec, vecMul_one] at h
  rw [two_hop_select a₁ s₁ a₂ q b₁ horth, keyWrite_mulVec] at h
  exact h

end Block

/-! ## 4. Read designs (item 1e) -/

section Fetch

variable {n ι κ : Type*} [Fintype n] [Fintype ι] [Fintype κ] [DecidableEq κ]

/-- Softmax fetch of the read key: `q = Σ_i softmax(r)_i k_i`. -/
noncomputable def fetch (k : κ → n → ℝ) (r : κ → ℝ) : n → ℝ := ∑ i, smax r i • k i

set_option linter.unusedFintypeInType false in
/-- Raising the score of token `i` moves the fetched key by `w_i (k_i - q)`. -/
theorem hasDerivAt_fetch [Nonempty κ] (k : κ → n → ℝ) (r : κ → ℝ) (i : κ) :
    HasDerivAt (fun t : ℝ => fetch k (r + t • Pi.single i 1)) (smax r i • (k i - fetch k r))
      0 := by
  set δ : κ → ℝ := Pi.single i 1 with hδ
  have hz : ∀ l, HasDerivAt (fun t : ℝ => (r + t • δ) l) (δ l) 0 := by
    intro l
    refine (((hasDerivAt_id' (0 : ℝ)).mul_const (δ l)).const_add (r l)).congr_deriv ?_
    simp
  have h : HasDerivAt (fun t : ℝ => ∑ l, smax (r + t • δ) l • k l)
      (∑ l, (smax (r + (0 : ℝ) • δ) l * (δ l - ∑ m, smax (r + (0 : ℝ) • δ) m * δ m)) • k l) 0 :=
    HasDerivAt.fun_sum (fun l _ => (hasDerivAt_smax hz l).smul_const (k l))
  simp only [zero_smul, add_zero] at h
  refine h.congr_deriv ?_
  have h1 : ∑ m, smax r m * δ m = smax r i := by simp [hδ, Pi.single_apply]
  rw [h1]
  simp only [fetch, mul_sub, sub_smul, Finset.sum_sub_distrib, smul_sub, Finset.smul_sum,
    smul_smul]
  congr 1
  · simp [hδ, Pi.single_apply]
  · exact Finset.sum_congr rfl fun l _ => by rw [mul_comm]

/-- **Item 1e(ii).** The gradient on the fetch score of token `i`:
`∂L/∂r_i = -w β w_i ((cbarᵀ M) · (k_i - q))`. -/
theorem grad_fetch_score [Nonempty κ] {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι}
    (M : Matrix n n ℝ) (k : κ → n → ℝ) (r : κ → ℝ) (i : κ)
    (hp : 0 < mixP m β c pp y (M *ᵥ fetch k r)) :
    HasDerivAt (fun t : ℝ => loss m β c pp y (M *ᵥ fetch k (r + t • Pi.single i 1)))
      (-(resp m β c pp y (M *ᵥ fetch k r)) * β *
        (smax r i * ((cbar β c y (M *ᵥ fetch k r) ᵥ* M) ⬝ᵥ (k i - fetch k r)))) 0 := by
  have hpath := hasDerivAt_mulVec M (hasDerivAt_fetch k r i)
  have h := hasDerivAt_loss hpath (by simpa using hp)
  simp only [zero_smul, add_zero] at h
  refine h.congr_deriv ?_
  rw [mulVec_smul, smul_dotProduct, smul_eq_mul, lmv_dot]

variable [DecidableEq n]

/-- **Item 1e(ii), one write.** `∂L/∂r_i = -w β w_i [cbar · (k_i - q) +
b ((s - a) · cbar) (a · (k_i - q))]`.  The term that teaches "fetch the token whose key matches
the write key" is the second: it carries the gate `b`. -/
theorem grad_fetch_score_one [Nonempty κ] {m β : ℝ} {c : ι → n → ℝ} {pp : ι → ℝ} {y : ι}
    (a s : n → ℝ) (b : ℝ) (k : κ → n → ℝ) (r : κ → ℝ) (i : κ)
    (hp : 0 < mixP m β c pp y (keyWrite a s b *ᵥ fetch k r)) :
    HasDerivAt
      (fun t : ℝ => loss m β c pp y (keyWrite a s b *ᵥ fetch k (r + t • Pi.single i 1)))
      (-(resp m β c pp y (keyWrite a s b *ᵥ fetch k r)) * β *
        (smax r i * (cbar β c y (keyWrite a s b *ᵥ fetch k r) ⬝ᵥ (k i - fetch k r) +
          b * ((s - a) ⬝ᵥ cbar β c y (keyWrite a s b *ᵥ fetch k r)) *
            (a ⬝ᵥ (k i - fetch k r))))) 0 := by
  have h := grad_fetch_score (m := m) (β := β) (c := c) (pp := pp) (y := y) (keyWrite a s b)
    k r i hp
  rw [vecMul_keyWrite, add_dotProduct, smul_dotProduct, smul_eq_mul,
    dotProduct_comm (cbar β c y (keyWrite a s b *ᵥ fetch k r)) (s - a)] at h
  refine h.congr_deriv ?_
  ring

end Fetch

/-! ## 5. What a slot must receive (item 2) -/

section Slot

open TulExploration.ThoughtAlgebra

variable {R : ℕ}

/-- A basis-key read returns ONE register's pointer: `e_zᵀ G = e_{f z}`. -/
theorem read_basis (f : Fin R → Fin R) (z : Fin R) : e z ᵥ* ptrMat ℝ f = e (f z) := by
  ext j
  simp only [vecMul, dotProduct, e]
  rw [Finset.sum_eq_single z (fun x _ hx => by simp [hx]) (by simp)]
  simp [ptrMat, Pi.single_apply, eq_comm]

/-- A read is blind to every register outside its query's support. -/
theorem read_blind (q : Fin R → ℝ) (f g : Fin R → Fin R) (i₀ : Fin R) (hq : q i₀ = 0)
    (hg : ∀ i, i ≠ i₀ → g i = f i) : q ᵥ* ptrMat ℝ g = q ᵥ* ptrMat ℝ f := by
  ext j
  simp only [vecMul, dotProduct, ptrMat, of_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases h : i = i₀
  · subst h
    simp [hq]
  · rw [hg i h]

theorem exists_ne_of_two_le (hR : 2 ≤ R) (z : Fin R) : ∃ j : Fin R, j ≠ z := by
  by_contra h
  have h' : ∀ j : Fin R, j = z := fun j => by_contra fun hj => h ⟨j, hj⟩
  have : Fintype.card (Fin R) ≤ 1 :=
    Fintype.card_le_one_iff.2 (fun a b => (h' a).trans (h' b).symm)
  simp only [Fintype.card_fin] at this
  omega

/-- **Item 2a.** Any query that misses one register (in particular any single key, when
`R ≥ 2`) gives the same read for two different block maps. -/
theorem support_collision (hR : 2 ≤ R) (q : Fin R → ℝ) (i₀ : Fin R) (hq : q i₀ = 0) :
    ∃ f g : Fin R → Fin R, f ≠ g ∧ q ᵥ* ptrMat ℝ f = q ᵥ* ptrMat ℝ g := by
  obtain ⟨j, hj⟩ := exists_ne_of_two_le hR i₀
  refine ⟨id, Function.update id i₀ j, ?_, ?_⟩
  · intro h
    have := congrFun h i₀
    simp only [id, Function.update_self] at this
    exact hj this.symm
  · exact (read_blind q id (Function.update id i₀ j) i₀ hq
      (fun i hi => by simp [Function.update_of_ne hi])).symm

/-- **Item 2a, single key.** -/
theorem single_key_collision (hR : 2 ≤ R) (z : Fin R) :
    ∃ f g : Fin R → Fin R, f ≠ g ∧ e z ᵥ* ptrMat ℝ f = e z ᵥ* ptrMat ℝ g := by
  obtain ⟨i₀, hi₀⟩ := exists_ne_of_two_le hR z
  exact support_collision hR (e z) i₀ (by simp [e, hi₀])

theorem read_perm (q : Fin R → ℝ) (σ : Equiv.Perm (Fin R)) :
    q ᵥ* ptrMat ℝ σ = fun k => q (σ.symm k) := by
  ext k
  simp only [vecMul, dotProduct, ptrMat, of_apply, mul_ite, mul_one, mul_zero]
  simp_rw [Equiv.apply_eq_iff_eq_symm_apply]
  simp

/-- **Item 2a, superposition.** A query that weighs two registers equally cannot tell the
identity map from the map that swaps them: the read returns the summed sources only. -/
theorem equal_weight_collision (q : Fin R → ℝ) (i j : Fin R) (hij : i ≠ j) (hq : q i = q j) :
    (id : Fin R → Fin R) ≠ Equiv.swap i j ∧
      q ᵥ* ptrMat ℝ id = q ᵥ* ptrMat ℝ (Equiv.swap i j) := by
  refine ⟨fun h => hij ?_, ?_⟩
  · have := congrFun h i
    simpa using this
  · rw [read_perm]
    have hid : q ᵥ* ptrMat ℝ (id : Fin R → Fin R) = q := by
      have := read_perm q (Equiv.refl (Fin R))
      simpa using this
    rw [hid]
    funext k
    rw [Equiv.symm_swap, Equiv.swap_apply_def]
    split_ifs with h1 h2
    · rw [h1, hq]
    · rw [h2, hq]
    · rfl

/-- The two-key superposition `q = e_i + e_j` collides. -/
theorem two_key_superposition_collision (i j : Fin R) (hij : i ≠ j) :
    (id : Fin R → Fin R) ≠ Equiv.swap i j ∧
      (e i + e j) ᵥ* ptrMat ℝ id = (e i + e j) ᵥ* ptrMat ℝ (Equiv.swap i j) :=
  equal_weight_collision _ i j hij (by simp [e, hij, hij.symm])

/-- **Item 2a, refutation of the general claim.** A superposition with UNEQUAL weights
`q_i = R^i` is injective on block maps (exact arithmetic): the read determines `f`. -/
theorem weighted_read_injective :
    Function.Injective
      (fun f : Fin R → Fin R => (fun i : Fin R => (R : ℝ) ^ (i : ℕ)) ᵥ* ptrMat ℝ f) := by
  have key : ∀ f : Fin R → Fin R,
      ∑ j : Fin R, ((j : ℕ) : ℝ) * ((fun i : Fin R => (R : ℝ) ^ (i : ℕ)) ᵥ* ptrMat ℝ f) j =
        ((finFunctionFinEquiv f : ℕ) : ℝ) := by
    intro f
    rw [finFunctionFinEquiv_apply]
    push_cast
    simp only [vecMul, dotProduct, ptrMat, of_apply, mul_ite, mul_one, mul_zero, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_ite_eq]
    simp [mul_comm]
  intro f g h
  have h2 := congrArg (fun v => ∑ j : Fin R, ((j : ℕ) : ℝ) * v j) h
  simp only at h2
  rw [key, key] at h2
  exact finFunctionFinEquiv.injective (Fin.ext (by exact_mod_cast h2))

/-- **Item 2b.** The `R` basis reads determine the block map. -/
theorem all_reads_determine (f g : Fin R → Fin R)
    (h : ∀ i, e i ᵥ* ptrMat ℝ f = e i ᵥ* ptrMat ℝ g) : f = g := by
  funext i
  have := congrFun (h i) (f i)
  rw [read_basis, read_basis] at this
  by_contra hne
  simp [e, hne] at this

/-- A one-number linear projection of the whole map: `P(G) = Σ_{i,j} j R^i G_{ij}`. -/
def codeProj : Matrix (Fin R) (Fin R) ℝ →ₗ[ℝ] ℝ where
  toFun G := ∑ i : Fin R, ∑ j : Fin R, (((j : ℕ) : ℝ) * (R : ℝ) ^ (i : ℕ)) * G i j
  map_add' A B := by
    simp only [Matrix.add_apply, mul_add, Finset.sum_add_distrib]
  map_smul' x A := by
    simp only [Matrix.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

/-- **Item 2c, over the reals counting gives no bound.** A linear projection to ONE number is
injective on the `R^R` block maps.  Its decoder is not linear and needs `R^R` distinguishable
levels. -/
theorem codeProj_injective :
    Function.Injective (fun f : Fin R → Fin R => codeProj (ptrMat ℝ f)) := by
  have key : ∀ f : Fin R → Fin R, codeProj (ptrMat ℝ f) = ((finFunctionFinEquiv f : ℕ) : ℝ) := by
    intro f
    rw [finFunctionFinEquiv_apply]
    push_cast
    simp only [codeProj, LinearMap.coe_mk, AddHom.coe_mk, ptrMat, of_apply, mul_ite, mul_one,
      mul_zero]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_ite_eq]
    simp
  intro f g h
  simp only [key] at h
  exact finFunctionFinEquiv.injective (Fin.ext (by exact_mod_cast h))

/-- The `R(R-1) + 1` maps used for the linear-decoder bound: all registers read register 0,
or all but register `i` do and `i` reads `j + 1`. -/
def indepMap {R' : ℕ} : Option (Fin (R' + 1) × Fin R') → (Fin (R' + 1) → Fin (R' + 1))
  | none => fun _ => 0
  | some p => Function.update (fun _ => 0) p.1 p.2.succ

theorem indepMap_entry {R' : ℕ} (x : Option (Fin (R' + 1) × Fin R')) (i : Fin (R' + 1))
    (j : Fin R') : ptrMat ℝ (indepMap x) i j.succ = if x = some (i, j) then 1 else 0 := by
  rcases x with _ | ⟨i', j'⟩
  · simp [indepMap, ptrMat, (Fin.succ_ne_zero j).symm]
  · by_cases h : i = i'
    · subst h
      simp [indepMap, ptrMat, Fin.succ_inj, eq_comm]
    · simp [indepMap, ptrMat, Function.update_of_ne h, (Fin.succ_ne_zero j).symm, Ne.symm h]

theorem indepMap_linearIndependent {R' : ℕ} :
    LinearIndependent ℝ (fun x : Option (Fin (R' + 1) × Fin R') => ptrMat ℝ (indepMap x)) := by
  rw [Fintype.linearIndependent_iff]
  intro g hg
  have hsome : ∀ p : Fin (R' + 1) × Fin R', g (some p) = 0 := by
    rintro ⟨i, j⟩
    have := congrFun (congrFun hg i) j.succ
    simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul, indepMap_entry, mul_ite,
      mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, if_true, Matrix.zero_apply] at this
    exact this
  intro x
  rcases x with _ | p
  · have := congrFun (congrFun hg 0) 0
    rw [Fintype.sum_option] at this
    simp only [hsome, zero_smul, Finset.sum_const_zero, add_zero, Matrix.smul_apply,
      smul_eq_mul, Matrix.zero_apply] at this
    simpa [indepMap, ptrMat] using this
  · exact hsome p

/-- **Item 2c, the linear-decodable bound.** If a linear projection `P` of the whole map to
`ℝ^d` admits a LINEAR decoder `D` that returns every block map, then `d ≥ R(R-1) + 1`
(stated with `R = R' + 1`). -/
theorem linear_decoder_dim {R' d : ℕ}
    (P : Matrix (Fin (R' + 1)) (Fin (R' + 1)) ℝ →ₗ[ℝ] (Fin d → ℝ))
    (D : (Fin d → ℝ) →ₗ[ℝ] Matrix (Fin (R' + 1)) (Fin (R' + 1)) ℝ)
    (hD : ∀ f, D (P (ptrMat ℝ f)) = ptrMat ℝ f) : (R' + 1) * R' + 1 ≤ d := by
  have hPF : LinearIndependent ℝ
      (P ∘ fun x : Option (Fin (R' + 1) × Fin R') => ptrMat ℝ (indepMap x)) := by
    apply LinearIndependent.of_comp D
    have : (D ∘ P ∘ fun x : Option (Fin (R' + 1) × Fin R') => ptrMat ℝ (indepMap x)) =
        fun x => ptrMat ℝ (indepMap x) := by
      funext x
      simp [hD]
    rw [show (⇑D ∘ ⇑P ∘ fun x : Option (Fin (R' + 1) × Fin R') => ptrMat ℝ (indepMap x)) =
      ⇑D ∘ (⇑P ∘ fun x => ptrMat ℝ (indepMap x)) from rfl] at this
    rw [this]
    exact indepMap_linearIndependent
  have := hPF.fintype_card_le_finrank
  simpa [Fintype.card_option, Fintype.card_prod] using this

/-- The projection that meets the bound: the `R(R-1)` entries off column 0, plus the row sum
of row 0. -/
def tightP {R' : ℕ} :
    Matrix (Fin (R' + 1)) (Fin (R' + 1)) ℝ →ₗ[ℝ] (Option (Fin (R' + 1) × Fin R') → ℝ) where
  toFun G x := Option.elim x (∑ k, G 0 k) (fun p => G p.1 p.2.succ)
  map_add' A B := by
    funext x
    rcases x with _ | p <;> simp [Finset.sum_add_distrib]
  map_smul' c A := by
    funext x
    rcases x with _ | p <;> simp [Finset.mul_sum]

/-- Its linear decoder: column 0 of row `i` is the row sum minus the other entries. -/
def tightD {R' : ℕ} :
    (Option (Fin (R' + 1) × Fin R') → ℝ) →ₗ[ℝ] Matrix (Fin (R' + 1)) (Fin (R' + 1)) ℝ where
  toFun v := Matrix.of fun i k =>
    Fin.cases (v none - ∑ j, v (some (i, j))) (fun j => v (some (i, j))) k
  map_add' v w := by
    ext i k
    refine Fin.cases ?_ (fun j => ?_) k
    · simp [Finset.sum_add_distrib]
      ring
    · simp
  map_smul' c v := by
    ext i k
    refine Fin.cases ?_ (fun j => ?_) k <;> simp [Finset.mul_sum, mul_sub]

/-- **Item 2c, the bound is tight.** A linear projection to `R(R-1) + 1` numbers with a linear
decoder that returns every block map. -/
theorem linear_decoder_tight {R' : ℕ} :
    Fintype.card (Option (Fin (R' + 1) × Fin R')) = (R' + 1) * R' + 1 ∧
      ∀ f : Fin (R' + 1) → Fin (R' + 1), tightD (tightP (ptrMat ℝ f)) = ptrMat ℝ f := by
  refine ⟨by simp [Fintype.card_option, Fintype.card_prod], fun f => ?_⟩
  ext i k
  have hrow := ptrMat_row_sum (K := ℝ) f i
  have h0 := ptrMat_row_sum (K := ℝ) f 0
  rw [Fin.sum_univ_succ] at hrow
  refine Fin.cases ?_ (fun j => ?_) k
  · simp only [tightD, tightP, LinearMap.coe_mk, AddHom.coe_mk, of_apply, Fin.cases_zero,
      Option.elim_none, Option.elim_some, h0]
    linarith
  · simp [tightD, tightP]

end Slot

end TulExploration.MapStartup

