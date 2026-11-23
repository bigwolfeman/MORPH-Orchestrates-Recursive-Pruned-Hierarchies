/-
Copyright (c) 2026 MORPH contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: MORPH theory agent (store designs, 2026-11-23)
-/
import Mathlib
import TulExploration.Energy.ThoughtAlgebra
import TulExploration.Energy.Anchors

/-!
# Which latent stores can be a thought map

A **store design** is a state type, a start state and a write rule from one token
(`Store`).  The store of a span is the fold of the write rule from the start state
(`Store.of`), built in isolation.  Every theorem here fills a cell of the decision table in
the report of 2026-11-23 (designs: slot link table, key-to-key delta map, key-to-value
matrix with Hebbian or delta write, gated delta, linear state-space state, Titans memory,
simplex-key map).

## Column A, joinable at fixed size

* `joinable_iff`, `joinable_iff_transition` : a join rule on stores exists iff the store of a
  span fixes that span's TRANSITION (what it does to every earlier store).  The store is one
  evaluation of the transition, at the start state.  The types of the join are never the
  problem.
* `join_assoc_reachable` : any join is associative on stores of spans.
* `monoidStore_joinable` : a store whose write is a product by a token element joins by the
  product (slot link table, key-to-key map, simplex-key map, every "affine pair").
* `additiveStore_joinable` : the Hebbian matrix joins by a sum.
* `not_joinable_of_silent_write` : a token that leaves the START state unchanged and changes
  some reachable state kills every join rule.  `gatedDelta_not_joinable` : every delta-rule
  or surprise-gated memory has such a token (a write of the value the empty memory already
  predicts).
* `titansStep_affine` : the Titans step on a linear memory, with decay, is an affine map of
  the weights (a gated delta rule).  `selfTarget_step_eq_keyWrite` : with the memory's own
  read at the source key as the target, the step is the key-to-key write `W * C`.
* `compAll_natDegree`, `no_bounded_degree_class` : gradient steps on a memory that is
  nonlinear in its weights (the smallest case, one tied weight, `M w k = w ^ 2 * k`) compose
  to a polynomial of degree `3 ^ n` in the start weight.  No class of bounded degree holds
  the composites.

## Columns B and F, late-call sufficiency and order

* `spanMap_read`, `spanMap_append` : with orthonormal keys and gate 1 the key-to-key product
  (earlier token on the LEFT) reads `G e_z = e_(source of z)` for EVERY copy program.
* `order_matters`, `commuting_store_fails_late_call` : a store whose writes commute cannot
  answer the late-call question (Hebbian sum).  `lastWriter_fails` : the last-writer table
  (delta rule with raw values on orthonormal keys) fails on the same pair of programs.
* `affine_finite_cube`, `diag_cube`, `diag_ssm_fails_rotation` : a diagonal linear state-space
  state with a finite set of reachable values per channel is in the same state after a
  program run three times as after one run.  A three-register rotation is not.

## Column C, capacity

* `two_way_read_needs_dim` : a linear read `G q` that tells two candidate keys apart for
  every "merge into two groups" map needs linearly independent keys: items `≤ k`.
* `keyWrite_transpose_eq_simplexWrite`, `simplexWrite_rowStochastic`, `simplex_error_adds` :
  on basis keys the delta write is stochastic for every gate in `[0, 1]`, so errors add
  (`n * ε`, every bracketing).  `keyWrite_gain_example` : on overlapping unit keys it is not,
  one write stretches a unit key to length `7 / 5`.
-/

namespace TulExploration.StoreDesigns

open Matrix TulExploration.ThoughtAlgebra TulExploration.Anchors

/-! ## 0. Stores and joins -/

section General

variable {Tok St : Type*}

/-- A store design without its read rule: start state and the write of one token. -/
structure Store (Tok St : Type*) where
  init : St
  write : St → Tok → St

/-- Write the tokens of `w`, in text order, onto the state `σ`. -/
def Store.run (D : Store Tok St) (σ : St) (w : List Tok) : St := w.foldl D.write σ

/-- The store of a span built in isolation. -/
def Store.of (D : Store Tok St) (w : List Tok) : St := D.run D.init w

theorem Store.run_append (D : Store Tok St) (σ : St) (u v : List Tok) :
    D.run σ (u ++ v) = D.run (D.run σ u) v := by
  simp [Store.run, List.foldl_append]

/-- **Joinable at fixed size.**  One rule on two stores gives the store of the concatenated
span.  The state type is the same on both sides, so the size is fixed. -/
def Joinable (D : Store Tok St) : Prop :=
  ∃ j : St → St → St, ∀ u v, D.of (u ++ v) = j (D.of u) (D.of v)

/-- A join exists iff equal stores can be swapped on both sides of a concatenation. -/
theorem joinable_iff (D : Store Tok St) :
    Joinable D ↔ ∀ u u' v v', D.of u = D.of u' → D.of v = D.of v' →
      D.of (u ++ v) = D.of (u' ++ v') := by
  constructor
  · rintro ⟨j, hj⟩ u u' v v' hu hv
    rw [hj, hj, hu, hv]
  · intro h
    classical
    refine ⟨fun a b => if hab : ∃ u v, D.of u = a ∧ D.of v = b then
        D.of (hab.choose ++ hab.choose_spec.choose) else D.init, fun u v => ?_⟩
    have hab : ∃ u' v', D.of u' = D.of u ∧ D.of v' = D.of v := ⟨u, v, rfl, rfl⟩
    simp only [dif_pos hab]
    exact h _ _ _ _ hab.choose_spec.choose_spec.1.symm hab.choose_spec.choose_spec.2.symm

/-- **The store must fix its own transition.**  A join exists iff two spans with the same
isolated store act the same way on every reachable earlier store. -/
theorem joinable_iff_transition (D : Store Tok St) :
    Joinable D ↔ ∀ v v', D.of v = D.of v' → ∀ u, D.run (D.of u) v = D.run (D.of u) v' := by
  rw [joinable_iff]
  constructor
  · intro h v v' hv u
    have := h u u v v' rfl hv
    simpa [Store.of, Store.run_append] using this
  · intro h u u' v v' hu hv
    have h1 := h v v' hv u
    show D.run D.init (u ++ v) = D.run D.init (u' ++ v')
    rw [Store.run_append, Store.run_append]
    exact h1.trans (congrArg (fun σ => D.run σ v') hu)

/-- Any join is associative on the stores of spans. -/
theorem join_assoc_reachable (D : Store Tok St) (j : St → St → St)
    (hj : ∀ u v, D.of (u ++ v) = j (D.of u) (D.of v)) (u v w : List Tok) :
    j (j (D.of u) (D.of v)) (D.of w) = j (D.of u) (j (D.of v) (D.of w)) := by
  rw [← hj, ← hj, ← hj, ← hj, List.append_assoc]

/-- **The silent write.**  A token that does nothing to the start state but changes some
reachable state rules out every join. -/
theorem not_joinable_of_silent_write (D : Store Tok St) (t : Tok)
    (hsil : D.write D.init t = D.init) (u : List Tok) (hu : D.write (D.of u) t ≠ D.of u) :
    ¬ Joinable D := by
  intro hJ
  have h := (joinable_iff_transition D).1 hJ [t] [] (by simp [Store.of, Store.run, hsil]) u
  exact hu (by simpa [Store.run] using h)

/-- A store whose state is a monoid element and whose write multiplies on the right. -/
def monoidStore {M : Type*} [Monoid M] (φ : Tok → M) : Store Tok M := ⟨1, fun σ t => σ * φ t⟩

theorem monoidStore_run {M : Type*} [Monoid M] (φ : Tok → M) (σ : M) (w : List Tok) :
    (monoidStore φ).run σ w = σ * (w.map φ).prod := by
  induction w generalizing σ with
  | nil => simp [Store.run]
  | cons t w ih =>
    show (monoidStore φ).run (σ * φ t) w = _
    rw [ih, List.map_cons, List.prod_cons, mul_assoc]

/-- **Monoid stores join by the product**, at the size of one state. -/
theorem monoidStore_joinable {M : Type*} [Monoid M] (φ : Tok → M) : Joinable (monoidStore φ) :=
  ⟨(· * ·), fun u v => by
    show (monoidStore φ).run 1 (u ++ v) = (monoidStore φ).run 1 u * (monoidStore φ).run 1 v
    simp [monoidStore_run]⟩

/-- A store whose write adds a token term (the Hebbian matrix `M += v kᵀ`). -/
def additiveStore {A : Type*} [AddCommMonoid A] (φ : Tok → A) : Store Tok A :=
  ⟨0, fun σ t => σ + φ t⟩

theorem additiveStore_run {A : Type*} [AddCommMonoid A] (φ : Tok → A) (σ : A) (w : List Tok) :
    (additiveStore φ).run σ w = σ + (w.map φ).sum := by
  induction w generalizing σ with
  | nil => simp [Store.run]
  | cons t w ih =>
    show (additiveStore φ).run (σ + φ t) w = _
    rw [ih, List.map_cons, List.sum_cons, add_assoc]

/-- **The Hebbian store joins by a sum.** -/
theorem additiveStore_joinable {A : Type*} [AddCommMonoid A] (φ : Tok → A) :
    Joinable (additiveStore φ) :=
  ⟨(· + ·), fun u v => by
    show (additiveStore φ).run 0 (u ++ v) = (additiveStore φ).run 0 u + (additiveStore φ).run 0 v
    simp [additiveStore_run]⟩

theorem additiveStore_commutes {A : Type*} [AddCommMonoid A] (φ : Tok → A) (σ : A) (a b : Tok) :
    (additiveStore φ).write ((additiveStore φ).write σ a) b =
      (additiveStore φ).write ((additiveStore φ).write σ b) a :=
  add_right_comm σ (φ a) (φ b)

/-- Commuting writes cannot see the order of two tokens. -/
theorem commuting_writes_swap (D : Store Tok St)
    (hc : ∀ σ a b, D.write (D.write σ a) b = D.write (D.write σ b) a) (a b : Tok) :
    D.of [a, b] = D.of [b, a] := hc _ _ _

/-- The scalar gated delta rule, key 1: `M ← M + β (v - M)`.  A token is the value `v`. -/
def gatedDelta (β : ℝ) : Store ℝ ℝ := ⟨0, fun M v => M + β * (v - M)⟩

/-- **The delta-rule memory alone is not joinable.**  Writing the value the empty memory
already predicts leaves it empty, and still erases what an earlier span stored. -/
theorem gatedDelta_not_joinable {β : ℝ} (hβ : β ≠ 0) : ¬ Joinable (gatedDelta β) := by
  refine not_joinable_of_silent_write (gatedDelta β) 0 (by simp [gatedDelta]) [1] ?_
  show (0 + β * (1 - 0)) + β * (0 - (0 + β * (1 - 0))) ≠ 0 + β * (1 - 0)
  intro h
  have h2 : β * β = 0 := by linarith
  exact hβ (mul_self_eq_zero.1 h2)

end General

/-! ## 1. Late-call order: which stores see `X takes Y` then `Z takes X` -/

section Order

variable {R St : Type*} [DecidableEq R]

/-- `Z takes X` then `X takes Y` against `X takes Y` then `Z takes X`: register `Z` ends on
the start value of `X` in the first program and of `Y` in the second. -/
theorem order_matters {x y z : R} (hxy : x ≠ y) (hzx : z ≠ x) :
    srcC [(z, x), (x, y)] z ≠ srcC [(x, y), (z, x)] z := by
  show copy z x (copy x y z) ≠ copy x y (copy z x z)
  simp [copy, hzx, hxy]

/-- **A commuting store fails the late-call task**, for every read rule. -/
theorem commuting_store_fails_late_call (D : Store (R × R) St)
    (hc : ∀ σ a b, D.write (D.write σ a) b = D.write (D.write σ b) a)
    {x y z : R} (hxy : x ≠ y) (hzx : z ≠ x) (rd : St → R → R) :
    ¬ ∀ p, rd (D.of p) = srcC p := by
  intro h
  have h1 := h [(z, x), (x, y)]
  have h2 := h [(x, y), (z, x)]
  rw [commuting_writes_swap D hc] at h1
  exact order_matters hxy hzx (congrFun (h1.symm.trans h2) z)

/-- The last-writer table: for each register, the NAME its last clause copied from.  This is
the delta rule with raw (unresolved) values on orthonormal keys. -/
def lastWriter : Store (R × R) (R → R) := ⟨id, fun T c => Function.update T c.1 c.2⟩

/-- **The last-writer table fails the late-call task**: it overwrites correctly, and it loses
whether the source was read before or after its own rewrite. -/
theorem lastWriter_fails {x y z : R} (hxy : x ≠ y) (hzx : z ≠ x) (rd : (R → R) → R → R) :
    ¬ ∀ p, rd ((lastWriter (R := R)).of p) = srcC p := by
  intro h
  have h1 := h [(z, x), (x, y)]
  have h2 := h [(x, y), (z, x)]
  have e : (lastWriter (R := R)).of [(z, x), (x, y)] = (lastWriter (R := R)).of [(x, y), (z, x)] := by
    show Function.update (Function.update id z x) x y = Function.update (Function.update id x y) z x
    exact Function.update_comm hzx x y id
  rw [e] at h1
  exact order_matters hxy hzx (congrFun (h1.symm.trans h2) z)

end Order

/-! ## 2. The key-to-key delta map -/

section KeyMap

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- One token's write: `C = I + b (s - a) aᵀ`. -/
def keyWrite (a s : n → ℝ) (b : ℝ) : Matrix n n ℝ := 1 + b • vecMulVec (s - a) a

/-- The basis key of an item. -/
def e (x : n) : n → ℝ := Pi.single x 1

omit [DecidableEq n] in
theorem vecMulVec_mulVec' {m : Type*} (u : m → ℝ) (v w : n → ℝ) :
    vecMulVec u v *ᵥ w = (v ⬝ᵥ w) • u := by
  ext i
  simp only [Matrix.mulVec, dotProduct, vecMulVec_apply, Pi.smul_apply, smul_eq_mul,
    Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem e_dot (x : n) (w : n → ℝ) : e x ⬝ᵥ w = w x := by
  simp [e, single_dotProduct]

/-- A read through one write: `C w = w + b (a · w) (s - a)`. -/
theorem keyWrite_mulVec (a s w : n → ℝ) (b : ℝ) :
    keyWrite a s b *ᵥ w = w + (b * (a ⬝ᵥ w)) • (s - a) := by
  unfold keyWrite
  rw [Matrix.add_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec, vecMulVec_mulVec', smul_smul]

/-- With basis keys and gate 1, one write is the copy statement on keys. -/
theorem keyWrite_basis (x y z : n) : keyWrite (e x) (e y) 1 *ᵥ e z = e (copy x y z) := by
  rw [keyWrite_mulVec, e_dot]
  by_cases h : z = x
  · subst h
    simp [e, copy]
  · have hx : e z x = 0 := by simp [e, Ne.symm h]
    simp [hx, copy, h]

/-- The span map of a copy program: the ordered product, the EARLIER clause on the LEFT. -/
def spanMap : List (n × n) → Matrix n n ℝ
  | [] => 1
  | c :: p => keyWrite (e c.1) (e c.2) 1 * spanMap p

/-- **The key-to-key map is exact on every copy program** (orthonormal keys, gate 1): the
read of key `z` is the key of the register whose start value ends in `z`.  Overwrite and
read-before-write are both right. -/
theorem spanMap_read (p : List (n × n)) (z : n) : spanMap p *ᵥ e z = e (srcC p z) := by
  induction p with
  | nil => simp [spanMap, srcC, src]
  | cons c p ih =>
    show (keyWrite (e c.1) (e c.2) 1 * spanMap p) *ᵥ e z = e (copy c.1 c.2 (srcC p z))
    rw [← Matrix.mulVec_mulVec, ih, keyWrite_basis]

/-- **Spans join by the matrix product**, earlier span on the left. -/
theorem spanMap_append (p q : List (n × n)) : spanMap (p ++ q) = spanMap p * spanMap q := by
  induction p with
  | nil => simp [spanMap]
  | cons c p ih =>
    show keyWrite (e c.1) (e c.2) 1 * spanMap (p ++ q) = keyWrite (e c.1) (e c.2) 1 * spanMap p * spanMap q
    rw [ih, Matrix.mul_assoc]

/-- The simplex-key write, row form: item `i` keeps itself with weight `1 - b α i` and takes
the source law `σ` with weight `b α i`.  `α i` is how much the write addresses item `i`. -/
def simplexWrite (α σ : n → ℝ) (b : ℝ) : Matrix n n ℝ :=
  Matrix.of fun i j => (1 - b * α i) * (if i = j then 1 else 0) + b * α i * σ j

/-- **The simplex-key write is row-stochastic for every address, source and gate.** -/
theorem simplexWrite_rowStochastic {α σ : n → ℝ} {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b ≤ 1)
    (hα : ∀ i, 0 ≤ α i ∧ α i ≤ 1) (hσ : ∀ j, 0 ≤ σ j) (hσ1 : ∑ j, σ j = 1) :
    RowStochastic (simplexWrite α σ b) := by
  have hba : ∀ i, 0 ≤ b * α i ∧ b * α i ≤ 1 := fun i =>
    ⟨mul_nonneg hb0 (hα i).1, by nlinarith [(hα i).1, (hα i).2]⟩
  refine ⟨fun i j => ?_, fun i => ?_⟩
  · simp only [simplexWrite, Matrix.of_apply]
    have h1 : 0 ≤ (1 - b * α i) * (if i = j then (1 : ℝ) else 0) := by
      split_ifs
      · linarith [(hba i).2]
      · simp
    have h2 : 0 ≤ b * α i * σ j := mul_nonneg (hba i).1 (hσ j)
    linarith
  · simp only [simplexWrite, Matrix.of_apply, Finset.sum_add_distrib, ← Finset.mul_sum, hσ1]
    simp

omit [Fintype n] in
/-- On basis keys the transpose of the delta write IS the simplex-key write. -/
theorem keyWrite_transpose_eq_simplexWrite (x y : n) (b : ℝ) :
    (keyWrite (e x) (e y) b)ᵀ = simplexWrite (e x) (e y) b := by
  ext i j
  simp only [keyWrite, simplexWrite, e, Matrix.transpose_apply, Matrix.add_apply,
    Matrix.one_apply, Matrix.smul_apply, vecMulVec_apply, Pi.sub_apply, Pi.single_apply,
    Matrix.of_apply, smul_eq_mul]
  by_cases hix : i = x
  · subst hix
    by_cases hji : j = i
    · subst hji
      by_cases hjy : j = y
      · simp [hjy]
      · simp [hjy]; ring
    · have hij : ¬ i = j := fun h => hji h.symm
      simp [hji, hij]
  · by_cases hji : j = i
    · subst hji
      simp [hix]
    · have hij : ¬ i = j := fun h => hji h.symm
      simp [hix, hji, hij]

/-- So on basis keys the delta write is stochastic for every gate in `[0, 1]`. -/
theorem keyWrite_basis_stochastic (x y : n) {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b ≤ 1) :
    RowStochastic (keyWrite (e x) (e y) b)ᵀ := by
  rw [keyWrite_transpose_eq_simplexWrite]
  refine simplexWrite_rowStochastic hb0 hb1 (fun i => ?_) (fun j => ?_) ?_
  · by_cases h : i = x <;> simp [e, h]
  · by_cases h : j = y <;> simp [e, h]
  · simp [e]

attribute [local instance] Matrix.linftyOpNormedRing in
/-- **Errors add on stochastic stores**, for every bracketing of the joins: `n` leaves, each
row within `ε` in L1, give a product within `n * ε`.  This is `stochastic_error_adds`,
restated for the leaves of this file (simplex-key writes, basis-key delta writes, slot link
tables). -/
theorem simplex_error_adds (t : ThoughtAlgebra.Tree (Matrix n n ℝ × Matrix n n ℝ)) {ε : ℝ} (hε : 0 ≤ ε)
    (h : ∀ p ∈ t.leaves, RowStochastic p.1 ∧ RowStochastic p.2 ∧
      ∀ i, ∑ j, |p.1 i j - p.2 i j| ≤ ε) :
    ∀ i, ∑ j, |(t.truth - t.learned) i j| ≤ t.leaves.length * ε :=
  stochastic_error_adds t hε h

set_option linter.unnecessarySeqFocus false in
/-- **On overlapping unit keys the delta write stretches.**  Write key `(1, 0)`, source key
`(0, 1)`, and a third unit key `(3/5, 4/5)` with overlap `3/5` on the write key: the read has
length `7/5`. -/
theorem keyWrite_gain_example :
    keyWrite ![1, 0] ![0, 1] 1 *ᵥ ![3 / 5, 4 / 5] = ![(0 : ℝ), 7 / 5] := by
  rw [keyWrite_mulVec]
  ext i
  fin_cases i <;> simp [dotProduct, Fin.sum_univ_two] <;> norm_num

end KeyMap

/-! ## 3. Capacity: a linear read needs as many dimensions as items -/

section Capacity

/-- **Items `≤ k`.**  Keys of the items in `ℝ^k`.  For a set `S` of items and two targets
`p ≠ n`, the map "items of `S` take `p`, the others take `n`" is a copy program when `p ∈ S`
and `n ∉ S`.  If for each such map SOME matrix `G` gives reads `G (key i)` that prefer the
right one of the two target keys (inner product), then the keys are linearly independent,
so there are at most `k` items.  The matrix is free: this bounds every linear store. -/
theorem two_way_read_needs_dim {ι : Type*} [Fintype ι] [DecidableEq ι] {k : ℕ}
    (key : ι → Fin k → ℝ) (hne : ∃ p n : ι, p ≠ n)
    (h : ∀ (S : Finset ι) (p n : ι), p ≠ n → (S.Nonempty → p ∈ S) → (Sᶜ.Nonempty → n ∉ S) →
      ∃ G : Matrix (Fin k) (Fin k) ℝ, ∀ i,
        (i ∈ S → key n ⬝ᵥ (G *ᵥ key i) < key p ⬝ᵥ (G *ᵥ key i)) ∧
        (i ∉ S → key p ⬝ᵥ (G *ᵥ key i) < key n ⬝ᵥ (G *ᵥ key i))) :
    Fintype.card ι ≤ k := by
  have hli : LinearIndependent ℝ key := by
    rw [Fintype.linearIndependent_iff]
    intro c hc
    by_contra hcon
    obtain ⟨i0, hi0⟩ := not_forall.1 hcon
    set S : Finset ι := Finset.univ.filter fun i => 0 < c i with hS
    have hmem : ∀ i, i ∈ S ↔ 0 < c i := fun i => by simp [hS]
    obtain ⟨p, n, hpn, hp, hn⟩ :
        ∃ p n, p ≠ n ∧ (S.Nonempty → p ∈ S) ∧ (Sᶜ.Nonempty → n ∉ S) := by
      by_cases hSn : S.Nonempty
      · by_cases hSc : Sᶜ.Nonempty
        · obtain ⟨p, hp⟩ := hSn
          obtain ⟨n, hn⟩ := hSc
          have hn' : n ∉ S := Finset.mem_compl.1 hn
          exact ⟨p, n, fun e => hn' (e ▸ hp), fun _ => hp, fun _ => hn'⟩
        · obtain ⟨p, n, hpn⟩ := hne
          refine ⟨p, n, hpn, fun _ => ?_, fun h => absurd h hSc⟩
          by_contra hp
          exact hSc ⟨p, Finset.mem_compl.2 hp⟩
      · obtain ⟨p, n, hpn⟩ := hne
        exact ⟨p, n, hpn, fun h => absurd h hSn, fun _ hn => hSn ⟨n, hn⟩⟩
    obtain ⟨G, hG⟩ := h S p n hpn hp hn
    set φ : ι → ℝ := fun i => (key p - key n) ⬝ᵥ (G *ᵥ key i) with hφ
    have hφv : ∀ i, φ i = key p ⬝ᵥ (G *ᵥ key i) - key n ⬝ᵥ (G *ᵥ key i) := fun i => by
      simp only [hφ, sub_dotProduct]
    have hsum : ∑ i, c i * φ i = 0 := by
      have : ∑ i, c i * φ i = (key p - key n) ⬝ᵥ (G *ᵥ ∑ i, c i • key i) := by
        simp only [hφ, Matrix.mulVec_sum, Matrix.mulVec_smul, dotProduct_sum, dotProduct_smul,
          smul_eq_mul]
      rw [this, hc, Matrix.mulVec_zero, dotProduct_zero]
    have hterm : ∀ i, 0 ≤ c i * φ i := fun i => by
      by_cases hci : 0 < c i
      · have := (hG i).1 ((hmem i).2 hci)
        exact mul_nonneg hci.le (by rw [hφv]; linarith)
      · have := (hG i).2 (fun hi => hci ((hmem i).1 hi))
        have h1 : c i ≤ 0 := not_lt.1 hci
        have h2 : φ i ≤ 0 := by rw [hφv]; linarith
        nlinarith
    have hpos : 0 < c i0 * φ i0 := by
      rcases lt_or_gt_of_ne hi0 with hneg | hposc
      · have := (hG i0).2 (fun hi => absurd ((hmem i0).1 hi) (not_lt.2 hneg.le))
        have h2 : φ i0 < 0 := by rw [hφv]; linarith
        nlinarith
      · have := (hG i0).1 ((hmem i0).2 hposc)
        exact mul_pos hposc (by rw [hφv]; linarith)
    have := Finset.sum_pos' (fun i _ => hterm i) ⟨i0, Finset.mem_univ _, hpos⟩
    linarith
  have := hli.fintype_card_le_finrank
  simpa using this

end Capacity

/-! ## 4. The diagonal linear state-space state -/

section Diag

theorem sum_comp_affine {a : ℝ} (b : ℝ) (ha : a ≠ 0) (V : Finset ℝ)
    (hV : ∀ v ∈ V, a * v + b ∈ V) (g : ℝ → ℝ) :
    ∑ v ∈ V, g (a * v + b) = ∑ v ∈ V, g v := by
  have hinj : Function.Injective fun v : ℝ => a * v + b := fun x y h => by
    have h' : a * x + b = a * y + b := h
    exact mul_left_cancel₀ ha (by linarith)
  have himg : V.image (fun v => a * v + b) = V :=
    Finset.eq_of_subset_of_card_le (Finset.image_subset_iff.2 hV)
      (by rw [Finset.card_image_of_injective _ hinj])
  conv_rhs => rw [← himg]
  rw [Finset.sum_image (fun x _ y _ h => hinj h)]

/-- **One channel.**  An affine map of the line that keeps a finite set `V` inside itself
satisfies `f ∘ f ∘ f = f` on `V`: on `V` it is a constant, the identity or one reflection. -/
theorem affine_finite_cube (a b : ℝ) (V : Finset ℝ) (hV : ∀ v ∈ V, a * v + b ∈ V) :
    ∀ v ∈ V, a * (a * (a * v + b) + b) + b = a * v + b := by
  intro v hv
  by_cases ha0 : a = 0
  · subst ha0; simp
  by_cases ha1 : a = 1
  · subst ha1
    have hsum := sum_comp_affine b one_ne_zero V hV id
    have h2 : ∑ w ∈ V, id (1 * w + b) = ∑ w ∈ V, id w + V.card * b := by
      simp [Finset.sum_add_distrib]
    have hcb : (V.card : ℝ) * b = 0 := by linarith
    have hc : (V.card : ℝ) ≠ 0 := by exact_mod_cast (Finset.card_pos.2 ⟨v, hv⟩).ne'
    have hb : b = 0 := (mul_eq_zero.1 hcb).resolve_left hc
    subst hb; ring
  by_cases ham : a = -1
  · subst ham; ring
  have h1a : (1 - a) ≠ 0 := sub_ne_zero.2 (Ne.symm ha1)
  obtain ⟨c, hc⟩ : ∃ c : ℝ, c = b / (1 - a) := ⟨_, rfl⟩
  have hcb : b = c * (1 - a) := by rw [hc]; field_simp
  have hfc : ∀ w : ℝ, (a * w + b) - c = a * (w - c) := fun w => by rw [hcb]; ring
  have hsum := sum_comp_affine b ha0 V hV fun w => (w - c) ^ 2
  have hscale : ∑ w ∈ V, ((a * w + b) - c) ^ 2 = a ^ 2 * ∑ w ∈ V, (w - c) ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun w _ => by rw [hfc]; ring
  have hz0 : (a ^ 2 - 1) * ∑ w ∈ V, (w - c) ^ 2 = 0 := by
    have : ∑ w ∈ V, ((a * w + b) - c) ^ 2 = ∑ w ∈ V, (w - c) ^ 2 := hsum
    linarith
  have ha2 : a ^ 2 - 1 ≠ 0 := by
    intro h
    have h' : (a - 1) * (a + 1) = 0 := by linear_combination h
    rcases mul_eq_zero.1 h' with h1 | h1
    · exact ha1 (by linarith)
    · exact ham (by linarith)
  have hz : ∑ w ∈ V, (w - c) ^ 2 = 0 := (mul_eq_zero.1 hz0).resolve_left ha2
  have hvc : (v - c) ^ 2 = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg fun w _ => sq_nonneg (w - c)).1 hz v hv
  have hv' : v - c = 0 := by simpa using hvc
  have hfix : a * v + b = v := by
    have := hfc v
    rw [hv', mul_zero] at this
    linarith
  rw [hfix, hfix, hfix]

variable {Tok ι : Type*}

/-- A diagonal linear state-space state: each channel `i` runs `h i ← a t i * h i + b t i`,
with decay and input set by the token (a selective SSM with a diagonal transition). -/
def diagStore (a b : Tok → ι → ℝ) (h0 : ι → ℝ) : Store Tok (ι → ℝ) :=
  ⟨h0, fun h t i => a t i * h i + b t i⟩

theorem diag_run_affine (a b : Tok → ι → ℝ) (h0 : ι → ℝ) (w : List Tok) :
    ∃ A B : ι → ℝ, ∀ h, (diagStore a b h0).run h w = fun i => A i * h i + B i := by
  induction w with
  | nil => exact ⟨fun _ => 1, fun _ => 0, fun h => by funext i; simp [Store.run]⟩
  | cons t w ih =>
    obtain ⟨A, B, hAB⟩ := ih
    refine ⟨fun i => A i * a t i, fun i => A i * b t i + B i, fun h => ?_⟩
    show (diagStore a b h0).run (fun i => a t i * h i + b t i) w = _
    rw [hAB]; funext i; ring

/-- **A diagonal state with finitely many values per channel cannot count to three.**  From
any state inside the value sets, a span written three times leaves the same state as the
span written once. -/
theorem diag_cube [DecidableEq ι] (a b : Tok → ι → ℝ) (h0 : ι → ℝ) (V : ι → Finset ℝ)
    (hV : ∀ t i, ∀ v ∈ V i, a t i * v + b t i ∈ V i) (h : ι → ℝ) (hh : ∀ i, h i ∈ V i)
    (w : List Tok) :
    (diagStore a b h0).run h (w ++ w ++ w) = (diagStore a b h0).run h w := by
  obtain ⟨A, B, hAB⟩ := diag_run_affine a b h0 w
  have hmem : ∀ (w : List Tok) (h : ι → ℝ), (∀ i, h i ∈ V i) →
      ∀ i, (diagStore a b h0).run h w i ∈ V i := by
    intro w
    induction w with
    | nil => intro h hh; exact hh
    | cons t w ih => intro h hh; exact ih _ (fun i => hV t i _ (hh i))
  have hA : ∀ i, ∀ v ∈ V i, A i * v + B i ∈ V i := by
    intro i v hv
    have := hmem w (Function.update h i v) (fun j => by
      rw [Function.update_apply]
      split_ifs with hj
      · subst hj; exact hv
      · exact hh j) i
    rw [hAB] at this
    simpa using this
  simp only [Store.run_append, hAB]
  funext i
  exact affine_finite_cube (A i) (B i) (V i) (hA i) (h i) (hh i)

/-- Rotate three registers through a spare one: `T takes A, A takes B, B takes C, C takes T`
(registers `A B C T` = `0 1 2 3`). -/
def rot : List (Fin 4 × Fin 4) := [(3, 0), (0, 1), (1, 2), (2, 3)]

theorem rot_cube_ne : srcC (rot ++ rot ++ rot) ≠ srcC rot := by
  intro h
  have := congrFun h 0
  revert this
  decide

/-- **A diagonal state with finitely many values per channel fails the late-call task**, for
every width, every token coding and every read rule: the rotation run three times has the
store of one run and a different map. -/
theorem diag_ssm_fails_rotation [DecidableEq ι] (a b : Fin 4 × Fin 4 → ι → ℝ) (h0 : ι → ℝ)
    (V : ι → Finset ℝ) (hV : ∀ t i, ∀ v ∈ V i, a t i * v + b t i ∈ V i)
    (h0V : ∀ i, h0 i ∈ V i) (rd : (ι → ℝ) → Fin 4 → Fin 4) :
    ¬ ∀ p, rd ((diagStore a b h0).of p) = srcC p := by
  intro h
  have e' : (diagStore a b h0).of (rot ++ rot ++ rot) = (diagStore a b h0).of rot :=
    diag_cube a b h0 V hV h0 h0V rot
  have h1 := h (rot ++ rot ++ rot)
  have h2 := h rot
  rw [e'] at h1
  exact rot_cube_ne (h1.symm.trans h2)

end Diag

/-! ## 5. Titans-style memories: a gradient step on the weights -/

section Titans

variable {m n : Type*} [Fintype n] [DecidableEq n]

/-- One Titans step on a LINEAR memory `M(k) = W k` with loss `½ ‖W k - v‖²`: decay `α`,
step `θ`, no momentum.  The gradient is `(W k - v) kᵀ`. -/
def titansStep (α θ : ℝ) (W : Matrix m n ℝ) (k : n → ℝ) (v : m → ℝ) : Matrix m n ℝ :=
  (1 - α) • W - θ • vecMulVec (W *ᵥ k - v) k

/-- **The linear Titans step is an affine map of the weights**: `W ↦ W A + B` with
`A = (1 - α) I - θ k kᵀ`, `B = θ v kᵀ`.  It is the gated delta rule. -/
theorem titansStep_affine (α θ : ℝ) (W : Matrix m n ℝ) (k : n → ℝ) (v : m → ℝ) :
    titansStep α θ W k v =
      W * ((1 - α) • (1 : Matrix n n ℝ) - θ • vecMulVec k k) + θ • vecMulVec v k := by
  unfold titansStep
  rw [Matrix.mul_sub, Matrix.mul_smul, Matrix.mul_one, Matrix.mul_smul, mul_vecMulVec,
    sub_vecMulVec, smul_sub]
  abel

/-- **The key-to-key delta write is a Titans step with a self-made target.**  Take the
target for key `a` to be the memory's own read at the source key, `W s`, held fixed.  The
step of size `b` with no decay is `W ↦ W * (I + b (s - a) aᵀ)`. -/
theorem selfTarget_step_eq_keyWrite (b : ℝ) (W : Matrix n n ℝ) (a s : n → ℝ) :
    titansStep 0 b W a (W *ᵥ s) = W * keyWrite a s b := by
  unfold titansStep keyWrite
  rw [Matrix.mul_add, Matrix.mul_one, Matrix.mul_smul, mul_vecMulVec, Matrix.mulVec_sub,
    sub_zero, one_smul]
  ext i j
  simp only [Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, vecMulVec_apply,
    Pi.sub_apply, smul_eq_mul]
  ring

open Polynomial

/-- The smallest memory that is nonlinear in its weights: one tied weight `w`,
`M_w(k) = w² k`, loss `½ (w² k - v)²`.  One gradient step is `w ↦ c w - d w³` with
`c = 1 + 2 θ k v`, `d = 2 θ k²` (`tied_grad_step`). -/
noncomputable def tiedStep (c d : ℝ) : ℝ[X] := C c * X - C d * X ^ 3

theorem tied_grad_step (w k v θ : ℝ) :
    w - θ * (2 * w * k * (w ^ 2 * k - v)) =
      (tiedStep (1 + 2 * θ * k * v) (2 * θ * k ^ 2)).eval w := by
  simp [tiedStep]; ring

theorem tiedStep_natDegree (c : ℝ) {d : ℝ} (hd : d ≠ 0) : (tiedStep c d).natDegree = 3 := by
  unfold tiedStep
  rw [natDegree_sub_eq_right_of_natDegree_lt]
  · exact natDegree_C_mul_X_pow 3 d hd
  · rw [natDegree_C_mul_X_pow 3 d hd]
    exact lt_of_le_of_lt ((natDegree_C_mul_le c X).trans natDegree_X_le) (by norm_num)

/-- The transition of a span: the composite of its steps (the first token innermost). -/
noncomputable def compAll : List (ℝ × ℝ) → ℝ[X]
  | [] => X
  | s :: r => (tiedStep s.1 s.2).comp (compAll r)

/-- **The transition of `n` gradient steps has degree `3 ^ n` in the start weight.** -/
theorem compAll_natDegree (steps : List (ℝ × ℝ)) (h : ∀ s ∈ steps, s.2 ≠ 0) :
    (compAll steps).natDegree = 3 ^ steps.length := by
  induction steps with
  | nil => simp [compAll]
  | cons s r ih =>
    rw [compAll, natDegree_comp, tiedStep_natDegree _ (h s (by simp)),
      ih (fun t ht => h t (by simp [ht])), List.length_cons, pow_succ, mul_comm]

/-- **No class of bounded degree holds the transitions.**  For every bound `D` some span has
a transition of larger degree, so no fixed list of polynomial coefficients is a joinable
summary of this memory. -/
theorem no_bounded_degree_class (D : ℕ) :
    ∃ steps : List (ℝ × ℝ), (∀ s ∈ steps, s.2 ≠ 0) ∧ D < (compAll steps).natDegree := by
  refine ⟨List.replicate D (0, 1), fun s hs => ?_, ?_⟩
  · rw [List.eq_of_mem_replicate hs]; norm_num
  · rw [compAll_natDegree _ (fun s hs => by rw [List.eq_of_mem_replicate hs]; norm_num),
      List.length_replicate]
    exact Nat.lt_pow_self (by norm_num)

end Titans

/-! ## 6. Axiom check: every line must list only `propext`, `Classical.choice`, `Quot.sound` -/

#print axioms joinable_iff
#print axioms joinable_iff_transition
#print axioms join_assoc_reachable
#print axioms not_joinable_of_silent_write
#print axioms monoidStore_joinable
#print axioms additiveStore_joinable
#print axioms gatedDelta_not_joinable
#print axioms commuting_store_fails_late_call
#print axioms lastWriter_fails
#print axioms spanMap_read
#print axioms spanMap_append
#print axioms simplexWrite_rowStochastic
#print axioms keyWrite_basis_stochastic
#print axioms simplex_error_adds
#print axioms keyWrite_gain_example
#print axioms two_way_read_needs_dim
#print axioms affine_finite_cube
#print axioms diag_cube
#print axioms diag_ssm_fails_rotation
#print axioms titansStep_affine
#print axioms selfTarget_step_eq_keyWrite
#print axioms tied_grad_step
#print axioms compAll_natDegree
#print axioms no_bounded_degree_class

end TulExploration.StoreDesigns
