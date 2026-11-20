/-
Copyright (c) 2026 MORPH contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: MORPH theory agent (Niels)
-/
import Mathlib

/-!
# The algebra of a map thought

Round 2 of the Energy TUL Lean effort.  Round 1 (`Hierarchy.lean`) showed that a composable
thought must hold the MAP of its span.  This file works out the algebra of that thought for
the register task and for delta-rule memories, before anyone builds it.

Conventions (fixed for the whole file)

* A state is `s : ι → V` (registers `ι`, values `V`), or its row embedding
  `S : Matrix ι κ K` (row `i` = the embedding of the value in register `i`).
* A thought acts on the LEFT of the state: `S ↦ M * S`.  So thought matrices are
  ROW-stochastic (row `i` says where register `i` reads from), and the matrix of
  "block 1, then block 2" is `M₂ * M₁`: the LATER block is the LEFT factor.
* The norm on matrices is the operator norm induced by the sup norm on vectors, that is the
  maximum over rows of the row L1 norm (`Matrix.linftyOpNormedRing`).  Every hypothesis and
  conclusion about it is also stated entrywise as `∀ i, ∑ j, |A i j| ≤ c`.

Sections: 1 pointer thoughts, 2 error growth, 3 gradient path, 4 delta-rule writes,
5 sequential convergence under a contraction, 5b the dirty-bit active set, 6 additions.

## Main results

1. `execBlock_eq`, `ptr_append`, `block_map_eq_iff`, `ptrMat_mul_apply`, `ptrMat_comp`,
   `card_pointer`, `pointer_bits`: a block of copies is the pullback along a function on
   register indices; the thought is that function, `R ^ R` of them, for every value
   alphabet.  `copies_realise_iff`, `swaps_add_iff`: copy-only programs reach the identity
   and every non-injective map; swaps add exactly the other permutations.  `execStmts_eq`,
   `AThought.lift_andThen`: constants are read-only extra registers.
2. `Tree.error_le`, `stochastic_error_adds`, `pointer_error_sharp`, `sharp_example`,
   `error_explodes`: with row-stochastic thoughts the error of a product of `n` leaves is
   at most the sum of the leaf errors, for every bracketing; without the constraint it
   grows like `g ^ (n - 1)`.
3. `Tree.Ctx.root_affine`, `Tree.Ctx.leaf_signal_le`, `leaf_signal_vanishes`,
   `signal_dies_iff`: the derivative of the root in a leaf is `L * d * R`, the same for
   every bracketing; its norm is at most 1; it can be exactly 0.
4. `AffPair.instMonoid`, `AffPair.span_thought`, `read_exact_iff`, `read_many_to_one`,
   `affine_error`, `affine_error_quadratic`: delta-rule writes compose as affine pairs;
   their offset error can grow like `n ^ 2`.
5. `sequential_converges`, `perturbed_contraction`, `dirty_eq_band_iff`.

Not proved here: a
Dobrushin-type quantitative decay of the leaf signal, non-expansiveness of the delta-rule
factor `(I - k (b ⊙ k)ᵀ) D` (it is not non-expansive in the row L1 norm in general).
Nothing in this file is a statement about what gradient descent learns.
-/

namespace TulExploration.ThoughtAlgebra

open Matrix

/-! ## 1. Pointer thoughts -/

section Pointer

variable {ι V : Type*} [DecidableEq ι]

/-- The copy statement `dst = src`. -/
structure Copy (ι : Type*) where
  dst : ι
  src : ι

/-- Run one copy statement on a state. -/
def Copy.exec (c : Copy ι) (s : ι → V) : ι → V := Function.update s c.dst (s c.src)

/-- The pointer of one copy statement: register `dst` reads `src`, the others read
themselves. -/
def Copy.ptr (c : Copy ι) : ι → ι := Function.update id c.dst c.src

/-- Run a block of copy statements in text order. -/
def execBlock (p : List (Copy ι)) (s : ι → V) : ι → V := p.foldl (fun s c => c.exec s) s

/-- The pointer of a block: the FIRST statement is the OUTERMOST function. -/
def ptr : List (Copy ι) → ι → ι
  | [] => id
  | c :: p => c.ptr ∘ ptr p

theorem Copy.exec_eq (c : Copy ι) (s : ι → V) : c.exec s = s ∘ c.ptr := by
  funext i
  unfold Copy.exec Copy.ptr
  by_cases h : i = c.dst
  · subst h; simp
  · simp [Function.update_of_ne h]

/-- **Item 1a.** A block of copies acts on states by pullback along `ptr p`.  `ptr p` does
not mention the value alphabet `V`. -/
theorem execBlock_eq (p : List (Copy ι)) (s : ι → V) : execBlock p s = s ∘ ptr p := by
  induction p generalizing s with
  | nil => rfl
  | cons c p ih =>
    change execBlock p (c.exec s) = _
    rw [ih, Copy.exec_eq]; rfl

/-- **Item 1b.** Composition of blocks is composition of pointers.  Text order `p` then `q`
gives `ptr p ∘ ptr q`: the pullback reverses the order. -/
theorem ptr_append (p q : List (Copy ι)) : ptr (p ++ q) = ptr p ∘ ptr q := by
  induction p with
  | nil => rfl
  | cons c p ih => change c.ptr ∘ ptr (p ++ q) = (c.ptr ∘ ptr p) ∘ ptr q; rw [ih]; rfl

theorem execBlock_append (p q : List (Copy ι)) (s : ι → V) :
    execBlock (p ++ q) s = execBlock q (execBlock p s) := by
  simp [execBlock]

omit [DecidableEq ι] in
/-- With two distinct values, the pullback determines the pointer. -/
theorem pullback_injective {a b : V} (hab : a ≠ b) {f g : ι → ι}
    (h : ∀ s : ι → V, s ∘ f = s ∘ g) : f = g := by
  classical
  funext i
  by_contra hne
  have := congrFun (h fun j => if j = f i then a else b) i
  simp only [Function.comp_apply, if_true] at this
  rw [if_neg (fun h' => hne h'.symm)] at this
  exact hab this

/-- **Item 1c.** Two blocks are the same map on states iff they have the same pointer.  So
the thought of a block IS its pointer: no less (two values tell pointers apart) and no more
(`execBlock_eq`). -/
theorem block_map_eq_iff {a b : V} (hab : a ≠ b) (p q : List (Copy ι)) :
    (∀ s : ι → V, execBlock p s = execBlock q s) ↔ ptr p = ptr q := by
  constructor
  · intro h
    exact pullback_injective hab fun s => by rw [← execBlock_eq, ← execBlock_eq, h]
  · intro h s; rw [execBlock_eq, execBlock_eq, h]

/-- **Item 1c, alphabet independence.** Equality of two blocks as maps does not depend on
the value alphabet, as soon as each alphabet has two values. -/
theorem block_map_alphabet_free {V' : Type*} {a b : V} (hab : a ≠ b) {a' b' : V'}
    (hab' : a' ≠ b') (p q : List (Copy ι)) :
    (∀ s : ι → V, execBlock p s = execBlock q s) ↔
      (∀ s : ι → V', execBlock p s = execBlock q s) := by
  rw [block_map_eq_iff hab, block_map_eq_iff hab']

/-- A copy statement with an injective pointer is `x = x`. -/
theorem Copy.ptr_injective_imp (c : Copy ι) (h : Function.Injective c.ptr) : c.ptr = id := by
  unfold Copy.ptr at h ⊢
  by_cases hds : c.dst = c.src
  · rw [← hds]; exact Function.update_eq_self c.dst id
  · exfalso
    have h1 : Function.update (id : ι → ι) c.dst c.src c.dst = c.src := by simp
    have h2 : Function.update (id : ι → ι) c.dst c.src c.src = c.src := by
      rw [Function.update_of_ne (Ne.symm hds)]; rfl
    exact hds (h (h1.trans h2.symm))

/-- **Item 1, what copies cannot do.** A copy-only block that loses no register is the
identity.  So no block of copies is a swap, or any other permutation: every block that does
anything loses rank. -/
theorem ptr_injective_imp_id (p : List (Copy ι)) (h : Function.Injective (ptr p)) :
    ptr p = id := by
  induction p with
  | nil => rfl
  | cons c p ih =>
    change Function.Injective (c.ptr ∘ ptr p) at h
    have hp := ih h.of_comp
    change c.ptr ∘ ptr p = id
    rw [hp] at h ⊢
    exact c.ptr_injective_imp h

/-- **Item 1, rank only falls.** The registers still read after `p ++ q` are among those
read after `p`, and there are no more of them than after `q`. -/
theorem ptr_image_append [Fintype ι] (p q : List (Copy ι)) :
    Finset.univ.image (ptr (p ++ q)) ⊆ Finset.univ.image (ptr p) ∧
      (Finset.univ.image (ptr (p ++ q))).card ≤ (Finset.univ.image (ptr q)).card := by
  rw [ptr_append]
  constructor
  · intro i hi
    obtain ⟨j, -, rfl⟩ := Finset.mem_image.1 hi
    exact Finset.mem_image.2 ⟨ptr q j, Finset.mem_univ _, rfl⟩
  · rw [← Finset.image_image]
    exact Finset.card_image_le

/-! ### The pointer as a matrix -/

variable (K : Type*)

/-- The pointer matrix: row `i` is the one-hot vector of `f i`.  Row-stochastic. -/
def ptrMat [Zero K] [One K] (f : ι → ι) : Matrix ι ι K :=
  Matrix.of fun i j => if f i = j then 1 else 0

variable {K}

/-- **Item 1d.** The pointer matrix acts on ANY row embedding of the state by pullback: row
`i` of the new state is row `f i` of the old one.  The number of columns `κ` (the value
embedding) is free. -/
theorem ptrMat_mul_apply [Fintype ι] [NonAssocSemiring K] {κ : Type*} (f : ι → ι)
    (S : Matrix ι κ K) (i : ι) (w : κ) : (ptrMat K f * S) i w = S (f i) w := by
  simp [ptrMat, Matrix.mul_apply]

/-- **Item 1d.** Product is composition, with the order reversal of a pullback. -/
theorem ptrMat_comp [Fintype ι] [NonAssocSemiring K] (f g : ι → ι) :
    ptrMat K (f ∘ g) = ptrMat K g * ptrMat K f := by
  ext i j
  rw [ptrMat_mul_apply]
  simp [ptrMat]

theorem ptrMat_id [Zero K] [One K] : ptrMat K (id : ι → ι) = 1 := by
  ext i j
  simp [ptrMat, Matrix.one_apply]

theorem ptrMat_injective [MulZeroOneClass K] [Nontrivial K] :
    Function.Injective (ptrMat K : (ι → ι) → Matrix ι ι K) := by
  intro f g h
  funext i
  have := congrFun (congrFun h i) (f i)
  simp only [ptrMat, Matrix.of_apply, if_true] at this
  by_contra hne
  rw [if_neg (fun h' => hne h'.symm)] at this
  exact one_ne_zero this

theorem ptrMat_row_sum [Fintype ι] [NonAssocSemiring K] (f : ι → ι) (i : ι) :
    ∑ j, ptrMat K f i j = 1 := by
  simp [ptrMat]

/-- **Item 1d.** The matrix of a block is the product of its statement matrices with the
LATEST statement on the LEFT. -/
theorem ptrMat_block [Fintype ι] [Semiring K] (p : List (Copy ι)) :
    ptrMat K (ptr p) = (p.reverse.map fun c => ptrMat K c.ptr).prod := by
  induction p with
  | nil => simp [ptr, ptrMat_id]
  | cons c p ih =>
    change ptrMat K (c.ptr ∘ ptr p) = _
    rw [ptrMat_comp, ih]
    simp

/-- The matrix of `p ++ q` (run `p`, then `q`) is `M q * M p`. -/
theorem ptrMat_append [Fintype ι] [Semiring K] (p q : List (Copy ι)) :
    ptrMat K (ptr (p ++ q)) = ptrMat K (ptr q) * ptrMat K (ptr p) := by
  rw [ptr_append, ptrMat_comp]

end Pointer

/-! ### Storage -/

/-- **Item 1e.** There are `R ^ R` pointer thoughts on `R` registers. -/
theorem card_pointer (R : ℕ) : Fintype.card (Fin R → Fin R) = R ^ R := by simp

/-- **Item 1e.** `R * ⌈log2 R⌉` bits hold a pointer thought, whatever `|V|` is. -/
theorem pointer_bits (R : ℕ) : Fintype.card (Fin R → Fin R) ≤ 2 ^ (R * Nat.clog 2 R) := by
  rw [card_pointer, mul_comm, pow_mul]
  exact Nat.pow_le_pow_left (Nat.le_pow_clog (by norm_num) R) R

/-- **Item 1e.** As a matrix the thought has `R * R` entries. -/
theorem pointer_entries (R : ℕ) : Fintype.card (Fin R × Fin R) = R * R := by simp

/-- **Item 1e, contrast.** A thought that had to hold an ARBITRARY map on states needs to
tell `(v ^ R) ^ (v ^ R)` maps apart (`v = |V|`). -/
theorem card_all_state_maps (R v : ℕ) :
    Fintype.card ((Fin R → Fin v) → (Fin R → Fin v)) = (v ^ R) ^ (v ^ R) := by simp

/-! ### Constants and swaps: the affine extension -/

section Affine

variable {ι V : Type*} [DecidableEq ι]

/-- Statements with constants and swaps. -/
inductive Stmt (ι V : Type*) where
  | copy (dst src : ι)
  | const (dst : ι) (c : V)
  | swap (a b : ι)

/-- Run one statement. -/
def Stmt.exec : Stmt ι V → (ι → V) → ι → V
  | .copy d s, st => Function.update st d (st s)
  | .const d c, st => Function.update st d c
  | .swap a b, st => st ∘ Equiv.swap a b

/-- The thought of a program with constants: each register reads an old register or holds a
constant. -/
abbrev AThought (ι V : Type*) := ι → ι ⊕ V

/-- How such a thought acts on a state. -/
def AThought.act (g : AThought ι V) (s : ι → V) : ι → V := fun i => Sum.elim s id (g i)

/-- `g₁.andThen g₂`: the thought of "`g₁`, then `g₂`". -/
def AThought.andThen (g₁ g₂ : AThought ι V) : AThought ι V :=
  fun i => Sum.elim g₁ Sum.inr (g₂ i)

omit [DecidableEq ι] in
theorem AThought.act_andThen (g₁ g₂ : AThought ι V) (s : ι → V) :
    (g₁.andThen g₂).act s = g₂.act (g₁.act s) := by
  funext i
  unfold AThought.act AThought.andThen
  cases g₂ i <;> rfl

omit [DecidableEq ι] in
theorem AThought.andThen_assoc (g₁ g₂ g₃ : AThought ι V) :
    (g₁.andThen g₂).andThen g₃ = g₁.andThen (g₂.andThen g₃) := by
  funext i
  unfold AThought.andThen
  cases g₃ i <;> rfl

omit [DecidableEq ι] in
theorem AThought.inl_andThen (g : AThought ι V) : AThought.andThen Sum.inl g = g := by
  funext i
  unfold AThought.andThen
  cases g i <;> rfl

omit [DecidableEq ι] in
theorem AThought.andThen_inl (g : AThought ι V) : g.andThen Sum.inl = g := rfl

/-- The thought of one statement. -/
def Stmt.thought : Stmt ι V → AThought ι V
  | .copy d s => Function.update Sum.inl d (Sum.inl s)
  | .const d c => Function.update Sum.inl d (Sum.inr c)
  | .swap a b => fun i => Sum.inl (Equiv.swap a b i)

theorem Stmt.exec_eq (c : Stmt ι V) (s : ι → V) : c.exec s = c.thought.act s := by
  funext i
  cases c with
  | copy d src =>
    by_cases h : i = d
    · subst h; simp [Stmt.exec, Stmt.thought, AThought.act]
    · simp [Stmt.exec, Stmt.thought, AThought.act, Function.update_of_ne h]
  | const d c =>
    by_cases h : i = d
    · subst h; simp [Stmt.exec, Stmt.thought, AThought.act]
    · simp [Stmt.exec, Stmt.thought, AThought.act, Function.update_of_ne h]
  | swap a b => rfl

/-- The thought of a program, in text order. -/
def thoughtOf : List (Stmt ι V) → AThought ι V
  | [] => Sum.inl
  | c :: p => c.thought.andThen (thoughtOf p)

/-- **Item 1f.** A program with copies, constants and swaps acts through its thought
`g : ι → ι ⊕ V`. -/
theorem execStmts_eq (p : List (Stmt ι V)) (s : ι → V) :
    p.foldl (fun s c => c.exec s) s = (thoughtOf p).act s := by
  induction p generalizing s with
  | nil => rfl
  | cons c p ih =>
    change p.foldl (fun s c => c.exec s) (c.exec s) = _
    rw [ih, Stmt.exec_eq]
    exact (AThought.act_andThen _ _ _).symm

theorem thoughtOf_append (p q : List (Stmt ι V)) :
    thoughtOf (p ++ q) = (thoughtOf p).andThen (thoughtOf q) := by
  induction p with
  | nil => exact (AThought.inl_andThen _).symm
  | cons c p ih =>
    change c.thought.andThen (thoughtOf (p ++ q)) = _
    rw [ih, ← AThought.andThen_assoc]; rfl

/-- **Item 1f, storage with constants.** `(R + v) ^ R` thoughts: `R * log2 (R + v)` bits.
The value alphabet enters only through the constants the text can name. -/
theorem card_affine_thought (R v : ℕ) :
    Fintype.card (AThought (Fin R) (Fin v)) = (R + v) ^ R := by simp [AThought]

/-- **Item 1f.** A swap is a pointer thought (a permutation matrix): it adds no storage, it
adds the maps that copies alone cannot reach. -/
theorem swap_is_pullback (a b : ι) (s : ι → V) :
    (Stmt.swap a b : Stmt ι V).exec s = s ∘ Equiv.swap a b := rfl

end Affine

/-! ## 2. Error growth under composition

A bracketing is a binary tree.  Each leaf holds a pair (true thought, learned thought). -/

/-- A bracketing of a sequence of thoughts. -/
inductive Tree (M : Type*) : Type _ where
  | leaf : M → Tree M
  | node : Tree M → Tree M → Tree M

namespace Tree

variable {M N : Type*}

/-- The leaves in text order. -/
def leaves : Tree M → List M
  | leaf x => [x]
  | node l r => l.leaves ++ r.leaves

/-- Compose along the bracketing. -/
def eval [Mul M] : Tree M → M
  | leaf x => x
  | node l r => l.eval * r.eval

/-- Relabel the leaves. -/
def map (f : M → N) : Tree M → Tree N
  | leaf x => leaf (f x)
  | node l r => node (l.map f) (r.map f)

/-- The largest number of products between a leaf and the root. -/
def depth : Tree M → ℕ
  | leaf _ => 0
  | node l r => max l.depth r.depth + 1

theorem leaves_length_pos : ∀ t : Tree M, 0 < t.leaves.length
  | leaf _ => by simp [leaves]
  | node l r => by simp only [leaves, List.length_append]; have := leaves_length_pos l; omega

theorem leaves_map (f : M → N) : ∀ t : Tree M, (t.map f).leaves = t.leaves.map f
  | leaf _ => rfl
  | node l r => by simp [map, leaves, leaves_map f l, leaves_map f r]

theorem eval_eq_prod [Monoid M] : ∀ t : Tree M, t.eval = t.leaves.prod
  | leaf _ => by simp [eval, leaves]
  | node l r => by simp [eval, leaves, eval_eq_prod l, eval_eq_prod r]

theorem eval_eq_pow [Monoid M] (c : M) :
    ∀ t : Tree M, (∀ x ∈ t.leaves, x = c) → t.eval = c ^ t.leaves.length
  | leaf x, h => by simp [eval, leaves, h x (by simp [leaves])]
  | node l r, h => by
    have hl := eval_eq_pow c l fun x hx => h x (by simp [leaves, hx])
    have hr := eval_eq_pow c r fun x hx => h x (by simp [leaves, hx])
    simp [eval, leaves, hl, hr, pow_add]

section Normed

variable {A : Type*} [SeminormedRing A]

/-- The product of the true thoughts. -/
def truth (t : Tree (A × A)) : A := (t.map Prod.fst).eval

/-- The product of the learned thoughts. -/
def learned (t : Tree (A × A)) : A := (t.map Prod.snd).eval

/-- The sum of the leaf errors. -/
def errSum (t : Tree (A × A)) : ℝ := (t.leaves.map fun p => ‖p.1 - p.2‖).sum

theorem norm_eval_le {g : ℝ} (hg : 0 ≤ g) :
    ∀ t : Tree A, (∀ x ∈ t.leaves, ‖x‖ ≤ g) → ‖t.eval‖ ≤ g ^ t.leaves.length
  | leaf x, h => by simpa [eval, leaves] using h x (by simp [leaves])
  | node l r, h => by
    have hl := norm_eval_le hg l fun x hx => h x (by simp [leaves, hx])
    have hr := norm_eval_le hg r fun x hx => h x (by simp [leaves, hx])
    simp only [eval, leaves, List.length_append, pow_add]
    exact (norm_mul_le _ _).trans (mul_le_mul hl hr (norm_nonneg _) (pow_nonneg hg _))

/-- **Item 2, general bound.** If every true and learned leaf has norm at most `g`, then for
EVERY bracketing the error of the product is at most
`(sum of leaf errors) * g ^ (n - 1)`.  Any submultiplicative (semi)norm. -/
theorem error_le {g : ℝ} (hg : 0 ≤ g) :
    ∀ t : Tree (A × A), (∀ p ∈ t.leaves, ‖p.1‖ ≤ g ∧ ‖p.2‖ ≤ g) →
      ‖t.truth - t.learned‖ ≤ t.errSum * g ^ (t.leaves.length - 1)
  | leaf p, _ => by simp [truth, learned, errSum, map, eval, leaves]
  | node l r, h => by
    have hl : ∀ p ∈ l.leaves, ‖p.1‖ ≤ g ∧ ‖p.2‖ ≤ g := fun p hp => h p (by simp [leaves, hp])
    have hr : ∀ p ∈ r.leaves, ‖p.1‖ ≤ g ∧ ‖p.2‖ ≤ g := fun p hp => h p (by simp [leaves, hp])
    have il := error_le hg l hl
    have ir := error_le hg r hr
    obtain ⟨a, ha⟩ := Nat.exists_eq_succ_of_ne_zero (leaves_length_pos l).ne'
    obtain ⟨b, hb⟩ := Nat.exists_eq_succ_of_ne_zero (leaves_length_pos r).ne'
    have nRt : ‖truth r‖ ≤ g ^ (b + 1) := by
      have := norm_eval_le hg (r.map Prod.fst) (by
        intro x hx
        rw [leaves_map] at hx
        obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hx
        exact (hr p hp).1)
      rwa [leaves_map, List.length_map, hb] at this
    have nLl : ‖learned l‖ ≤ g ^ (a + 1) := by
      have := norm_eval_le hg (l.map Prod.snd) (by
        intro x hx
        rw [leaves_map] at hx
        obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hx
        exact (hl p hp).2)
      rwa [leaves_map, List.length_map, ha] at this
    have key : truth (node l r) - learned (node l r) =
        (truth l - learned l) * truth r + learned l * (truth r - learned r) := by
      simp only [truth, learned, map, eval]; noncomm_ring
    have hlen : (node l r).leaves.length - 1 = a + b + 1 := by
      simp only [leaves, List.length_append, ha, hb]; omega
    have hsum : errSum (node l r) = errSum l + errSum r := by simp [errSum, leaves]
    rw [key, hlen, hsum]
    rw [ha] at il
    rw [hb] at ir
    simp only [Nat.succ_eq_add_one, Nat.add_sub_cancel] at il ir
    calc ‖(truth l - learned l) * truth r + learned l * (truth r - learned r)‖
        ≤ ‖(truth l - learned l) * truth r‖ + ‖learned l * (truth r - learned r)‖ :=
          norm_add_le _ _
      _ ≤ ‖truth l - learned l‖ * ‖truth r‖ + ‖learned l‖ * ‖truth r - learned r‖ :=
          add_le_add (norm_mul_le _ _) (norm_mul_le _ _)
      _ ≤ (errSum l * g ^ a) * g ^ (b + 1) + g ^ (a + 1) * (errSum r * g ^ b) :=
          add_le_add (mul_le_mul il nRt (norm_nonneg _) ((norm_nonneg _).trans il))
            (mul_le_mul nLl ir (norm_nonneg _) (pow_nonneg hg _))
      _ = (errSum l + errSum r) * g ^ (a + b + 1) := by ring

/-- **Item 2, errors add.** Non-expansive leaves (norm at most 1): for every bracketing the
error of the product is at most the SUM of the leaf errors. -/
theorem error_adds (t : Tree (A × A)) (h : ∀ p ∈ t.leaves, ‖p.1‖ ≤ 1 ∧ ‖p.2‖ ≤ 1) :
    ‖t.truth - t.learned‖ ≤ t.errSum := by
  simpa using error_le zero_le_one t h

theorem errSum_le (t : Tree (A × A)) {ε : ℝ} (h : ∀ p ∈ t.leaves, ‖p.1 - p.2‖ ≤ ε) :
    t.errSum ≤ t.leaves.length * ε := by
  have := List.sum_le_card_nsmul (t.leaves.map fun p => ‖p.1 - p.2‖) ε (by
    intro x hx
    obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hx
    exact h p hp)
  simpa [errSum] using this

/-- **Item 2.** `n` non-expansive leaves, each within `ε`: every bracketing is within
`n * ε`. -/
theorem error_le_n_eps (t : Tree (A × A)) {ε : ℝ}
    (h : ∀ p ∈ t.leaves, ‖p.1‖ ≤ 1 ∧ ‖p.2‖ ≤ 1 ∧ ‖p.1 - p.2‖ ≤ ε) :
    ‖t.truth - t.learned‖ ≤ t.leaves.length * ε :=
  (error_adds t fun p hp => ⟨(h p hp).1, (h p hp).2.1⟩).trans
    (errSum_le t fun p hp => (h p hp).2.2)

end Normed

end Tree

/-! ### The negative result: gain `g > 1` -/

theorem pow_gap {g ε : ℝ} (hg : 0 ≤ g) (hε : 0 ≤ ε) :
    ∀ n : ℕ, (n + 1 : ℝ) * ε * g ^ n ≤ (g + ε) ^ (n + 1) - g ^ (n + 1)
  | 0 => by simp
  | n + 1 => by
    have ih := pow_gap hg hε n
    have h1 : g * ((n + 1 : ℝ) * ε * g ^ n) ≤ (g + ε) * ((g + ε) ^ (n + 1) - g ^ (n + 1)) :=
      mul_le_mul (by linarith) ih (by positivity) (by linarith)
    have e : (g + ε) ^ (n + 1 + 1) - g ^ (n + 1 + 1) =
        (g + ε) * ((g + ε) ^ (n + 1) - g ^ (n + 1)) + ε * g ^ (n + 1) := by ring
    have e2 : ((n : ℝ) + 1 + 1) * ε * g ^ (n + 1) =
        g * ((n + 1 : ℝ) * ε * g ^ n) + ε * g ^ (n + 1) := by ring
    rw [e]
    push_cast
    rw [e2]
    linarith

/-- **Item 2, negative result.** Unconstrained thoughts of gain `g` (here `1 × 1` real
matrices: true leaf `g`, learned leaf `g + ε`).  Every leaf error is exactly `ε`, and for
EVERY bracketing the error of the product is at least `n * ε * g ^ (n - 1)`.  With `g > 1`
this grows geometrically in the span length.  `error_le` (with gain `g + ε`) is the matching
upper bound `n * ε * (g + ε) ^ (n - 1)`. -/
theorem error_explodes {g ε : ℝ} (hg : 0 ≤ g) (hε : 0 ≤ ε) (t : Tree (ℝ × ℝ))
    (h : ∀ p ∈ t.leaves, p = (g, g + ε)) :
    (t.leaves.length : ℝ) * ε * g ^ (t.leaves.length - 1) ≤ ‖t.truth - t.learned‖ := by
  have ht : t.truth = g ^ t.leaves.length := by
    have := Tree.eval_eq_pow g (t.map Prod.fst) (by
      intro x hx
      rw [Tree.leaves_map] at hx
      obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hx
      rw [h p hp])
    rwa [Tree.leaves_map, List.length_map] at this
  have hl : t.learned = (g + ε) ^ t.leaves.length := by
    have := Tree.eval_eq_pow (g + ε) (t.map Prod.snd) (by
      intro x hx
      rw [Tree.leaves_map] at hx
      obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hx
      rw [h p hp])
    rwa [Tree.leaves_map, List.length_map] at this
  obtain ⟨n, hn⟩ := Nat.exists_eq_succ_of_ne_zero (Tree.leaves_length_pos t).ne'
  rw [ht, hl, hn, norm_sub_rev, Real.norm_eq_abs]
  have := pow_gap hg hε n
  simp only [Nat.succ_eq_add_one, Nat.add_sub_cancel, Nat.cast_add, Nat.cast_one]
  exact this.trans (le_abs_self _)

/-! ### Stochastic matrices -/

section Stochastic

set_option linter.unusedSectionVars false

variable {n : Type*} [Fintype n] [DecidableEq n]

attribute [local instance] Matrix.linftyOpNormedRing

/-- Row-stochastic: nonnegative entries, each row sums to 1.  A softmax over each row gives
exactly this. -/
def RowStochastic (P : Matrix n n ℝ) : Prop := (∀ i j, 0 ≤ P i j) ∧ ∀ i, ∑ j, P i j = 1

/-- The operator norm used in this file, entrywise: the largest row L1 norm. -/
theorem linfty_le_iff (A : Matrix n n ℝ) {c : ℝ} (hc : 0 ≤ c) :
    ‖A‖ ≤ c ↔ ∀ i, ∑ j, |A i j| ≤ c := by
  rw [Matrix.linfty_opNorm_def]
  lift c to NNReal using hc
  rw [NNReal.coe_le_coe, Finset.sup_le_iff]
  simp only [Finset.mem_univ, true_imp_iff]
  refine forall_congr' fun i => ?_
  rw [← NNReal.coe_le_coe]
  simp

theorem RowStochastic.norm_le_one {P : Matrix n n ℝ} (h : RowStochastic P) : ‖P‖ ≤ 1 :=
  (linfty_le_iff P zero_le_one).2 fun i => by
    rw [← h.2 i]
    exact le_of_eq (Finset.sum_congr rfl fun j _ => abs_of_nonneg (h.1 i j))

omit [DecidableEq n] in
theorem RowStochastic.mul {P Q : Matrix n n ℝ} (hP : RowStochastic P) (hQ : RowStochastic Q) :
    RowStochastic (P * Q) := by
  refine ⟨fun i j => ?_, fun i => ?_⟩
  · rw [Matrix.mul_apply]
    exact Finset.sum_nonneg fun k _ => mul_nonneg (hP.1 i k) (hQ.1 k j)
  · simp only [Matrix.mul_apply]
    rw [Finset.sum_comm]
    simp_rw [← Finset.mul_sum, hQ.2, mul_one]
    exact hP.2 i

theorem ptrMat_rowStochastic (f : n → n) : RowStochastic (ptrMat ℝ f) :=
  ⟨fun i j => by unfold ptrMat; simp only [Matrix.of_apply]; split_ifs <;> norm_num,
    fun i => ptrMat_row_sum f i⟩

/-- **Item 2, the stability theorem.** Leaves are row-stochastic matrices.  If each learned
leaf is within `ε` of its true leaf in row L1 distance (every row), then for EVERY
bracketing each row of the learned product is within `n * ε` of the true product in L1. -/
theorem stochastic_error_adds (t : Tree (Matrix n n ℝ × Matrix n n ℝ)) {ε : ℝ} (hε : 0 ≤ ε)
    (h : ∀ p ∈ t.leaves, RowStochastic p.1 ∧ RowStochastic p.2 ∧
      ∀ i, ∑ j, |p.1 i j - p.2 i j| ≤ ε) :
    ∀ i, ∑ j, |(t.truth - t.learned) i j| ≤ t.leaves.length * ε := by
  refine (linfty_le_iff _ (by positivity)).1 (Tree.error_le_n_eps t fun p hp => ?_)
  obtain ⟨h1, h2, h3⟩ := h p hp
  exact ⟨h1.norm_le_one, h2.norm_le_one, (linfty_le_iff _ hε).2 h3⟩

/-! ### The sharp constant when the truth is a pointer -/

/-- `Q` is row-stochastic and puts mass at least `m` on the true target of every row. -/
def Close (Q : Matrix n n ℝ) (f : n → n) (m : ℝ) : Prop :=
  RowStochastic Q ∧ ∀ i, m ≤ Q i (f i)

omit [DecidableEq n] in
theorem Close.mul {Qg Qf : Matrix n n ℝ} {g f : n → n} {a b : ℝ} (hg : Close Qg g a)
    (hf : Close Qf f b) (ha : 0 ≤ a) (hb : 0 ≤ b) : Close (Qg * Qf) (f ∘ g) (a * b) := by
  refine ⟨hg.1.mul hf.1, fun i => ?_⟩
  rw [Matrix.mul_apply]
  calc a * b ≤ Qg i (g i) * Qf (g i) (f (g i)) :=
        mul_le_mul (hg.2 i) (hf.2 (g i)) hb (ha.trans (hg.2 i))
    _ ≤ ∑ k, Qg i k * Qf k ((f ∘ g) i) :=
        Finset.single_le_sum (f := fun k => Qg i k * Qf k ((f ∘ g) i))
          (fun k _ => mul_nonneg (hg.1.1 i k) (hf.1.1 k _)) (Finset.mem_univ (g i))

/-- The row L1 distance of a stochastic row to a one-hot row is twice the missing mass. -/
theorem dist_ptrMat {Q : Matrix n n ℝ} (hQ : RowStochastic Q) (f : n → n) (i : n) :
    ∑ j, |ptrMat ℝ f i j - Q i j| = 2 * (1 - Q i (f i)) := by
  have hq : Q i (f i) ≤ 1 := by
    rw [← hQ.2 i]
    exact Finset.single_le_sum (fun j _ => hQ.1 i j) (Finset.mem_univ _)
  have e : ∀ j, |ptrMat ℝ f i j - Q i j| = Q i j + (if f i = j then 1 - 2 * Q i j else 0) := by
    intro j
    by_cases hj : f i = j
    · subst hj
      simp only [ptrMat, Matrix.of_apply, if_true]
      rw [abs_of_nonneg (by linarith)]; ring
    · simp only [ptrMat, Matrix.of_apply, if_neg hj]
      rw [zero_sub, abs_neg, abs_of_nonneg (hQ.1 i j)]; simp
  simp_rw [e]
  rw [Finset.sum_add_distrib, hQ.2 i]
  simp
  ring

/-- The pointer of a bracketing of pointer leaves.  The LEFT factor is the LATER block. -/
def ptrEval {X : Type*} : Tree ((n → n) × X) → n → n
  | .leaf p => p.1
  | .node l r => ptrEval r ∘ ptrEval l

theorem ptrMat_ptrEval {X : Type*} : ∀ t : Tree ((n → n) × X),
    ptrMat ℝ (ptrEval t) = (t.map fun p => ptrMat ℝ p.1).eval
  | .leaf _ => rfl
  | .node l r => by
    simp only [ptrEval, Tree.map, Tree.eval, ptrMat_comp, ptrMat_ptrEval l, ptrMat_ptrEval r]

theorem close_eval {δ : ℝ} (h0 : 0 ≤ δ) (h1 : δ ≤ 1) :
    ∀ t : Tree ((n → n) × Matrix n n ℝ), (∀ p ∈ t.leaves, Close p.2 p.1 (1 - δ)) →
      Close (t.map Prod.snd).eval (ptrEval t) ((1 - δ) ^ t.leaves.length)
  | .leaf p, h => by simpa [Tree.map, Tree.eval, ptrEval, Tree.leaves] using h p (by simp [Tree.leaves])
  | .node l r, h => by
    have hl := close_eval h0 h1 l fun p hp => h p (by simp [Tree.leaves, hp])
    have hr := close_eval h0 h1 r fun p hp => h p (by simp [Tree.leaves, hp])
    simp only [Tree.map, Tree.eval, ptrEval, Tree.leaves, List.length_append, pow_add]
    exact hl.mul hr (pow_nonneg (by linarith) _) (pow_nonneg (by linarith) _)

/-- **Item 2, sharp constant.** True leaves are pointer matrices.  Learned leaves are
row-stochastic and within `ε` of them in row L1 distance (`ε ≤ 2`).  Then for EVERY
bracketing each row of the learned product is within `2 * (1 - (1 - ε / 2) ^ n)` of the
true pointer product.  This is at most `n * ε` and it never exceeds 2: the error
saturates.  `sharp_example` shows the constant is attained. -/
theorem pointer_error_sharp (t : Tree ((n → n) × Matrix n n ℝ)) {ε : ℝ} (hε : 0 ≤ ε)
    (hε2 : ε ≤ 2)
    (h : ∀ p ∈ t.leaves, RowStochastic p.2 ∧ ∀ i, ∑ j, |ptrMat ℝ p.1 i j - p.2 i j| ≤ ε) :
    ∀ i, ∑ j, |((t.map fun p => ptrMat ℝ p.1).eval - (t.map Prod.snd).eval) i j| ≤
      2 * (1 - (1 - ε / 2) ^ t.leaves.length) := by
  intro i
  have hc := close_eval (δ := ε / 2) (by linarith) (by linarith) t (by
    intro p hp
    obtain ⟨hs, hd⟩ := h p hp
    refine ⟨hs, fun i => ?_⟩
    have := hd i
    rw [dist_ptrMat hs] at this
    linarith)
  rw [← ptrMat_ptrEval]
  have := dist_ptrMat hc.1 (ptrEval t) i
  simp only [Matrix.sub_apply]
  rw [this]
  linarith [hc.2 i]

/-- The leaf of the sharp example: state 0 leaks mass `δ` to state 1. -/
def leak (δ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ := !![1 - δ, δ; 0, 1]

theorem leak_pow (δ : ℝ) (k : ℕ) :
    leak δ ^ k = !![(1 - δ) ^ k, 1 - (1 - δ) ^ k; 0, 1] := by
  induction k with
  | zero => ext i j; fin_cases i <;> fin_cases j <;> simp
  | succ k ih =>
    rw [pow_succ, ih]
    ext i j
    fin_cases i <;> fin_cases j <;> simp [leak, Matrix.mul_apply, Fin.sum_univ_two] <;> ring

/-- **Item 2, the sharp constant is attained.** True leaves: the identity pointer.  Learned
leaves: `leak (ε / 2)`, row-stochastic and exactly `ε` away in row 0.  The product of `k`
of them is exactly `2 * (1 - (1 - ε / 2) ^ k)` away in row 0. -/
theorem sharp_example {δ : ℝ} (h0 : 0 ≤ δ) (h1 : δ ≤ 1) (k : ℕ) :
    RowStochastic (leak δ) ∧
      (∑ j, |(ptrMat ℝ (id : Fin 2 → Fin 2)) 0 j - leak δ 0 j| = 2 * δ) ∧
      ∑ j, |(ptrMat ℝ (id : Fin 2 → Fin 2)) 0 j - (leak δ ^ k) 0 j| =
        2 * (1 - (1 - δ) ^ k) := by
  have hp : (1 - δ) ^ k ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  have hp0 : 0 ≤ (1 - δ) ^ k := pow_nonneg (by linarith) _
  refine ⟨⟨fun i j => ?_, fun i => ?_⟩, ?_, ?_⟩
  · fin_cases i <;> fin_cases j <;> simp [leak] <;> linarith
  · fin_cases i <;> simp [leak, Fin.sum_univ_two]
  · simp only [Fin.sum_univ_two, ptrMat, leak, Matrix.of_apply]
    simp
    rw [abs_of_nonneg h0]; ring
  · rw [leak_pow]
    have e0 : (ptrMat ℝ (id : Fin 2 → Fin 2)) 0 0 = 1 := by simp [ptrMat]
    have e1 : (ptrMat ℝ (id : Fin 2 → Fin 2)) 0 1 = 0 := by simp [ptrMat]
    have a0 : (!![(1 - δ) ^ k, 1 - (1 - δ) ^ k; 0, 1] : Matrix (Fin 2) (Fin 2) ℝ) 0 0 =
        (1 - δ) ^ k := rfl
    have a1 : (!![(1 - δ) ^ k, 1 - (1 - δ) ^ k; 0, 1] : Matrix (Fin 2) (Fin 2) ℝ) 0 1 =
        1 - (1 - δ) ^ k := rfl
    rw [Fin.sum_univ_two, e0, e1, a0, a1, abs_of_nonneg (by linarith), zero_sub, abs_neg,
      abs_of_nonneg (by linarith)]
    ring

end Stochastic

/-! ## 3. Gradient path length

`Tree.depth` counts products between the root and the deepest leaf.  A context `Ctx` is a
bracketing with one leaf removed, so the root is a function of that leaf. -/

namespace Tree

variable {M : Type*}

/-- The sequential schedule: fold the next thought into the finished prefix.  (Restated
from `Hierarchy.lean`.) -/
def comb (x : M) : List M → Tree M
  | [] => leaf x
  | y :: ys => comb' (node (leaf x) (leaf y)) ys
where
  /-- Fold the rest into a finished prefix tree. -/
  comb' (t : Tree M) : List M → Tree M
    | [] => t
    | y :: ys => comb' (node t (leaf y)) ys

theorem comb'_leaves (t : Tree M) (ys : List M) : (comb.comb' t ys).leaves = t.leaves ++ ys := by
  induction ys generalizing t with
  | nil => simp [comb.comb']
  | cons y ys ih => simp [comb.comb', ih, leaves]

theorem comb'_depth (t : Tree M) (ys : List M) :
    (comb.comb' t ys).depth = t.depth + ys.length := by
  induction ys generalizing t with
  | nil => simp [comb.comb']
  | cons y ys ih =>
    simp only [comb.comb', ih, depth, List.length_cons]
    omega

theorem comb_leaves (x : M) (ys : List M) : (comb x ys).leaves = x :: ys := by
  cases ys with
  | nil => simp [comb, leaves]
  | cons y ys => simp [comb, comb'_leaves, leaves]

/-- **Item 3.** The sequential comb of `n` thoughts has a leaf `n - 1` products from the
root. -/
theorem comb_depth (x : M) (ys : List M) : (comb x ys).depth = ys.length := by
  cases ys with
  | nil => simp [comb, depth]
  | cons y ys =>
    simp only [comb, comb'_depth, depth, List.length_cons]
    omega

/-- **Item 3.** A balanced bracketing exists in which every leaf is at most `⌈log2 n⌉`
products from the root.  (Restated from `Hierarchy.lean`.) -/
theorem balanced_exists : ∀ (n : ℕ) (xs : List M), xs.length = n → n ≠ 0 →
    ∃ t : Tree M, t.leaves = xs ∧ t.depth ≤ Nat.clog 2 n := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro xs hlen hn
    by_cases h1 : n = 1
    · subst h1
      obtain ⟨x, rfl⟩ := List.length_eq_one_iff.1 hlen
      exact ⟨leaf x, rfl, by simp [depth]⟩
    · have h2 : 2 ≤ n := by omega
      obtain ⟨ta, hta, hda⟩ := ih (n / 2) (by omega) (xs.take (n / 2))
        (by rw [List.length_take, hlen]; omega) (by omega)
      obtain ⟨tb, htb, hdb⟩ := ih (n - n / 2) (by omega) (xs.drop (n / 2))
        (by rw [List.length_drop, hlen]) (by omega)
      refine ⟨node ta tb, by simp [leaves, hta, htb], ?_⟩
      have hc : Nat.clog 2 n = Nat.clog 2 ((n + 2 - 1) / 2) + 1 :=
        Nat.clog_of_two_le (by norm_num) h2
      have m1 : Nat.clog 2 (n / 2) ≤ Nat.clog 2 ((n + 2 - 1) / 2) :=
        Nat.clog_mono_right 2 (by omega)
      have m2 : Nat.clog 2 (n - n / 2) ≤ Nat.clog 2 ((n + 2 - 1) / 2) :=
        Nat.clog_mono_right 2 (by omega)
      rw [hc]
      exact Nat.succ_le_succ (max_le (hda.trans m1) (hdb.trans m2))

/-- A bracketing with one leaf removed. -/
inductive Ctx (M : Type*) : Type _ where
  | hole : Ctx M
  | inL : Ctx M → Tree M → Ctx M
  | inR : Tree M → Ctx M → Ctx M

namespace Ctx

/-- Put a leaf in the hole. -/
def fill : Ctx M → M → Tree M
  | hole, x => leaf x
  | inL c r, x => node (c.fill x) r
  | inR l c, x => node l (c.fill x)

/-- The number of products between the hole and the root: the gradient path length. -/
def depth : Ctx M → ℕ
  | hole => 0
  | inL c _ => c.depth + 1
  | inR _ c => c.depth + 1

/-- The leaves before the hole, in text order. -/
def before : Ctx M → List M
  | hole => []
  | inL c _ => c.before
  | inR l c => l.leaves ++ c.before

/-- The leaves after the hole, in text order. -/
def after : Ctx M → List M
  | hole => []
  | inL c r => c.after ++ r.leaves
  | inR _ c => c.after

theorem leaves_fill : ∀ (c : Ctx M) (x : M), (c.fill x).leaves = c.before ++ x :: c.after
  | hole, _ => rfl
  | inL c r, x => by simp [fill, leaves, before, after, leaves_fill c x]
  | inR l c, x => by simp [fill, leaves, before, after, leaves_fill c x]

/-- The path of a leaf is no longer than the depth of the bracketing. -/
theorem depth_le : ∀ (c : Ctx M) (x : M), c.depth ≤ (c.fill x).depth
  | hole, _ => Nat.zero_le _
  | inL c r, x => by
    have := depth_le c x
    simp only [depth, fill, Tree.depth]; omega
  | inR l c, x => by
    have := depth_le c x
    simp only [depth, fill, Tree.depth]; omega

theorem eval_fill [Monoid M] (c : Ctx M) (x : M) :
    (c.fill x).eval = c.before.prod * x * c.after.prod := by
  rw [eval_eq_prod, leaves_fill]; simp [mul_assoc]

/-- **Item 3, the derivative.** The root is affine in each leaf: a perturbation `d` of one
leaf changes the root by exactly `L * d * R`, where `L` and `R` are the products of the
leaves before and after it.  `L` and `R` do not mention the bracketing. -/
theorem root_affine {A : Type*} [Ring A] (c : Ctx A) (x d : A) :
    (c.fill (x + d)).eval - (c.fill x).eval = c.before.prod * d * c.after.prod := by
  rw [eval_fill, eval_fill]; noncomm_ring

/-- **Item 3, what path length does NOT change.** Two bracketings of the same text give the
same derivative of the root in a leaf, whatever the two path lengths are. -/
theorem leaf_signal_bracketing_free {A : Type*} [Ring A] (c c' : Ctx A)
    (h1 : c.before = c'.before) (h2 : c.after = c'.after) (x d : A) :
    (c.fill (x + d)).eval - (c.fill x).eval = (c'.fill (x + d)).eval - (c'.fill x).eval := by
  rw [root_affine, root_affine, h1, h2]

/-- **Item 3, no explosion.** If every OTHER leaf is non-expansive, a perturbation `d` of
one leaf moves the root by at most `‖d‖`.  Any path length, any bracketing. -/
theorem leaf_signal_le {A : Type*} [SeminormedRing A] :
    ∀ (c : Ctx A), (∀ y ∈ c.before ++ c.after, ‖y‖ ≤ 1) → ∀ x d : A,
      ‖(c.fill (x + d)).eval - (c.fill x).eval‖ ≤ ‖d‖
  | hole, _, x, d => by simp [fill, eval]
  | inL c r, h, x, d => by
    have ih := leaf_signal_le c (fun y hy => h y (by
      simp only [before, after, List.mem_append] at hy ⊢; tauto)) x d
    have hr : ‖r.eval‖ ≤ 1 := by
      simpa using norm_eval_le zero_le_one r fun y hy => h y (by
        simp only [before, after, List.mem_append]; tauto)
    simp only [fill, eval, ← sub_mul]
    exact (norm_mul_le _ _).trans
      ((mul_le_mul ih hr (norm_nonneg _) (norm_nonneg _)).trans (by simp))
  | inR l c, h, x, d => by
    have ih := leaf_signal_le c (fun y hy => h y (by
      simp only [before, after, List.mem_append] at hy ⊢; tauto)) x d
    have hl : ‖l.eval‖ ≤ 1 := by
      simpa using norm_eval_le zero_le_one l fun y hy => h y (by
        simp only [before, after, List.mem_append]; tauto)
    simp only [fill, eval, ← mul_sub]
    exact (norm_mul_le _ _).trans
      ((mul_le_mul hl ih (norm_nonneg _) zero_le_one).trans (by simp))

end Ctx

end Tree

section Vanish

variable {n : Type*} [Fintype n] [DecidableEq n]

attribute [local instance] Matrix.linftyOpNormedRing

/-- **Item 3, no explosion, stochastic form.** All other leaves row-stochastic: if every
row of the leaf perturbation has L1 norm at most `ε`, so has every row of the change of
the root. -/
theorem stochastic_leaf_signal_le (c : Tree.Ctx (Matrix n n ℝ))
    (h : ∀ P ∈ c.before ++ c.after, RowStochastic P) (x d : Matrix n n ℝ) {ε : ℝ}
    (hε : 0 ≤ ε) (hd : ∀ i, ∑ j, |d i j| ≤ ε) :
    ∀ i, ∑ j, |((c.fill (x + d)).eval - (c.fill x).eval) i j| ≤ ε :=
  (linfty_le_iff _ hε).1
    ((Tree.Ctx.leaf_signal_le c (fun P hP => (h P hP).norm_le_one) x d).trans
      ((linfty_le_iff _ hε).2 hd))

omit [DecidableEq n] in
/-- Zero row sums survive a right factor whose rows sum to 1. -/
theorem zeroRow_mul {d P : Matrix n n ℝ} (hd : ∀ i, ∑ j, d i j = 0)
    (hP : ∀ i, ∑ j, P i j = 1) : ∀ i, ∑ j, (d * P) i j = 0 := by
  intro i
  simp only [Matrix.mul_apply]
  rw [Finset.sum_comm]
  simp_rw [← Finset.mul_sum, hP, mul_one]
  exact hd i

omit [DecidableEq n] in
/-- A perturbation with zero row sums dies on a factor whose rows are all equal. -/
theorem zeroRow_mul_const {d K : Matrix n n ℝ} (hd : ∀ i, ∑ j, d i j = 0)
    (hK : ∀ i i' j, K i j = K i' j) : d * K = 0 := by
  ext i j
  rw [Matrix.mul_apply]
  have : ∀ k, d i k * K k j = d i k * K i j := fun k => by rw [hK k i j]
  simp_rw [this, ← Finset.sum_mul, hd i]
  simp

/-- **Item 3, the gradient can vanish exactly.** The change `d` of a leaf has zero row sums
(a difference of two stochastic matrices has).  If some EARLIER block (a factor to the
right) has all rows equal (rank 1: the constant map), with stochastic blocks in between,
the root does not move at all.  No bracketing changes this (`leaf_signal_bracketing_free`). -/
theorem leaf_signal_vanishes (c : Tree.Ctx (Matrix n n ℝ)) (pre rest : List (Matrix n n ℝ))
    (K : Matrix n n ℝ) (hafter : c.after = pre ++ K :: rest)
    (hpre : ∀ P ∈ pre, ∀ i, ∑ j, P i j = 1) (hK : ∀ i i' j, K i j = K i' j)
    (x d : Matrix n n ℝ) (hd : ∀ i, ∑ j, d i j = 0) :
    (c.fill (x + d)).eval - (c.fill x).eval = 0 := by
  have hz : ∀ (pre : List (Matrix n n ℝ)), (∀ P ∈ pre, ∀ i, ∑ j, P i j = 1) →
      ∀ d : Matrix n n ℝ, (∀ i, ∑ j, d i j = 0) → ∀ i, ∑ j, (d * pre.prod) i j = 0 := by
    intro pre
    induction pre with
    | nil => intro _ d hd; simpa using hd
    | cons P ps ih =>
      intro hP d hd
      rw [List.prod_cons, ← Matrix.mul_assoc]
      exact ih (fun Q hQ => hP Q (List.mem_cons_of_mem _ hQ)) _
        (zeroRow_mul hd (hP P List.mem_cons_self))
  rw [Tree.Ctx.root_affine, hafter, List.prod_append, List.prod_cons]
  have := zeroRow_mul_const (hz pre hpre d hd) hK
  calc c.before.prod * d * (pre.prod * (K * rest.prod))
      = c.before.prod * (d * pre.prod * K) * rest.prod := by simp only [Matrix.mul_assoc]
    _ = 0 := by rw [this]; simp

/-- **Item 3, "the constant map forgets its input".** If an earlier block made every
register read register `c`, then every later stochastic thought `P` composes to the same
product: `P * K = K`. -/
theorem stochastic_mul_const (P : Matrix n n ℝ) (hP : ∀ i, ∑ j, P i j = 1) (c : n) :
    P * ptrMat ℝ (fun _ : n => c) = ptrMat ℝ (fun _ : n => c) := by
  ext i j
  simp [Matrix.mul_apply, ptrMat, hP]

/-- The other side: a LATER constant block keeps one row of the leaf (row `c`) and drops
the others. -/
theorem const_mul (P : Matrix n n ℝ) (c : n) (i j : n) :
    (ptrMat ℝ (fun _ : n => c) * P) i j = P c j := ptrMat_mul_apply _ P i j

end Vanish

/-! ## 4. Delta-rule writes as composable thoughts -/

section Delta

set_option linter.unusedSectionVars false

variable {n m K : Type*} [Fintype n] [DecidableEq n]

/-- The affine map `S ↦ A * S + B` on `d_k × d_v` memories. -/
@[ext]
structure AffPair (n m K : Type*) where
  A : Matrix n n K
  B : Matrix n m K

namespace AffPair

variable [Ring K]

/-- `p * q` is "`q` first, then `p`": `(A₂, B₂) * (A₁, B₁) = (A₂ A₁, A₂ B₁ + B₂)`. -/
instance : Mul (AffPair n m K) := ⟨fun p q => ⟨p.A * q.A, p.A * q.B + p.B⟩⟩

instance : One (AffPair n m K) := ⟨⟨1, 0⟩⟩

@[simp] theorem mul_A (p q : AffPair n m K) : (p * q).A = p.A * q.A := rfl
@[simp] theorem mul_B (p q : AffPair n m K) : (p * q).B = p.A * q.B + p.B := rfl
@[simp] theorem one_A : (1 : AffPair n m K).A = 1 := rfl
@[simp] theorem one_B : (1 : AffPair n m K).B = 0 := rfl

/-- **Item 4.** Affine pairs form a monoid.  No parameter is involved in the compose. -/
instance : Monoid (AffPair n m K) where
  mul_assoc a b c := by
    ext1
    · simp [Matrix.mul_assoc]
    · simp [Matrix.mul_assoc, Matrix.mul_add, add_assoc]
  one_mul a := by ext1 <;> simp
  mul_one a := by ext1 <;> simp

/-- The action on a memory. -/
def act (p : AffPair n m K) (S : Matrix n m K) : Matrix n m K := p.A * S + p.B

theorem act_mul (p q : AffPair n m K) (S : Matrix n m K) : (p * q).act S = p.act (q.act S) := by
  simp [act, Matrix.mul_assoc, Matrix.mul_add, add_assoc]

theorem act_one (S : Matrix n m K) : (1 : AffPair n m K).act S = S := by simp [act]

/-- **Item 4.** The span thought is the product of its steps (the LATEST step on the
left): running the steps in text order equals one action of the product. -/
theorem span_thought (steps : List (AffPair n m K)) (S : Matrix n m K) :
    steps.foldl (fun S p => p.act S) S = steps.reverse.prod.act S := by
  induction steps generalizing S with
  | nil => simp [act_one]
  | cons p ps ih =>
    rw [List.foldl_cons, ih, List.reverse_cons, List.prod_append, List.prod_singleton, act_mul]

/-- **Item 4, text order.** In the opposite monoid the span thought is the plain text-order
product.  `Hierarchy.buildSt_*` and `train_eq_infer` are stated for every monoid, so they
apply to `(AffPair n m K)ᵐᵒᵖ` as they stand. -/
theorem span_thought_text_order (steps : List (AffPair n m K)) (S : Matrix n m K) :
    steps.foldl (fun S p => p.act S) S =
      (steps.map MulOpposite.op).prod.unop.act S := by
  rw [span_thought]
  have : (steps.map MulOpposite.op).prod = MulOpposite.op steps.reverse.prod := by
    rw [MulOpposite.op_list_prod, List.map_reverse, List.reverse_reverse]
  rw [this, MulOpposite.unop_op]

/-- Every bracketing of the steps (in the opposite, text-order monoid) is the same thought:
the train forward (a tree) and the infer forward (a comb, or the binary counter) agree. -/
theorem bracketing_free (t t' : Tree (AffPair n m K)ᵐᵒᵖ) (h : t.leaves = t'.leaves) :
    t.eval = t'.eval := by
  rw [Tree.eval_eq_prod, Tree.eval_eq_prod, h]

/-- One Gated DeltaNet-2 step `S ↦ (I - k (b ⊙ k)ᵀ) D S + k (w ⊙ v)ᵀ` as an affine pair. -/
def deltaStep (k b : n → K) (D : Matrix n n K) (w v : m → K) : AffPair n m K :=
  ⟨(1 - Matrix.vecMulVec k (b * k)) * D, Matrix.vecMulVec k (w * v)⟩

theorem deltaStep_act (k b : n → K) (D : Matrix n n K) (w v : m → K) (S : Matrix n m K) :
    (deltaStep k b D w v).act S =
      (1 - Matrix.vecMulVec k (b * k)) * (D * S) + Matrix.vecMulVec k (w * v) := by
  simp [act, deltaStep, Matrix.mul_assoc]

end AffPair

/-- **Item 4, storage.** An affine-pair thought has `d_k ^ 2 + d_k * d_v` numbers. -/
theorem card_affPair (dk dv : ℕ) :
    Fintype.card (Fin dk × Fin dk ⊕ Fin dk × Fin dv) = dk ^ 2 + dk * dv := by
  simp [sq]

/-! ### The register thought with constants is an affine pair -/

variable [Ring K] {V : Type*}

/-- The affine pair of a register thought, for a value embedding `emb`. -/
def AThought.toAff (emb : V → m → K) (g : AThought n V) : AffPair n m K :=
  ⟨Matrix.of fun i j => Sum.elim (fun j' => if j' = j then 1 else 0) (fun _ => 0) (g i),
    Matrix.of fun i => Sum.elim (fun _ => 0) emb (g i)⟩

/-- **Item 1f / 4.** The matrix form of a program with constants: `S ↦ P * S + B`, where
`P` is a 0/1 matrix with at most one 1 per row and `B` holds the embedded constants.  This
is the affine extension: the constants are one extra block `B`. -/
theorem AThought.toAff_act (emb : V → m → K) (g : AThought n V) (s : n → V) :
    (g.toAff emb).act (Matrix.of fun i => emb (s i)) =
      Matrix.of fun i => emb (g.act s i) := by
  ext i w
  simp only [AffPair.act, AThought.toAff, Matrix.add_apply, Matrix.mul_apply, Matrix.of_apply,
    AThought.act]
  cases h : g i with
  | inl j => simp
  | inr c => simp

/-- Compose of register thoughts is the affine-pair product (later on the left). -/
theorem AThought.toAff_andThen (emb : V → m → K) (g₁ g₂ : AThought n V) :
    (g₁.andThen g₂).toAff emb = g₂.toAff emb * g₁.toAff emb := by
  ext i w
  · simp only [AThought.toAff, AffPair.mul_A, Matrix.mul_apply, Matrix.of_apply,
      AThought.andThen]
    cases h : g₂ i with
    | inl j => simp
    | inr c => simp
  · simp only [AThought.toAff, AffPair.mul_B, Matrix.add_apply, Matrix.mul_apply,
      Matrix.of_apply, AThought.andThen]
    cases h : g₂ i with
    | inl j => simp
    | inr c => simp

end Delta

/-! ### The transpose read -/

section Read

variable {I n m : Type*} [Fintype I] [Fintype m]

/-- The memory `S = ∑ i, k i (v i)ᵀ` of key/value pairs. -/
def memory (k : I → n → ℝ) (v : I → m → ℝ) : Matrix n m ℝ := ∑ i, Matrix.vecMulVec (k i) (v i)

/-- **Item 4, the read, exact.** Reading the memory with a probe `x` on the value side
returns the keys weighted by the overlaps of their values with the probe. -/
theorem read_eq (k : I → n → ℝ) (v : I → m → ℝ) (x : m → ℝ) :
    memory k v *ᵥ x = ∑ i, (v i ⬝ᵥ x) • k i := by
  ext a
  simp only [memory, Matrix.mulVec, dotProduct, Matrix.sum_apply, Matrix.vecMulVec_apply,
    Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun b _ => by ring

/-- **Item 4, the error term, exact.** -/
theorem read_sub (k : I → n → ℝ) (v : I → m → ℝ) (j : I) [DecidableEq I] :
    memory k v *ᵥ v j - k j = ∑ i, (v i ⬝ᵥ v j - if i = j then 1 else 0) • k i := by
  rw [read_eq]
  simp only [sub_smul, Finset.sum_sub_distrib, ite_smul, one_smul, zero_smul,
    Finset.sum_ite_eq', Finset.mem_univ, if_true]

/-- **Item 4, orthonormal values.** The reverse read returns the key. -/
theorem read_orthonormal [DecidableEq I] (k : I → n → ℝ) (v : I → m → ℝ) (j : I)
    (h : ∀ i, v i ⬝ᵥ v j = if i = j then 1 else 0) : memory k v *ᵥ v j = k j := by
  have := read_sub k v j
  simp only [h, sub_self, zero_smul, Finset.sum_const_zero] at this
  exact sub_eq_zero.1 this

/-- **Item 4, the exact condition.** With linearly independent keys, the reverse read of
`v j` returns `k j` iff `v j` has unit length and is orthogonal to every other value. -/
theorem read_exact_iff [DecidableEq I] (k : I → n → ℝ) (v : I → m → ℝ) (j : I)
    (hk : LinearIndependent ℝ k) :
    memory k v *ᵥ v j = k j ↔ ∀ i, v i ⬝ᵥ v j = if i = j then 1 else 0 := by
  constructor
  · intro h i
    have h0 : ∑ i, (v i ⬝ᵥ v j - if i = j then 1 else 0) • k i = 0 := by
      rw [← read_sub, h, sub_self]
    exact sub_eq_zero.1 (Fintype.linearIndependent_iff.1 hk _ h0 i)
  · exact read_orthonormal k v j

/-- **Item 4, nearly orthogonal values.** The read misses the key by at most the sum of the
overlap defects times the key norms (sup norm on keys; `read_sub` is exact, so the same
bound holds in any norm). -/
theorem read_error [DecidableEq I] [Fintype n] (k : I → n → ℝ) (v : I → m → ℝ) (j : I) :
    ‖memory k v *ᵥ v j - k j‖ ≤ ∑ i, |v i ⬝ᵥ v j - if i = j then 1 else 0| * ‖k i‖ := by
  rw [read_sub]
  refine (norm_sum_le _ _).trans (le_of_eq (Finset.sum_congr rfl fun i _ => ?_))
  rw [norm_smul, Real.norm_eq_abs]

/-- **Item 4, many-to-one.** If several keys hold the SAME value (and distinct values are
orthonormal), the reverse read returns the SUM of all those keys: the whole fibre in
superposition, not one key. -/
theorem read_many_to_one [DecidableEq (m → ℝ)] (k : I → n → ℝ) (v : I → m → ℝ) (j : I)
    (h : ∀ i, v i ⬝ᵥ v j = if v i = v j then 1 else 0) :
    memory k v *ᵥ v j = ∑ i ∈ Finset.univ.filter (fun i => v i = v j), k i := by
  rw [read_eq, Finset.sum_filter]
  exact Finset.sum_congr rfl fun i _ => by rw [h i]; split_ifs <;> simp

end Read

/-! ## 5. Sequential convergence under a contraction -/

section Sequential

variable {X : Type*} [MetricSpace X] [CompleteSpace X] [Nonempty X]

/-- The finished states of positions `< i`, built position by position. -/
noncomputable def finishedUpTo (Kc : NNReal) (F : ℕ → (ℕ → X) → X → X)
    (hc : ∀ i h, ContractingWith Kc (F i h)) : ℕ → ℕ → X
  | 0 => fun _ => Classical.arbitrary X
  | i + 1 => Function.update (finishedUpTo Kc F hc i) i
      (ContractingWith.fixedPoint (F i (finishedUpTo Kc F hc i)) (hc i _))

/-- **Item 5a (Emmy's hole).** Position `i` updates its state by `F i h`, where `h` holds
the states of all positions and only positions `< i` are read (causal).  If every update is
a contraction in the position's own state, then there is exactly one joint fixed point
`H`, and the sequential process (iterate position `i` on the FINISHED states of the earlier
positions) converges to `H i` from every start. -/
theorem sequential_converges (Kc : NNReal) (F : ℕ → (ℕ → X) → X → X)
    (hc : ∀ i h, ContractingWith Kc (F i h))
    (hcausal : ∀ i h h', (∀ j < i, h j = h' j) → F i h = F i h') :
    ∃ H : ℕ → X, (∀ i, F i H (H i) = H i) ∧
      (∀ H' : ℕ → X, (∀ i, F i H' (H' i) = H' i) → H' = H) ∧
      ∀ i x, Filter.Tendsto (fun t => (F i H)^[t] x) Filter.atTop (nhds (H i)) := by
  set G := finishedUpTo Kc F hc with hG
  let H : ℕ → X := fun i => G (i + 1) i
  have hstab : ∀ m j, j < m → G m j = H j := by
    intro m
    induction m with
    | zero => intro j hj; omega
    | succ m ih =>
      intro j hj
      by_cases hjm : j = m
      · subst hjm; rfl
      · have : G (m + 1) j = G m j := by
          rw [hG]; simp only [finishedUpTo]; exact Function.update_of_ne hjm _ _
        rw [this]; exact ih j (by omega)
  have hF : ∀ i, F i (G i) = F i H := fun i => hcausal i _ _ fun j hj => hstab i j hj
  have hH : ∀ i, H i = ContractingWith.fixedPoint (F i (G i)) (hc i _) := by
    intro i
    change G (i + 1) i = _
    rw [hG]; simp only [finishedUpTo]; exact Function.update_self _ _ _
  refine ⟨H, fun i => ?_, fun H' hH' => ?_, fun i x => ?_⟩
  · rw [← hF i, hH i]
    exact (hc i (G i)).fixedPoint_isFixedPt
  · funext i
    induction i using Nat.strong_induction_on with
    | _ i ih =>
      have e : F i H' = F i (G i) := (hcausal i _ _ fun j hj => ih j hj).trans (hF i).symm
      rw [hH i]
      exact (hc i (G i)).fixedPoint_unique (by
        change F i (G i) (H' i) = H' i
        rw [← e]; exact hH' i)
  · rw [← hF i, hH i]
    exact (hc i (G i)).tendsto_iterate_fixedPoint x

end Sequential

/-! ## 5b. The dirty-bit active set against the wavefront (Kurt's open item)

A restated chain model (not Kurt's `Forward` structure).  Positions are `0, 1, 2, …` on one
chain; position 0 is the label source.  A state is the set of resolved positions.  In one
pass, an ACTIVE position `j` resolves if a resolved position `j - d` is within reach
(`1 ≤ d ≤ r`) and every position from there up to `j` is active in this pass (the relay
inside a pass).

* Wavefront: pass `t + 1` runs the band `(r t, r (t + 1)]`.
* Dirty-bit rule: pass 1 runs every position; pass `t + 2` runs the positions that have an
  input within reach (`j - d`, `1 ≤ d ≤ r`) whose state CHANGED in pass `t + 1`. -/

section Dirty

/-- One pass of the relay with active set `act`. -/
def relayPass (r : ℕ) (act res : ℕ → Prop) : ℕ → Prop := fun j =>
  res j ∨ ∃ d, 1 ≤ d ∧ d ≤ r ∧ d ≤ j ∧ res (j - d) ∧ ∀ e, e < d → act (j - e)

/-- The dirty-bit rule: `j` is active next pass iff an input within reach just changed. -/
def dirtyNext (r : ℕ) (res res' : ℕ → Prop) : ℕ → Prop := fun j =>
  ∃ d, 1 ≤ d ∧ d ≤ r ∧ d ≤ j ∧ res' (j - d) ∧ ¬ res (j - d)

/-- The dirty-bit schedule: (resolved set after `t` passes, active set of pass `t + 1`). -/
def dirtyState (r : ℕ) : ℕ → (ℕ → Prop) × (ℕ → Prop)
  | 0 => (fun j => j = 0, fun _ => True)
  | t + 1 => (relayPass r (dirtyState r t).2 (dirtyState r t).1,
      dirtyNext r (dirtyState r t).1 (relayPass r (dirtyState r t).2 (dirtyState r t).1))

/-- The wavefront band of pass `t + 1`. -/
def band (r t : ℕ) : ℕ → Prop := fun j => r * t < j ∧ j ≤ r * (t + 1)

/-- The wavefront schedule: resolved set after `t` passes. -/
def waveState (r : ℕ) : ℕ → ℕ → Prop
  | 0 => fun j => j = 0
  | t + 1 => relayPass r (band r t) (waveState r t)

theorem relayPass_prefix {r A : ℕ} {act res : ℕ → Prop} (hres : ∀ j, res j ↔ j ≤ A)
    (hact : ∀ j, A < j → j ≤ A + r → act j) : ∀ j, relayPass r act res j ↔ j ≤ A + r := by
  intro j
  unfold relayPass
  constructor
  · rintro (h | ⟨d, h1, h2, h3, h4, -⟩)
    · have := (hres j).1 h; omega
    · have := (hres (j - d)).1 h4; omega
  · intro hj
    by_cases hA : j ≤ A
    · exact Or.inl ((hres j).2 hA)
    · exact Or.inr ⟨j - A, by omega, by omega, by omega, (hres _).2 (by omega),
        fun e he => hact _ (by omega) (by omega)⟩

theorem dirtyNext_interval {r A : ℕ} (hr : 1 ≤ r) {res res' : ℕ → Prop}
    (h : ∀ j, res j ↔ j ≤ A) (h' : ∀ j, res' j ↔ j ≤ A + r) :
    ∀ j, dirtyNext r res res' j ↔ A + 2 ≤ j ∧ j ≤ A + 2 * r := by
  intro j
  unfold dirtyNext
  constructor
  · rintro ⟨d, h1, h2, h3, h4, h5⟩
    have a := (h' (j - d)).1 h4
    have b : ¬ j - d ≤ A := fun hc => h5 ((h _).2 hc)
    omega
  · rintro ⟨h1, h2⟩
    by_cases hc : j ≤ A + r + 1
    · exact ⟨1, le_refl _, hr, by omega, (h' _).2 (by omega), fun hc' => by
        have := (h _).1 hc'; omega⟩
    · exact ⟨j - (A + r), by omega, by omega, by omega, (h' _).2 (by omega), fun hc' => by
        have := (h _).1 hc'; omega⟩

theorem dirty_inv {r : ℕ} (hr : 1 ≤ r) : ∀ t,
    (∀ j, (dirtyState r t).1 j ↔ j ≤ r * t) ∧
      ∀ j, r * t < j → j ≤ r * t + r → (dirtyState r t).2 j
  | 0 => ⟨fun j => by simp [dirtyState], fun _ _ _ => trivial⟩
  | t + 1 => by
    obtain ⟨h1, h2⟩ := dirty_inv hr t
    have hres : ∀ j, (dirtyState r (t + 1)).1 j ↔ j ≤ r * t + r := relayPass_prefix h1 h2
    refine ⟨fun j => by rw [Nat.mul_succ]; exact hres j, fun j hj1 hj2 => ?_⟩
    rw [Nat.mul_succ] at hj1 hj2
    exact (dirtyNext_interval hr h1 hres j).2 ⟨by omega, by omega⟩

/-- **Item 5b.** The dirty-bit schedule resolves exactly the positions `≤ r t` after `t`
passes. -/
theorem dirty_resolved {r : ℕ} (hr : 1 ≤ r) (t j : ℕ) : (dirtyState r t).1 j ↔ j ≤ r * t :=
  (dirty_inv hr t).1 j

theorem wave_resolved {r : ℕ} : ∀ t j, waveState r t j ↔ j ≤ r * t
  | 0, j => by simp [waveState]
  | t + 1, j => by
    rw [Nat.mul_succ]
    exact relayPass_prefix (wave_resolved t) (fun j h1 h2 => ⟨h1, by rw [Nat.mul_succ]; exact h2⟩) j

/-- **Item 5b, same result.** The dirty-bit rule and the wavefront resolve the same set
after every pass. -/
theorem dirty_resolves_as_wave {r : ℕ} (hr : 1 ≤ r) (t j : ℕ) :
    (dirtyState r t).1 j ↔ waveState r t j := by
  rw [dirty_resolved hr, wave_resolved]

/-- **Item 5b, the active set.** From pass 2 on, the dirty-bit rule runs the interval
`[r t + 2, r t + 2 r]` in pass `t + 2`: `2 r - 1` positions. -/
theorem dirty_active {r : ℕ} (hr : 1 ≤ r) (t j : ℕ) :
    (dirtyState r (t + 1)).2 j ↔ r * t + 2 ≤ j ∧ j ≤ r * t + 2 * r :=
  dirtyNext_interval hr (dirty_resolved hr t)
    (fun j => by rw [← Nat.mul_succ]; exact dirty_resolved hr (t + 1) j) j

/-- **Item 5b.** The dirty set of pass `t + 2` contains the wavefront band of that pass. -/
theorem band_sub_dirty {r : ℕ} (hr : 1 ≤ r) (t j : ℕ) (h : band r (t + 1) j) :
    (dirtyState r (t + 1)).2 j := by
  obtain ⟨h1, h2⟩ := h
  rw [Nat.mul_succ] at h1
  rw [Nat.mul_succ, Nat.mul_succ] at h2
  exact (dirty_active hr t j).2 ⟨by omega, by omega⟩

/-- **Item 5b, the answer.** The dirty-bit active set EQUALS the wavefront band iff the
reach is 1.  With reach `r ≥ 2` it is strictly larger. -/
theorem dirty_eq_band_iff {r : ℕ} (hr : 1 ≤ r) (t : ℕ) :
    (∀ j, (dirtyState r (t + 1)).2 j ↔ band r (t + 1) j) ↔ r = 1 := by
  constructor
  · intro h
    have := (h (r * t + 2)).1 ((dirty_active hr t _).2 ⟨le_refl _, by omega⟩)
    obtain ⟨h1, -⟩ := this
    rw [Nat.mul_succ] at h1
    omega
  · rintro rfl j
    rw [dirty_active (le_refl 1)]
    unfold band
    omega

/-- **Item 5b, the waste.** Every position the dirty-bit rule runs outside the band is
already resolved: the extra `r - 1` evaluations per pass change nothing. -/
theorem dirty_extra_resolved {r : ℕ} (hr : 1 ≤ r) (t j : ℕ)
    (h : (dirtyState r (t + 1)).2 j) (hb : ¬ band r (t + 1) j) :
    (dirtyState r (t + 1)).1 j := by
  rw [dirty_resolved hr, Nat.mul_succ]
  obtain ⟨h1, h2⟩ := (dirty_active hr t j).1 h
  by_contra hc
  exact hb ⟨by rw [Nat.mul_succ]; omega, by rw [Nat.mul_succ, Nat.mul_succ]; omega⟩

end Dirty

/-! ## 6. Additions

Constants as read-only registers, the softmax, the fibre form of the lost signal, the error
of affine pairs, and the sequential process with unfinished inputs. -/

section Lift

variable {ι V : Type*}

/-- A thought with constants, as a pointer on `ι ⊕ V`: each constant is one extra
read-only register that points at itself. -/
def AThought.lift (g : AThought ι V) : ι ⊕ V → ι ⊕ V := Sum.elim g Sum.inr

/-- **Item 1f, stable form.** With the constants as read-only registers, a program with
constants is a plain pointer thought on `R + |V|` registers, and compose is composition
(first block outermost, as for `ptr`).  So `ptrMat_comp`, `stochastic_error_adds` and
`pointer_error_sharp` apply to it unchanged: store `R` rows of length `R + |V|`. -/
theorem AThought.lift_andThen (g₁ g₂ : AThought ι V) :
    (g₁.andThen g₂).lift = g₁.lift ∘ g₂.lift := by
  funext x
  cases x <;> rfl

theorem AThought.lift_act (g : AThought ι V) (s : ι → V) :
    Sum.elim (g.act s) id = Sum.elim s id ∘ g.lift := by
  funext x
  cases x <;> rfl

end Lift

section Softmax

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- A softmax over each row of a matrix of logits. -/
noncomputable def softmaxRows (Z : Matrix n n ℝ) : Matrix n n ℝ :=
  Matrix.of fun i j => Real.exp (Z i j) / ∑ k, Real.exp (Z i k)

omit [DecidableEq n] in
/-- A row softmax of ANY logits is row-stochastic, so the stability theorems hold for every
parameter value, not only near the solution. -/
theorem softmax_rowStochastic [Nonempty n] (Z : Matrix n n ℝ) :
    RowStochastic (softmaxRows Z) := by
  have hpos : ∀ i, 0 < ∑ k, Real.exp (Z i k) := fun i =>
    Finset.sum_pos (fun k _ => Real.exp_pos _) Finset.univ_nonempty
  refine ⟨fun i j => div_nonneg (Real.exp_pos _).le (hpos i).le, fun i => ?_⟩
  simp only [softmaxRows, Matrix.of_apply]
  rw [← Finset.sum_div, div_self (hpos i).ne']

/-- **Item 3, which signal is lost.** Through an earlier pointer block `f`, a leaf
perturbation `d` is summed over the fibres of `f`: entry `(i, j)` of `d * M_f` is the sum
of `d i k` over the registers `k` that `f` sends to `j`. -/
theorem mul_ptrMat_apply (d : Matrix n n ℝ) (f : n → n) (i j : n) :
    (d * ptrMat ℝ f) i j = ∑ k ∈ Finset.univ.filter (fun k => f k = j), d i k := by
  simp [Matrix.mul_apply, ptrMat, Finset.sum_filter]

/-- The leaf signal dies through `f` iff `d` sums to zero on every fibre of `f`: a
correction that only moves mass between registers the earlier text merged has zero
effect on the root, so zero gradient. -/
theorem signal_dies_iff (d : Matrix n n ℝ) (f : n → n) :
    d * ptrMat ℝ f = 0 ↔ ∀ i j, ∑ k ∈ Finset.univ.filter (fun k => f k = j), d i k = 0 := by
  constructor
  · intro h i j; rw [← mul_ptrMat_apply, h]; rfl
  · intro h; ext i j; rw [mul_ptrMat_apply, h]; rfl

end Softmax

/-! ### Affine pairs: the offset error can grow like `n ^ 2` -/

section AffErr

variable {n m : Type*} [Fintype n] [Fintype m] [DecidableEq n]

attribute [local instance] Matrix.linftyOpSeminormedAddCommGroup

omit [DecidableEq n] in
theorem norm_mul_le_of {l k o : Type*} [Fintype l] [Fintype k] [Fintype o]
    (X : Matrix l k ℝ) (Y : Matrix k o ℝ) {a b : ℝ} (hX : ‖X‖ ≤ a) (hY : ‖Y‖ ≤ b) :
    ‖X * Y‖ ≤ a * b :=
  (Matrix.linfty_opNorm_mul X Y).trans
    (mul_le_mul hX hY (norm_nonneg _) ((norm_nonneg _).trans hX))

omit [DecidableEq n] in
/-- **Item 4, error of composed affine pairs.** Leaves `(A, B)` with `‖A‖ ≤ 1` (true and
learned), `‖B‖ ≤ β`, errors `εA` in `A` and `εB` in `B` (max row L1 norm).  For EVERY
bracketing of `n` leaves: the `A` error is at most `n εA`, and the `B` error is at most
`n εB + n (n - 1) / 2 * εA * β`.  The cross term is quadratic in the span length. -/
theorem affine_error {β εA εB : ℝ} (hβ : 0 ≤ β) (hA : 0 ≤ εA) :
    ∀ t : Tree (AffPair n m ℝ × AffPair n m ℝ),
      (∀ p ∈ t.leaves, ‖p.1.A‖ ≤ 1 ∧ ‖p.2.A‖ ≤ 1 ∧ ‖p.1.B‖ ≤ β ∧
        ‖p.1.A - p.2.A‖ ≤ εA ∧ ‖p.1.B - p.2.B‖ ≤ εB) →
      ‖(t.map Prod.fst).eval.A‖ ≤ 1 ∧ ‖(t.map Prod.snd).eval.A‖ ≤ 1 ∧
        ‖(t.map Prod.fst).eval.B‖ ≤ t.leaves.length * β ∧
        ‖(t.map Prod.fst).eval.A - (t.map Prod.snd).eval.A‖ ≤ t.leaves.length * εA ∧
        ‖(t.map Prod.fst).eval.B - (t.map Prod.snd).eval.B‖ ≤
          t.leaves.length * εB +
            (t.leaves.length : ℝ) * ((t.leaves.length : ℝ) - 1) / 2 * εA * β
  | .leaf p, h => by
    obtain ⟨h1, h2, h3, h4, h5⟩ := h p (by simp [Tree.leaves])
    simp only [Tree.map, Tree.eval, Tree.leaves, List.length_singleton, Nat.cast_one, one_mul,
      sub_self, zero_div, zero_mul, add_zero]
    exact ⟨h1, h2, h3, h4, h5⟩
  | .node l r, h => by
    obtain ⟨l1, l2, l3, l4, l5⟩ := affine_error hβ hA l fun p hp => h p (by simp [Tree.leaves, hp])
    obtain ⟨r1, r2, r3, r4, r5⟩ := affine_error hβ hA r fun p hp => h p (by simp [Tree.leaves, hp])
    simp only [Tree.map, Tree.eval, Tree.leaves, List.length_append, Nat.cast_add,
      AffPair.mul_A, AffPair.mul_B]
    set L := (l.map Prod.fst).eval
    set L' := (l.map Prod.snd).eval
    set R := (r.map Prod.fst).eval
    set R' := (r.map Prod.snd).eval
    set a : ℝ := (l.leaves.length : ℝ)
    set b : ℝ := (r.leaves.length : ℝ)
    have ha : 0 ≤ a := Nat.cast_nonneg _
    have eA : L.A * R.A - L'.A * R'.A = (L.A - L'.A) * R.A + L'.A * (R.A - R'.A) := by
      rw [Matrix.sub_mul, Matrix.mul_sub]; abel
    have eB : L.A * R.B + L.B - (L'.A * R'.B + L'.B) =
        (L.A - L'.A) * R.B + L'.A * (R.B - R'.B) + (L.B - L'.B) := by
      rw [Matrix.sub_mul, Matrix.mul_sub]; abel
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · simpa using norm_mul_le_of _ _ l1 r1
    · simpa using norm_mul_le_of _ _ l2 r2
    · calc ‖L.A * R.B + L.B‖ ≤ ‖L.A * R.B‖ + ‖L.B‖ := norm_add_le _ _
        _ ≤ 1 * (b * β) + a * β := add_le_add (norm_mul_le_of _ _ l1 r3) l3
        _ = (a + b) * β := by ring
    · rw [eA]
      calc ‖(L.A - L'.A) * R.A + L'.A * (R.A - R'.A)‖
          ≤ ‖(L.A - L'.A) * R.A‖ + ‖L'.A * (R.A - R'.A)‖ := norm_add_le _ _
        _ ≤ a * εA * 1 + 1 * (b * εA) :=
            add_le_add (norm_mul_le_of _ _ l4 r1) (norm_mul_le_of _ _ l2 r4)
        _ = (a + b) * εA := by ring
    · rw [eB]
      calc ‖(L.A - L'.A) * R.B + L'.A * (R.B - R'.B) + (L.B - L'.B)‖
          ≤ ‖(L.A - L'.A) * R.B‖ + ‖L'.A * (R.B - R'.B)‖ + ‖L.B - L'.B‖ :=
            (norm_add_le _ _).trans (add_le_add (norm_add_le _ _) le_rfl)
        _ ≤ a * εA * (b * β) + 1 * (b * εB + b * (b - 1) / 2 * εA * β) +
              (a * εB + a * (a - 1) / 2 * εA * β) :=
            add_le_add (add_le_add (norm_mul_le_of _ _ l4 r3) (norm_mul_le_of _ _ l2 r5)) l5
        _ = (a + b) * εB + (a + b) * (a + b - 1) / 2 * εA * β := by ring

end AffErr

section AffExample

/-- A `1 × 1` matrix. -/
def sc (x : ℝ) : Matrix (Fin 1) (Fin 1) ℝ := Matrix.of fun _ _ => x

theorem sc_mul (x y : ℝ) : sc x * sc y = sc (x * y) := by
  ext i j; simp [sc, Matrix.mul_apply]

theorem sc_add (x y : ℝ) : sc x + sc y = sc (x + y) := by
  ext i j; simp [sc]

/-- The `k`-fold compose of the scalar affine pair `(a, β)`. -/
theorem scalar_pair_pow (a β : ℝ) (k : ℕ) :
    (⟨sc a, sc β⟩ : AffPair (Fin 1) (Fin 1) ℝ) ^ k =
      ⟨sc (a ^ k), sc (β * ∑ i ∈ Finset.range k, a ^ i)⟩ := by
  induction k with
  | zero => ext i j <;> simp [sc, Subsingleton.elim i j]
  | succ k ih =>
    rw [pow_succ, ih]
    ext1
    · simp [sc_mul, pow_succ]
    · simp only [AffPair.mul_B, sc_mul, sc_add]
      rw [Finset.sum_range_succ]; congr 1; ring

theorem one_sub_pow_ge {ε : ℝ} (h0 : 0 ≤ ε) (h1 : ε ≤ 1) :
    ∀ i : ℕ, (i : ℝ) * ε ≤ 1 → (i : ℝ) * ε / 2 ≤ 1 - (1 - ε) ^ i := by
  have key : ∀ i : ℕ, (1 - ε) ^ i * (1 + i * ε) ≤ 1 := by
    intro i
    induction i with
    | zero => simp
    | succ i ih =>
      have hp : 0 ≤ (1 - ε) ^ i := pow_nonneg (by linarith) _
      have : (1 - ε) * (1 + ((i : ℝ) + 1) * ε) ≤ 1 + i * ε := by nlinarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) i) (mul_nonneg h0 h0), mul_nonneg h0 h0]
      calc (1 - ε) ^ (i + 1) * (1 + ((i + 1 : ℕ) : ℝ) * ε)
          = (1 - ε) ^ i * ((1 - ε) * (1 + ((i : ℝ) + 1) * ε)) := by push_cast; ring
        _ ≤ (1 - ε) ^ i * (1 + i * ε) := mul_le_mul_of_nonneg_left this hp
        _ ≤ 1 := ih
  intro i hi
  have hu0 : 0 ≤ (i : ℝ) * ε := mul_nonneg (Nat.cast_nonneg _) h0
  have hk := key i
  by_contra hc
  rw [not_le] at hc
  have h2 : (1 - (i : ℝ) * ε / 2) * (1 + i * ε) < (1 - ε) ^ i * (1 + i * ε) :=
    mul_lt_mul_of_pos_right (by linarith) (by linarith)
  nlinarith [mul_nonneg hu0 (sub_nonneg.2 hi)]

theorem sum_gap {ε : ℝ} (h0 : 0 ≤ ε) (h1 : ε ≤ 1) :
    ∀ k : ℕ, (k : ℝ) * ε ≤ 1 →
      ε * ((k : ℝ) * ((k : ℝ) - 1) / 4) ≤ k - ∑ i ∈ Finset.range k, (1 - ε) ^ i := by
  intro k
  induction k with
  | zero => intro _; simp
  | succ k ih =>
    intro hk
    push_cast at hk
    have hk' : (k : ℝ) * ε ≤ 1 := by nlinarith
    have a := ih hk'
    have b := one_sub_pow_ge h0 h1 k hk'
    rw [Finset.sum_range_succ]
    push_cast
    nlinarith

/-- **Item 4, the quadratic term is real.** Scalar affine pairs: true leaf `(1, β)`,
learned leaf `(1 - ε, β)`.  Both have `|A| ≤ 1`, the leaf error is `ε` in `A` and `0` in
`B`.  After `k` leaves with `k ε ≤ 1` the offsets differ by at least `β ε k (k - 1) / 4`:
half of the upper bound of `affine_error`.  Errors do NOT just add for affine pairs. -/
theorem affine_error_quadratic {β ε : ℝ} (hβ : 0 ≤ β) (h0 : 0 ≤ ε) (h1 : ε ≤ 1) (k : ℕ)
    (hk : (k : ℝ) * ε ≤ 1) :
    β * ε * ((k : ℝ) * ((k : ℝ) - 1) / 4) ≤
      ((⟨sc 1, sc β⟩ : AffPair (Fin 1) (Fin 1) ℝ) ^ k).B 0 0 -
        ((⟨sc (1 - ε), sc β⟩ : AffPair (Fin 1) (Fin 1) ℝ) ^ k).B 0 0 := by
  rw [scalar_pair_pow, scalar_pair_pow]
  simp only [sc, Matrix.of_apply, one_pow, Finset.sum_const, Finset.card_range, nsmul_eq_mul,
    mul_one]
  have := mul_le_mul_of_nonneg_left (sum_gap h0 h1 k hk) hβ
  linarith [this]

end AffExample

/-! ### The sequential process with unfinished inputs -/

/-- **Item 5a, unfinished inputs.** `f` is the update of a position on FINISHED inputs
(`K`-contraction, fixed point `p`); `f'` is the same update on inputs that are not finished
(`f'` is within `c` of `f` everywhere, for example `c = L η` for inputs within `η` and an
update that is `L`-Lipschitz in its inputs).  Then `t` steps of `f'` end within
`K ^ t * dist x p + c / (1 - K)` of `p`.  The input error is passed on with gain
`L / (1 - K)` per position, which is above 1 unless `L + K < 1`. -/
theorem perturbed_contraction {X : Type*} [PseudoMetricSpace X] {f f' : X → X} {K c : ℝ}
    (hK0 : 0 ≤ K) (hK1 : K < 1) (hf : ∀ x y, dist (f x) (f y) ≤ K * dist x y)
    (hc : ∀ x, dist (f' x) (f x) ≤ c) {p : X} (hp : f p = p) (x : X) :
    ∀ t : ℕ, dist (f'^[t] x) p ≤ K ^ t * dist x p + c / (1 - K)
  | 0 => by
    have : 0 ≤ c := dist_nonneg.trans (hc x)
    have : 0 ≤ c / (1 - K) := div_nonneg this (by linarith)
    simp; linarith
  | t + 1 => by
    have ih := perturbed_contraction hK0 hK1 hf hc hp x t
    rw [Function.iterate_succ_apply']
    have h1 : dist (f' (f'^[t] x)) p ≤ c + K * dist (f'^[t] x) p := by
      calc dist (f' (f'^[t] x)) p ≤ dist (f' (f'^[t] x)) (f (f'^[t] x)) + dist (f (f'^[t] x)) p :=
            dist_triangle _ _ _
        _ ≤ c + K * dist (f'^[t] x) p := by
            refine add_le_add (hc _) ?_
            conv_lhs => rw [← hp]
            exact hf _ _
    have h2 : K * dist (f'^[t] x) p ≤ K * (K ^ t * dist x p + c / (1 - K)) :=
      mul_le_mul_of_nonneg_left ih hK0
    have h3 : c + K * (K ^ t * dist x p + c / (1 - K)) = K ^ (t + 1) * dist x p + c / (1 - K) := by
      have : (1 - K) ≠ 0 := by linarith
      field_simp
      ring
    linarith

/-! ### Which maps copies reach (Howie's theorem for copy programs) -/

section Howie

variable {ι : Type*} [DecidableEq ι]

/-- Appending `x = y` to a program overwrites its pointer at `x` by its pointer at `y`. -/
theorem realise_step {g : ι → ι} (x y : ι) (h : ∃ p : List (Copy ι), ptr p = g) :
    ∃ p : List (Copy ι), ptr p = Function.update g x (g y) := by
  obtain ⟨p, rfl⟩ := h
  refine ⟨p ++ [⟨x, y⟩], ?_⟩
  rw [ptr_append]
  funext i
  by_cases hi : i = x
  · subst hi; simp [ptr, Copy.ptr]
  · simp [ptr, Copy.ptr, Function.update_of_ne hi]

theorem nonfix_lt [Fintype ι] {f g : ι → ι} (hsub : ∀ i, g i ≠ i → f i ≠ i) {u : ι}
    (hu : f u ≠ u) (hgu : g u = u) :
    (Finset.univ.filter fun i => g i ≠ i).card < (Finset.univ.filter fun i => f i ≠ i).card := by
  apply Finset.card_lt_card
  refine ⟨fun i hi => ?_, fun hsup => ?_⟩
  · simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
    exact hsub i hi
  · have := hsup (show u ∈ Finset.univ.filter fun i => f i ≠ i by simp [hu])
    simp [hgu] at this

theorem copies_realise_aux [Fintype ι] : ∀ (N : ℕ) (f : ι → ι),
    (Finset.univ.filter fun i => f i ≠ i).card = N → ¬ Function.Injective f →
      ∃ p : List (Copy ι), ptr p = f := by
  intro N
  induction N using Nat.strong_induction_on with
  | _ N ih =>
    intro f hN hf
    subst hN
    have IH : ∀ g : ι → ι, (Finset.univ.filter fun i => g i ≠ i).card <
        (Finset.univ.filter fun i => f i ≠ i).card → (¬ Function.Injective g ∨ g = id) →
        ∃ p : List (Copy ι), ptr p = g := by
      intro g hg h
      rcases h with h | rfl
      · exact ih _ hg g rfl h
      · exact ⟨[], rfl⟩
    have hpair : ∃ x y, x ≠ y ∧ f x = f y ∧ f x ≠ x := by
      simp only [Function.Injective, not_forall] at hf
      obtain ⟨a, b, hab, hne⟩ := hf
      by_cases ha : f a = a
      · refine ⟨b, a, fun h => hne h.symm, hab.symm, ?_⟩
        rw [← hab, ha]; exact hne
      · exact ⟨a, b, hne, hab, ha⟩
    obtain ⟨x, y, hxy, hfxy, hfx⟩ := hpair
    have hsub1 : ∀ i, Function.update f x x i ≠ i → f i ≠ i := by
      intro i hi
      by_cases hix : i = x
      · subst hix; simp at hi
      · rwa [Function.update_of_ne hix] at hi
    by_cases h1 : ¬ Function.Injective (Function.update f x x) ∨ Function.update f x x = id
    · have := realise_step x y (IH _ (nonfix_lt hsub1 hfx (Function.update_self _ _ _)) h1)
      have e : Function.update (Function.update f x x) x (Function.update f x x y) = f := by
        rw [Function.update_idem, Function.update_of_ne hxy.symm, ← hfxy,
          Function.update_eq_self]
      rwa [e] at this
    · rw [not_or, not_not] at h1
      obtain ⟨hinj, hnid⟩ := h1
      have hsurj : Function.Surjective (Function.update f x x) :=
        Finite.surjective_of_injective hinj
      by_cases hfy : f y = y
      · -- `f x = y = f y`, and off `x` the map is a non-identity permutation
        obtain ⟨u, hu⟩ := Function.ne_iff.1 hnid
        have hux : u ≠ x := by
          rintro rfl; simp at hu
        rw [Function.update_of_ne hux, id] at hu
        have hvx : f u ≠ x := by
          intro h
          have : Function.update f x x u = Function.update f x x x := by
            rw [Function.update_of_ne hux, Function.update_self, h]
          exact hux (hinj this)
        obtain ⟨t, ht⟩ := hsurj u
        have htx : t ≠ x := by
          rintro rfl; rw [Function.update_self] at ht; exact hux ht.symm
        rw [Function.update_of_ne htx] at ht
        have htu : t ≠ u := by
          rintro rfl; exact hu ht
        set g := Function.update f x (f u) with hg
        set g' := Function.update g u u with hg'
        have hg't : g' t = u := by
          rw [hg', Function.update_of_ne htu, hg, Function.update_of_ne htx, ht]
        have hninj : ¬ Function.Injective g' := fun hi =>
          htu (hi (hg't.trans (by rw [hg', Function.update_self])))
        have hsub : ∀ i, g' i ≠ i → f i ≠ i := by
          intro i hi
          by_cases hiu : i = u
          · subst hiu; exact hu
          · rw [hg', Function.update_of_ne hiu, hg] at hi
            by_cases hix : i = x
            · subst hix; exact hfx
            · rwa [Function.update_of_ne hix] at hi
        have s1 := realise_step u x (IH g' (nonfix_lt hsub hu (Function.update_self _ _ _))
          (Or.inl hninj))
        have e1 : Function.update g' u (g' x) = g := by
          rw [hg', Function.update_idem, Function.update_of_ne hux.symm]
          have : g x = g u := by
            rw [hg, Function.update_self, Function.update_of_ne hux]
          rw [this, Function.update_eq_self]
        rw [e1] at s1
        have s2 := realise_step x y s1
        have e2 : Function.update g x (g y) = f := by
          rw [hg, Function.update_idem, Function.update_of_ne hxy.symm, ← hfxy,
            Function.update_eq_self]
        rwa [e2] at s2
      · -- fix `y` instead
        obtain ⟨u, hu⟩ := hsurj y
        have hux : u ≠ x := by
          rintro rfl; rw [Function.update_self] at hu; exact hxy hu
        rw [Function.update_of_ne hux] at hu
        have huy : u ≠ y := by
          rintro rfl; exact hfy hu
        have hninj : ¬ Function.Injective (Function.update f y y) := fun hi =>
          huy (hi (by rw [Function.update_of_ne huy, Function.update_self, hu]))
        have hsub2 : ∀ i, Function.update f y y i ≠ i → f i ≠ i := by
          intro i hi
          by_cases hiy : i = y
          · subst hiy; simp at hi
          · rwa [Function.update_of_ne hiy] at hi
        have := realise_step y x (IH _ (nonfix_lt hsub2 hfy (Function.update_self _ _ _))
          (Or.inl hninj))
        have e : Function.update (Function.update f y y) y (Function.update f y y x) = f := by
          rw [Function.update_idem, Function.update_of_ne hxy, hfxy, Function.update_eq_self]
        rwa [e] at this

/-- **Item 1, what copies reach.** On finitely many registers, the pointer thoughts of
copy-only programs are exactly the identity and ALL non-injective maps. -/
theorem copies_realise_iff [Fintype ι] (f : ι → ι) :
    (∃ p : List (Copy ι), ptr p = f) ↔ (f = id ∨ ¬ Function.Injective f) := by
  constructor
  · rintro ⟨p, rfl⟩
    by_cases h : Function.Injective (ptr p)
    · exact Or.inl (ptr_injective_imp_id p h)
    · exact Or.inr h
  · rintro (rfl | h)
    · exact ⟨[], rfl⟩
    · exact copies_realise_aux _ f rfl h

/-- **Item 1, what swaps add.** The maps that no copy-only program reaches are exactly the
non-identity permutations (`R! - 1` of the `R ^ R` maps).  Swaps add these and nothing
else; the storage of the thought does not change. -/
theorem swaps_add_iff [Fintype ι] (f : ι → ι) :
    (¬ ∃ p : List (Copy ι), ptr p = f) ↔ (Function.Bijective f ∧ f ≠ id) := by
  rw [copies_realise_iff, not_or, not_not, Finite.injective_iff_bijective, and_comm]

end Howie

end TulExploration.ThoughtAlgebra

#print axioms TulExploration.ThoughtAlgebra.Copy.exec_eq
#print axioms TulExploration.ThoughtAlgebra.execBlock_eq
#print axioms TulExploration.ThoughtAlgebra.ptr_append
#print axioms TulExploration.ThoughtAlgebra.execBlock_append
#print axioms TulExploration.ThoughtAlgebra.pullback_injective
#print axioms TulExploration.ThoughtAlgebra.block_map_eq_iff
#print axioms TulExploration.ThoughtAlgebra.block_map_alphabet_free
#print axioms TulExploration.ThoughtAlgebra.Copy.ptr_injective_imp
#print axioms TulExploration.ThoughtAlgebra.ptr_injective_imp_id
#print axioms TulExploration.ThoughtAlgebra.ptr_image_append
#print axioms TulExploration.ThoughtAlgebra.ptrMat_mul_apply
#print axioms TulExploration.ThoughtAlgebra.ptrMat_comp
#print axioms TulExploration.ThoughtAlgebra.ptrMat_id
#print axioms TulExploration.ThoughtAlgebra.ptrMat_injective
#print axioms TulExploration.ThoughtAlgebra.ptrMat_row_sum
#print axioms TulExploration.ThoughtAlgebra.ptrMat_block
#print axioms TulExploration.ThoughtAlgebra.ptrMat_append
#print axioms TulExploration.ThoughtAlgebra.card_pointer
#print axioms TulExploration.ThoughtAlgebra.pointer_bits
#print axioms TulExploration.ThoughtAlgebra.pointer_entries
#print axioms TulExploration.ThoughtAlgebra.card_all_state_maps
#print axioms TulExploration.ThoughtAlgebra.AThought.act_andThen
#print axioms TulExploration.ThoughtAlgebra.AThought.andThen_assoc
#print axioms TulExploration.ThoughtAlgebra.AThought.inl_andThen
#print axioms TulExploration.ThoughtAlgebra.AThought.andThen_inl
#print axioms TulExploration.ThoughtAlgebra.Stmt.exec_eq
#print axioms TulExploration.ThoughtAlgebra.execStmts_eq
#print axioms TulExploration.ThoughtAlgebra.thoughtOf_append
#print axioms TulExploration.ThoughtAlgebra.card_affine_thought
#print axioms TulExploration.ThoughtAlgebra.swap_is_pullback
#print axioms TulExploration.ThoughtAlgebra.Tree.eval_eq_prod
#print axioms TulExploration.ThoughtAlgebra.Tree.eval_eq_pow
#print axioms TulExploration.ThoughtAlgebra.Tree.norm_eval_le
#print axioms TulExploration.ThoughtAlgebra.Tree.error_le
#print axioms TulExploration.ThoughtAlgebra.Tree.error_adds
#print axioms TulExploration.ThoughtAlgebra.Tree.errSum_le
#print axioms TulExploration.ThoughtAlgebra.Tree.error_le_n_eps
#print axioms TulExploration.ThoughtAlgebra.pow_gap
#print axioms TulExploration.ThoughtAlgebra.error_explodes
#print axioms TulExploration.ThoughtAlgebra.linfty_le_iff
#print axioms TulExploration.ThoughtAlgebra.RowStochastic.norm_le_one
#print axioms TulExploration.ThoughtAlgebra.RowStochastic.mul
#print axioms TulExploration.ThoughtAlgebra.ptrMat_rowStochastic
#print axioms TulExploration.ThoughtAlgebra.stochastic_error_adds
#print axioms TulExploration.ThoughtAlgebra.Close.mul
#print axioms TulExploration.ThoughtAlgebra.dist_ptrMat
#print axioms TulExploration.ThoughtAlgebra.ptrMat_ptrEval
#print axioms TulExploration.ThoughtAlgebra.close_eval
#print axioms TulExploration.ThoughtAlgebra.pointer_error_sharp
#print axioms TulExploration.ThoughtAlgebra.leak_pow
#print axioms TulExploration.ThoughtAlgebra.sharp_example
#print axioms TulExploration.ThoughtAlgebra.Tree.comb_leaves
#print axioms TulExploration.ThoughtAlgebra.Tree.comb_depth
#print axioms TulExploration.ThoughtAlgebra.Tree.balanced_exists
#print axioms TulExploration.ThoughtAlgebra.Tree.Ctx.leaves_fill
#print axioms TulExploration.ThoughtAlgebra.Tree.Ctx.depth_le
#print axioms TulExploration.ThoughtAlgebra.Tree.Ctx.eval_fill
#print axioms TulExploration.ThoughtAlgebra.Tree.Ctx.root_affine
#print axioms TulExploration.ThoughtAlgebra.Tree.Ctx.leaf_signal_bracketing_free
#print axioms TulExploration.ThoughtAlgebra.Tree.Ctx.leaf_signal_le
#print axioms TulExploration.ThoughtAlgebra.stochastic_leaf_signal_le
#print axioms TulExploration.ThoughtAlgebra.zeroRow_mul
#print axioms TulExploration.ThoughtAlgebra.zeroRow_mul_const
#print axioms TulExploration.ThoughtAlgebra.leaf_signal_vanishes
#print axioms TulExploration.ThoughtAlgebra.stochastic_mul_const
#print axioms TulExploration.ThoughtAlgebra.const_mul
#print axioms TulExploration.ThoughtAlgebra.AffPair.act_mul
#print axioms TulExploration.ThoughtAlgebra.AffPair.act_one
#print axioms TulExploration.ThoughtAlgebra.AffPair.span_thought
#print axioms TulExploration.ThoughtAlgebra.AffPair.span_thought_text_order
#print axioms TulExploration.ThoughtAlgebra.AffPair.bracketing_free
#print axioms TulExploration.ThoughtAlgebra.AffPair.deltaStep_act
#print axioms TulExploration.ThoughtAlgebra.card_affPair
#print axioms TulExploration.ThoughtAlgebra.AThought.toAff_act
#print axioms TulExploration.ThoughtAlgebra.AThought.toAff_andThen
#print axioms TulExploration.ThoughtAlgebra.read_eq
#print axioms TulExploration.ThoughtAlgebra.read_sub
#print axioms TulExploration.ThoughtAlgebra.read_orthonormal
#print axioms TulExploration.ThoughtAlgebra.read_exact_iff
#print axioms TulExploration.ThoughtAlgebra.read_error
#print axioms TulExploration.ThoughtAlgebra.read_many_to_one
#print axioms TulExploration.ThoughtAlgebra.sequential_converges
#print axioms TulExploration.ThoughtAlgebra.relayPass_prefix
#print axioms TulExploration.ThoughtAlgebra.dirtyNext_interval
#print axioms TulExploration.ThoughtAlgebra.dirty_inv
#print axioms TulExploration.ThoughtAlgebra.dirty_resolved
#print axioms TulExploration.ThoughtAlgebra.wave_resolved
#print axioms TulExploration.ThoughtAlgebra.dirty_resolves_as_wave
#print axioms TulExploration.ThoughtAlgebra.dirty_active
#print axioms TulExploration.ThoughtAlgebra.band_sub_dirty
#print axioms TulExploration.ThoughtAlgebra.dirty_eq_band_iff
#print axioms TulExploration.ThoughtAlgebra.dirty_extra_resolved
#print axioms TulExploration.ThoughtAlgebra.AffPair.instMonoid
#print axioms TulExploration.ThoughtAlgebra.AThought.lift_andThen
#print axioms TulExploration.ThoughtAlgebra.AThought.lift_act
#print axioms TulExploration.ThoughtAlgebra.softmax_rowStochastic
#print axioms TulExploration.ThoughtAlgebra.mul_ptrMat_apply
#print axioms TulExploration.ThoughtAlgebra.signal_dies_iff
#print axioms TulExploration.ThoughtAlgebra.affine_error
#print axioms TulExploration.ThoughtAlgebra.scalar_pair_pow
#print axioms TulExploration.ThoughtAlgebra.one_sub_pow_ge
#print axioms TulExploration.ThoughtAlgebra.sum_gap
#print axioms TulExploration.ThoughtAlgebra.affine_error_quadratic
#print axioms TulExploration.ThoughtAlgebra.perturbed_contraction
#print axioms TulExploration.ThoughtAlgebra.copies_realise_iff
#print axioms TulExploration.ThoughtAlgebra.swaps_add_iff
