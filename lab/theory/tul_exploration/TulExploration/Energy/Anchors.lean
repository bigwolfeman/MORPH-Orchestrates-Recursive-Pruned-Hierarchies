/-
Copyright (c) 2026 MORPH contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: MORPH theory agent (Grace)
-/
import Mathlib

/-!
# Anchors for the late-call register task

The task.  A document has named blocks.  A block is a list of register statements.  A query
gives an entry state `s` and a register `x`, and asks for register `x` after the block runs
from `s`.  In the kill test the reader sees the block's THOUGHT and the query, not the block.

This file proves the bounds behind the anchor lines of the experiment's chart.  The numbers
are in `lab/theory/energy_tul/anchors/anchors.json` (script `anchors.py`).

## Model

* A statement is a register map `τ : R → R`.  The copy `x = y` is `copy x y`.  A swap is a
  transposition.  A block is a list of statements.
* `src p : R → R` is the SOURCE MAP of block `p`: after `p`, register `x` holds the entry value
  of register `src p x` (`run_eq`, `step_copy`).  `src (a ++ b) = src a ∘ src b`.
* Abstract reader game: maps `g : G` with weights `μ`, queries `q : Q` with weights `ν`,
  answer `ans g q`.  A thought is `f : G → T`.  A reader is `r : T → Q → A`.
  `acc μ ν ans f r` is the probability that the reader is right.

## Main results

Ceilings
* `acc_le_image_card_mul` (i): `acc ≤ (number of distinct thoughts) * A₀` if no blind reader
  beats `A₀`.  `acc_le_threshold` (i, sharper): `acc ≤ θ + (number of distinct thoughts) * M`
  if no fixed answer sheet has expected excess over `θ` above `M` (sphere packing).
  `acc_le_codebook` : a thought with `N` states is a codebook of `N` answer sheets, and the
  best thought sends each map to its best sheet.
* `blind_le_opt`, `blind_opt_attained` (ii): the no-thought ceiling is exactly
  `∑ q, ν q * max_a P(ans = a)`.
* `avg_selfSource` (ii, the number): for `L` uniform copies on `n` registers,
  `P(src x = x) = 1/n + (1 - 1/n)^(L+1)`.  `src_eq_self_of_untouched` : a register that no
  statement writes keeps its entry value.  This is the free shortcut.
* `value_thought_full_of_injective` (iii): a value thought at an INJECTIVE default state is the
  whole source map.  Its ceiling is 1 (`full_map_acc`).  `value_thought_image_card_le` : at a
  default state with `k` distinct values the value thought has at most `k ^ |R|` states.
* `avg_written`, `avg_written_source`, `written_source_uniform` (ii, the recommended query rule):
  a register that the block writes has a UNIFORM source.  On written registers the no-thought
  ceiling is exactly `1/n`, which is chance.
* `kill_test_sound` (iv): accuracy above `N * A₀` implies that the thought tells apart more
  than `N` maps (`N + 1` maps with pairwise different thoughts exist).

Group-likeness
* `value_compositional_of_injective` : at an injective default state the value thought of ANY
  mix of register statements (copies, swaps) is compositional.  The task is then "group-like"
  in Sofia's sense, whatever the fraction of many-to-one statements.
* `value_not_compositional` : if the default state has two equal registers and is not
  constant, the value thought of copy programs is NOT compositional.
* `value_not_compositional_swaps` : the same holds for SWAP programs.  A group is not enough:
  the action on the default state must be free.

Prefix thoughts
* `prefix_thought_eq_value` : the prefix thought at the end of an inner block is the value
  thought of that block at the default "state" `src prefix`.
* `prefix_thoughts_miss_inner_block` : if the prefix merged two registers, two inner blocks
  with different maps have the same prefix thoughts.  `prefix_determines_inner_of_injective` :
  if the prefix is a permutation, prefix thoughts are enough.
-/

namespace TulExploration.Anchors

open Finset

/-! ## 1. Register programs -/

section Programs

variable {R V : Type*}

/-- The copy statement `x = y` as a register map: after it, `x` reads the source of `y`. -/
def copy [DecidableEq R] (x y : R) : R → R := fun z => if z = x then y else z

/-- The source map of a block (statements in text order). -/
def src : List (R → R) → R → R
  | [] => id
  | τ :: rest => τ ∘ src rest

/-- Run a block from entry state `s`: each statement re-reads the registers. -/
def run (p : List (R → R)) (s : R → V) : R → V := p.foldl (fun s τ => s ∘ τ) s

/-- The copy statement does what the text says: register `x` gets the value of `y`. -/
theorem step_copy [DecidableEq R] (s : R → V) (x y : R) :
    s ∘ copy x y = Function.update s x (s y) := by
  funext z
  by_cases h : z = x <;> simp [copy, Function.update, h]

/-- **The block is its source map.**  The exit value of `x` is the entry value of `src p x`. -/
theorem run_eq (p : List (R → R)) (s : R → V) : run p s = s ∘ src p := by
  induction p generalizing s with
  | nil => rfl
  | cons τ rest ih =>
    show run rest (s ∘ τ) = s ∘ (τ ∘ src rest)
    rw [ih]; rfl

theorem src_append (a b : List (R → R)) : src (a ++ b) = src a ∘ src b := by
  induction a with
  | nil => rfl
  | cons τ rest ih => simp [src, ih, Function.comp_assoc]

/-- **The free shortcut.**  A register that no statement of the block writes keeps its entry
value: its source is itself. -/
theorem src_eq_self_of_untouched (p : List (R → R)) (x : R) (h : ∀ τ ∈ p, τ x = x) :
    src p x = x := by
  induction p with
  | nil => rfl
  | cons τ rest ih =>
    have h1 : src rest x = x := ih (fun σ hσ => h σ (List.mem_cons_of_mem _ hσ))
    show τ (src rest x) = x
    rw [h1]; exact h τ List.mem_cons_self

/-! ### The value thought: when it is the whole map, and when it composes -/

/-- **(iii) A value thought at an injective default state is the whole map.**  If the default
entry state `s₀` has `|R|` distinct values, two blocks with the same exit values from `s₀`
have the same source map.  A reader of that value thought can reach accuracy 1.  The kill test
cannot tell such a "value thought" from a map thought. -/
theorem value_thought_full_of_injective (s₀ : R → V) (h₀ : Function.Injective s₀)
    {p p' : List (R → R)} (h : run p s₀ = run p' s₀) : src p = src p' := by
  rw [run_eq, run_eq] at h
  funext x
  exact h₀ (congrFun h x)

/-- **Group-likeness.**  At an injective default state the value thought is compositional,
for every mix of register statements (copies, swaps, any register map). -/
theorem value_compositional_of_injective [Nonempty R] (s₀ : R → V)
    (h₀ : Function.Injective s₀) :
    ∃ comb : (R → V) → (R → V) → (R → V), ∀ a b : List (R → R),
      run (a ++ b) s₀ = comb (run a s₀) (run b s₀) := by
  refine ⟨fun u v => u ∘ (Function.invFun s₀ ∘ v), fun a b => ?_⟩
  simp only [run_eq, src_append]
  funext x
  simp [Function.leftInverse_invFun h₀ (src b x)]

/-- **Not group-like.**  If the default state gives two registers the same value and a third
value differs, NO combine rule exists for the value thoughts of copy programs. -/
theorem value_not_compositional [DecidableEq R] (s₀ : R → V) {i j k : R} (hij : i ≠ j)
    (heq : s₀ i = s₀ j) (hne : s₀ k ≠ s₀ j) :
    ¬ ∃ comb : (R → V) → (R → V) → (R → V), ∀ a b : List (R → R),
      run (a ++ b) s₀ = comb (run a s₀) (run b s₀) := by
  rintro ⟨comb, hc⟩
  have hb : run [copy i i] s₀ = run [copy i j] s₀ := by
    funext z
    by_cases hz : z = i <;> simp [run, copy, hz, heq]
  have h1 := hc [copy i k] [copy i i]
  have h2 := hc [copy i k] [copy i j]
  rw [hb, ← h2] at h1
  have h3 := congrFun h1 i
  simp [run, copy, hij.symm] at h3
  exact hne h3

/-- **Swaps do not save the value thought either.**  Swap programs are a group, but the group
does not act freely on a default state with two equal registers: with the same hypothesis as
`value_not_compositional`, no combine rule exists for the value thoughts of SWAP programs.
The knob is the default state, not the share of many-to-one statements. -/
theorem value_not_compositional_swaps [DecidableEq R] (s₀ : R → V) {i j k : R} (hij : i ≠ j)
    (heq : s₀ i = s₀ j) (hne : s₀ k ≠ s₀ j) :
    ¬ ∃ comb : (R → V) → (R → V) → (R → V), ∀ a b : List (R → R),
      run (a ++ b) s₀ = comb (run a s₀) (run b s₀) := by
  rintro ⟨comb, hc⟩
  have hkj : k ≠ j := fun h => hne (by rw [h])
  have hb : run [] s₀ = run [⇑(Equiv.swap i j)] s₀ := by
    funext z
    show s₀ z = s₀ (Equiv.swap i j z)
    by_cases hz : z = i
    · rw [hz, Equiv.swap_apply_left, heq]
    · by_cases hz' : z = j
      · rw [hz', Equiv.swap_apply_right, heq]
      · rw [Equiv.swap_apply_of_ne_of_ne hz hz']
  have h1 := hc [⇑(Equiv.swap i k)] []
  have h2 := hc [⇑(Equiv.swap i k)] [⇑(Equiv.swap i j)]
  rw [hb, ← h2] at h1
  have h3 := congrFun h1 i
  have e1 : run ([⇑(Equiv.swap i k)] ++ []) s₀ i = s₀ k := by
    show s₀ (Equiv.swap i k i) = s₀ k
    rw [Equiv.swap_apply_left]
  have e2 : run ([⇑(Equiv.swap i k)] ++ [⇑(Equiv.swap i j)]) s₀ i = s₀ j := by
    show s₀ (Equiv.swap i k (Equiv.swap i j i)) = s₀ j
    rw [Equiv.swap_apply_left, Equiv.swap_apply_of_ne_of_ne hij.symm hkj.symm]
  rw [e1, e2] at h3
  exact hne h3

/-! ### Prefix thoughts -/

/-- **(d) A prefix thought is a value thought.**  The prefix map at the end of the inner block
`a` is `src pre ∘ src a`: the exit values of `a` run from the default "state" `src pre`. -/
theorem prefix_thought_eq_value (pre a : List (R → R)) : src (pre ++ a) = run a (src pre) := by
  rw [run_eq, src_append]

/-- **(d) Prefix thoughts miss the inner block.**  If the prefix gave registers `i ≠ j` the
same source, the inner blocks `i = i` and `i = j` have the same prefix thought and different
maps.  A query that enters the inner block with a new state separates them. -/
theorem prefix_thoughts_miss_inner_block [DecidableEq R] (pre : List (R → R)) {i j : R}
    (hij : i ≠ j) (h : src pre i = src pre j) :
    src (pre ++ [copy i i]) = src (pre ++ [copy i j]) ∧ src [copy i i] ≠ src [copy i j] := by
  constructor
  · rw [src_append, src_append]
    funext z
    by_cases hz : z = i <;> simp [src, copy, hz, h]
  · intro hc
    have := congrFun hc i
    simp [src, copy] at this
    exact hij this

/-- **(d) The other side.**  If the prefix is a permutation of the registers (all swaps, or a
lucky copy block), the prefix thoughts give the inner block's map. -/
theorem prefix_determines_inner_of_injective (pre : List (R → R))
    (h : Function.Injective (src pre)) {a a' : List (R → R)}
    (he : src (pre ++ a) = src (pre ++ a')) : src a = src a' := by
  rw [src_append, src_append] at he
  funext x
  exact h (congrFun he x)

end Programs

/-! ## 2. The reader game: accuracy of a thought and a reader -/

section Game

variable {G Q A T : Type*} [Fintype G] [Fintype Q] [DecidableEq A]

/-- The share of queries (weights `ν`) that answer sheet `ρ` gets right on map `g`. -/
def score (ν : Q → ℝ) (ans : G → Q → A) (g : G) (ρ : Q → A) : ℝ :=
  ∑ q, if ρ q = ans g q then ν q else 0

/-- Accuracy of thought `f` and reader `r` (map weights `μ`, query weights `ν`). -/
def acc (μ : G → ℝ) (ν : Q → ℝ) (ans : G → Q → A) (f : G → T) (r : T → Q → A) : ℝ :=
  ∑ g, μ g * score ν ans g (r (f g))

/-- Accuracy of a reader with no thought: one answer sheet `ρ` for every map. -/
def blind (μ : G → ℝ) (ν : Q → ℝ) (ans : G → Q → A) (ρ : Q → A) : ℝ :=
  ∑ g, μ g * score ν ans g ρ

/-- The probability that the answer to query `q` is `a`. -/
def ansMass (μ : G → ℝ) (ans : G → Q → A) (q : Q) (a : A) : ℝ :=
  ∑ g, if ans g q = a then μ g else 0

variable {μ : G → ℝ} {ν : Q → ℝ} {ans : G → Q → A}

omit [Fintype G] in
theorem score_nonneg (hν : ∀ q, 0 ≤ ν q) (g : G) (ρ : Q → A) : 0 ≤ score ν ans g ρ :=
  Finset.sum_nonneg fun q _ => by split_ifs <;> simp [hν q]

theorem blind_eq (ρ : Q → A) : blind μ ν ans ρ = ∑ q, ν q * ansMass μ ans q (ρ q) := by
  simp only [blind, score, ansMass, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun g _ => ?_
  by_cases h : ρ q = ans g q
  · simp [h, mul_comm]
  · simp [h, Ne.symm h]

/-- **(ii) The no-thought ceiling.**  No blind reader beats `∑ q, ν q * max_a P(ans q = a)`. -/
theorem blind_le_opt [Fintype A] [Nonempty A] (hν : ∀ q, 0 ≤ ν q) (ρ : Q → A) :
    blind μ ν ans ρ ≤ ∑ q, ν q * Finset.univ.sup' Finset.univ_nonempty (ansMass μ ans q) := by
  rw [blind_eq]
  exact Finset.sum_le_sum fun q _ =>
    mul_le_mul_of_nonneg_left (Finset.le_sup' _ (Finset.mem_univ _)) (hν q)

/-- **(ii) The no-thought ceiling is reached**: answer each query with its most likely answer. -/
theorem blind_opt_attained [Fintype A] [Nonempty A] :
    ∃ ρ : Q → A,
      blind μ ν ans ρ = ∑ q, ν q * Finset.univ.sup' Finset.univ_nonempty (ansMass μ ans q) := by
  have h : ∀ q, ∃ a, Finset.univ.sup' Finset.univ_nonempty (ansMass μ ans q) = ansMass μ ans q a :=
    fun q => by
      obtain ⟨a, _, ha⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty (ansMass μ ans q)
      exact ⟨a, ha⟩
  choose ρ hρ using h
  exact ⟨ρ, by rw [blind_eq]; simp [hρ]⟩

/-- **A thought with `N` states is a codebook of `N` answer sheets.**  Accuracy is at most the
expected score of the best sheet in the codebook, map by map. -/
theorem acc_le_codebook [DecidableEq T] (hμ : ∀ g, 0 ≤ μ g) (f : G → T)
    (r : T → Q → A) :
    acc μ ν ans f r ≤ ∑ g, μ g *
      (Finset.univ.image f).sup' (Finset.image_nonempty.2 ⟨g, Finset.mem_univ g⟩)
        (fun t => score ν ans g (r t)) := by
  refine Finset.sum_le_sum fun g _ => mul_le_mul_of_nonneg_left ?_ (hμ g)
  exact Finset.le_sup' (fun t => score ν ans g (r t)) (Finset.mem_image_of_mem f (Finset.mem_univ g))

/-- **(i) The counting bound.**  If no blind reader beats `A₀`, a reader with a thought gets
at most `(number of distinct thoughts) * A₀`. -/
theorem acc_le_image_card_mul [DecidableEq T] (hμ : ∀ g, 0 ≤ μ g) (hν : ∀ q, 0 ≤ ν q)
    (f : G → T) (r : T → Q → A) {A₀ : ℝ} (hA : ∀ ρ, blind μ ν ans ρ ≤ A₀) :
    acc μ ν ans f r ≤ (Finset.univ.image f).card * A₀ := by
  have h1 : acc μ ν ans f r ≤ ∑ g, ∑ t ∈ Finset.univ.image f, μ g * score ν ans g (r t) := by
    refine Finset.sum_le_sum fun g _ => ?_
    exact Finset.single_le_sum (f := fun t => μ g * score ν ans g (r t))
      (fun t _ => mul_nonneg (hμ g) (score_nonneg hν g _))
      (Finset.mem_image_of_mem f (Finset.mem_univ g))
  rw [Finset.sum_comm] at h1
  have h2 : ∑ t ∈ Finset.univ.image f, ∑ g, μ g * score ν ans g (r t)
      ≤ ∑ _t ∈ Finset.univ.image f, A₀ := Finset.sum_le_sum fun t _ => hA (r t)
  rw [Finset.sum_const, nsmul_eq_mul] at h2
  exact h1.trans h2

/-- **(i) The sphere-packing bound.**  Fix a threshold `θ`.  If no single answer sheet has
expected excess score over `θ` above `M`, then
`acc ≤ θ + (number of distinct thoughts) * M`.  With `θ = 0` this is the counting bound. -/
theorem acc_le_threshold [DecidableEq T] (hμ : ∀ g, 0 ≤ μ g) (hμ1 : ∑ g, μ g = 1) (f : G → T)
    (r : T → Q → A) (θ : ℝ) {M : ℝ}
    (hM : ∀ ρ, ∑ g, μ g * max (score ν ans g ρ - θ) 0 ≤ M) :
    acc μ ν ans f r ≤ θ + (Finset.univ.image f).card * M := by
  have h1 : acc μ ν ans f r
      ≤ ∑ g, (μ g * θ + ∑ t ∈ Finset.univ.image f, μ g * max (score ν ans g (r t) - θ) 0) := by
    refine Finset.sum_le_sum fun g _ => ?_
    have hs : μ g * max (score ν ans g (r (f g)) - θ) 0
        ≤ ∑ t ∈ Finset.univ.image f, μ g * max (score ν ans g (r t) - θ) 0 :=
      Finset.single_le_sum (f := fun t => μ g * max (score ν ans g (r t) - θ) 0)
        (fun t _ => mul_nonneg (hμ g) (le_max_right _ _))
        (Finset.mem_image_of_mem f (Finset.mem_univ g))
    have hx : score ν ans g (r (f g)) ≤ θ + max (score ν ans g (r (f g)) - θ) 0 := by
      have := le_max_left (score ν ans g (r (f g)) - θ) 0
      linarith
    have := mul_le_mul_of_nonneg_left hx (hμ g)
    rw [mul_add] at this
    linarith
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, hμ1, one_mul, Finset.sum_comm] at h1
  have h2 : ∑ t ∈ Finset.univ.image f, ∑ g, μ g * max (score ν ans g (r t) - θ) 0
      ≤ ∑ _t ∈ Finset.univ.image f, M := Finset.sum_le_sum fun t _ => hM (r t)
  rw [Finset.sum_const, nsmul_eq_mul] at h2
  linarith

/-- **(iv) The kill test is sound.**  If the measured accuracy is above `N * A₀` (`A₀` = the
no-thought ceiling), there are more than `N` maps with pairwise different thoughts.  The
thought holds more than `log₂ N` bits about the block's map. -/
theorem kill_test_sound [DecidableEq T] [DecidableEq G] (hμ : ∀ g, 0 ≤ μ g) (hν : ∀ q, 0 ≤ ν q)
    (f : G → T) (r : T → Q → A) {A₀ : ℝ} (hA0 : 0 ≤ A₀) (hA : ∀ ρ, blind μ ν ans ρ ≤ A₀)
    (N : ℕ) (hacc : N * A₀ < acc μ ν ans f r) :
    ∃ S : Finset G, N < S.card ∧ ∀ g ∈ S, ∀ g' ∈ S, f g = f g' → g = g' := by
  have h1 := acc_le_image_card_mul hμ hν f r hA
  have hN : N < (Finset.univ.image f).card := by
    by_contra hle
    rw [not_lt] at hle
    have : ((Finset.univ.image f).card : ℝ) * A₀ ≤ N * A₀ :=
      mul_le_mul_of_nonneg_right (by exact_mod_cast hle) hA0
    linarith
  obtain ⟨S, -, hinj, himg⟩ := Finset.exists_subset_injOn_image_eq_of_surjOn (f := f) Set.univ
    (Finset.univ.image f) (by
      intro t ht
      obtain ⟨g, -, rfl⟩ := Finset.mem_image.1 (Finset.mem_coe.1 ht)
      exact ⟨g, Set.mem_univ g, rfl⟩)
  refine ⟨S, ?_, fun g hg g' hg' h => hinj hg hg' h⟩
  rw [← himg, Finset.card_image_of_injOn hinj] at hN
  exact hN

/-- **The full-map line.**  A thought that separates all maps lets a reader answer every
query: accuracy `(∑ μ) * (∑ ν)`, which is 1 for probability weights. -/
theorem full_map_acc [Nonempty G] (f : G → T) (hf : Function.Injective f) :
    ∃ r : T → Q → A, acc μ ν ans f r = (∑ g, μ g) * ∑ q, ν q := by
  refine ⟨fun t q => ans (Function.invFun f t) q, ?_⟩
  simp only [acc, score, Function.leftInverse_invFun hf _, if_true, Finset.sum_mul]

end Game

/-! ## 3. The value-thought ceiling for register programs -/

section ValueStates

variable {R V : Type*} [Fintype R] [DecidableEq R] [DecidableEq V]

/-- **(iii) A value thought at a default state with `k` distinct values has at most `k ^ |R|`
states.**  With `acc_le_image_card_mul` and `acc_le_threshold` this bounds its accuracy; with
`k = |R|` (injective default) the bound is void and `value_thought_full_of_injective` shows
that the ceiling is 1. -/
theorem value_thought_image_card_le {G : Type*} [Fintype G] (srcOf : G → R → R) (s₀ : R → V) :
    (Finset.univ.image fun g : G => s₀ ∘ srcOf g).card
      ≤ (Finset.univ.image s₀).card ^ Fintype.card R := by
  have hsub : (Finset.univ.image fun g : G => s₀ ∘ srcOf g)
      ⊆ Fintype.piFinset fun _ : R => Finset.univ.image s₀ := by
    intro v hv
    obtain ⟨g, -, rfl⟩ := Finset.mem_image.1 hv
    exact Fintype.mem_piFinset.2 fun x => Finset.mem_image_of_mem s₀ (Finset.mem_univ _)
  have := Finset.card_le_card hsub
  simpa [Fintype.card_piFinset] using this

end ValueStates

/-! ## 4. The map distribution: the self-source probability of a random copy block -/

section Average

variable {R : Type*} [Fintype R] [DecidableEq R]

/-- The source map of a list of copy statements `(x, y)`, each meaning `x = y`. -/
def srcC (p : List (R × R)) : R → R := src (p.map fun st => copy st.1 st.2)

/-- The uniform average over copy blocks of length `L` (statements independent, target and
source uniform over the registers; `x = x` is allowed). -/
noncomputable def avg : ℕ → (List (R × R) → ℝ) → ℝ
  | 0, F => F []
  | L + 1, F => (∑ st : R × R, avg L fun p => F (st :: p)) / (Fintype.card R : ℝ) ^ 2

omit [DecidableEq R] in
theorem avg_affine [Nonempty R] (L : ℕ) (c d : ℝ) (F : List (R × R) → ℝ) :
    avg L (fun p => c + d * F p) = c + d * avg L F := by
  induction L generalizing F with
  | zero => rfl
  | succ L ih =>
    have hn : (Fintype.card R : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
    simp only [avg, ih, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_prod, nsmul_eq_mul, ← Finset.mul_sum]
    push_cast
    field_simp

omit [DecidableEq R] in
theorem avg_sum {ι : Type*} (s : Finset ι) (L : ℕ) (F : ι → List (R × R) → ℝ) :
    avg L (fun p => ∑ i ∈ s, F i p) = ∑ i ∈ s, avg L (F i) := by
  induction L generalizing F with
  | zero => rfl
  | succ L ih =>
    simp only [avg, ih]
    rw [Finset.sum_comm, Finset.sum_div]

/-- One statement in front of the block: how many of the `n²` statements keep "the source of
`x` is `x`", given the source `j` that the rest of the block gives. -/
theorem count_copy (j x : R) :
    (∑ st : R × R, if copy st.1 st.2 j = x then (1 : ℝ) else 0)
      = 1 + ((Fintype.card R : ℝ) ^ 2 - Fintype.card R) * (if j = x then 1 else 0) := by
  have key : ∀ st : R × R, (if copy st.1 st.2 j = x then (1 : ℝ) else 0)
      = (if st.1 = j then 1 else 0) * (if st.2 = x then 1 else 0)
        + (1 - if st.1 = j then 1 else 0) * (if j = x then 1 else 0) := by
    intro st
    by_cases h1 : st.1 = j
    · simp [copy, h1]
    · simp [copy, h1, Ne.symm h1]
  have s1 : (∑ a : R, ∑ b : R, (if a = j then (1 : ℝ) else 0) * (if b = x then 1 else 0)) = 1 := by
    simp
  have s2 : (∑ a : R, ∑ _b : R, (if a = j then (1 : ℝ) else 0)) = Fintype.card R := by
    simp
  simp only [key, Fintype.sum_prod_type, Finset.sum_add_distrib, sub_mul, one_mul,
    Finset.sum_sub_distrib, ← Finset.sum_mul, s1, s2, Finset.sum_const, Finset.card_univ,
    nsmul_eq_mul, Fintype.card_prod, Nat.cast_mul]
  ring

/-- **(ii) The no-thought line of the copy task.**  For `L` uniform copy statements on
`n = |R|` registers, the probability that register `x` ends with its own entry value's source
is `1/n + (1 - 1/n)^(L+1)`.  With distinct entry values this is the accuracy of the reader
that answers "the entry value of `x`", and no blind reader does better (every other source has
probability `(1 - that) / (n - 1)`, which is smaller). -/
theorem avg_selfSource [Nonempty R] (L : ℕ) (x : R) :
    avg L (fun p => if srcC p x = x then (1 : ℝ) else 0)
      = 1 / (Fintype.card R : ℝ) + (1 - 1 / (Fintype.card R : ℝ)) ^ (L + 1) := by
  have hn : (Fintype.card R : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  induction L with
  | zero => simp [avg, srcC, src]
  | succ L ih =>
    have hstep : ∀ (st : R × R) (p : List (R × R)),
        srcC (st :: p) x = copy st.1 st.2 (srcC p x) := fun st p => rfl
    simp only [avg, hstep]
    rw [← avg_sum]
    simp only [count_copy]
    rw [avg_affine, ih]
    have hq : (1 - 1 / (Fintype.card R : ℝ)) ^ (L + 1 + 1)
        = (1 - 1 / (Fintype.card R : ℝ)) ^ (L + 1) * (1 - 1 / (Fintype.card R : ℝ)) := pow_succ _ _
    rw [hq]
    generalize (1 - 1 / (Fintype.card R : ℝ)) ^ (L + 1) = t
    field_simp
    ring

/-! ### Written registers: the floor is exactly chance

Register `x` is WRITTEN by block `p` if some statement of `p` has target `x`
(`x ∈ p.map Prod.fst`).  The next three theorems give the anchor of the recommended query rule
"ask only about written registers". -/

omit [Fintype R] in
/-- A register that the block does not write has itself as source. -/
theorem srcC_of_not_written (p : List (R × R)) (x : R) (h : x ∉ p.map Prod.fst) :
    srcC p x = x := by
  refine src_eq_self_of_untouched _ x fun τ hτ => ?_
  obtain ⟨st, hst, rfl⟩ := List.mem_map.1 hτ
  have hne : x ≠ st.1 := fun he => h (List.mem_map.2 ⟨st, hst, he.symm⟩)
  simp [copy, hne]

/-- **The share of written registers.**  `P(x is written) = 1 - (1 - 1/n)^L`. -/
theorem avg_written [Nonempty R] (L : ℕ) (x : R) :
    avg L (fun p => if x ∈ p.map Prod.fst then (1 : ℝ) else 0)
      = 1 - (1 - 1 / (Fintype.card R : ℝ)) ^ L := by
  have hn : (Fintype.card R : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  induction L with
  | zero => simp [avg]
  | succ L ih =>
    have hpt : ∀ p : List (R × R),
        (∑ st : R × R, if x ∈ (st :: p).map Prod.fst then (1 : ℝ) else 0)
          = Fintype.card R + ((Fintype.card R : ℝ) ^ 2 - Fintype.card R)
              * (if x ∈ p.map Prod.fst then 1 else 0) := by
      intro p
      by_cases hw : x ∈ p.map Prod.fst
      · simp [hw, pow_two]
      · have key : ∀ st : R × R, (if x ∈ (st :: p).map Prod.fst then (1 : ℝ) else 0)
            = if st.1 = x then 1 else 0 := by
          intro st
          by_cases h1 : st.1 = x
          · simp [h1]
          · simp [hw, h1, Ne.symm h1]
        have s1 : (∑ st : R × R, if st.1 = x then (1 : ℝ) else 0) = Fintype.card R := by
          rw [Fintype.sum_prod_type]
          have hc : ∀ a : R, (∑ _b : R, if a = x then (1 : ℝ) else 0)
              = (Fintype.card R : ℝ) * (if a = x then 1 else 0) := fun a => by
            rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
          simp only [hc, ← Finset.mul_sum, Finset.sum_ite_eq', Finset.mem_univ, if_true, mul_one]
        rw [Finset.sum_congr rfl (fun st _ => key st), s1]
        simp [hw]
    simp only [avg]
    rw [← avg_sum]
    simp only [hpt]
    have hq : (1 - 1 / (Fintype.card R : ℝ)) ^ (L + 1)
        = (1 - 1 / (Fintype.card R : ℝ)) ^ L * (1 - 1 / (Fintype.card R : ℝ)) := pow_succ _ _
    rw [avg_affine, ih, hq]
    generalize (1 - 1 / (Fintype.card R : ℝ)) ^ L = t
    field_simp
    ring

/-- **A written register has a uniform source.**  For `L` uniform copies,
`P(x is written and src x = j) = (1 - (1 - 1/n)^L) / n` for EVERY register `j`. -/
theorem avg_written_source [Nonempty R] (L : ℕ) (x j : R) :
    avg L (fun p => if x ∈ p.map Prod.fst ∧ srcC p x = j then (1 : ℝ) else 0)
      = (1 - (1 - 1 / (Fintype.card R : ℝ)) ^ L) / Fintype.card R := by
  have hn : (Fintype.card R : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  induction L with
  | zero => simp [avg]
  | succ L ih =>
    have hstep : ∀ (st : R × R) (p : List (R × R)),
        srcC (st :: p) x = copy st.1 st.2 (srcC p x) := fun st p => rfl
    have hpt : ∀ p : List (R × R),
        (∑ st : R × R, if x ∈ (st :: p).map Prod.fst ∧ srcC (st :: p) x = j then (1 : ℝ) else 0)
          = 1 + ((Fintype.card R : ℝ) ^ 2 - Fintype.card R)
              * (if x ∈ p.map Prod.fst ∧ srcC p x = j then 1 else 0) := by
      intro p
      by_cases hw : x ∈ p.map Prod.fst
      · simp only [hstep, List.map_cons, List.mem_cons, hw, or_true, true_and]
        exact count_copy _ _
      · have hx : srcC p x = x := srcC_of_not_written p x hw
        have key : ∀ st : R × R,
            (if x ∈ (st :: p).map Prod.fst ∧ srcC (st :: p) x = j then (1 : ℝ) else 0)
              = (if st.1 = x then 1 else 0) * (if st.2 = j then 1 else 0) := by
          intro st
          by_cases h1 : st.1 = x
          · simp [hstep, hx, hw, copy, h1]
          · simp [hw, h1, Ne.symm h1]
        have s1 : (∑ st : R × R, (if st.1 = x then (1 : ℝ) else 0) * (if st.2 = j then 1 else 0))
            = 1 := by
          simp [Fintype.sum_prod_type]
        rw [Finset.sum_congr rfl (fun st _ => key st), s1]
        simp [hw]
    simp only [avg]
    rw [← avg_sum]
    simp only [hpt]
    have hq : (1 - 1 / (Fintype.card R : ℝ)) ^ (L + 1)
        = (1 - 1 / (Fintype.card R : ℝ)) ^ L * (1 - 1 / (Fintype.card R : ℝ)) := pow_succ _ _
    rw [avg_affine, ih, hq]
    generalize (1 - 1 / (Fintype.card R : ℝ)) ^ L = t
    field_simp
    ring

/-- **(ii) The no-thought line on written registers is chance.**  Whatever register `j` a blind
reader names as the source, it is right on a written register with probability `1 / n`. -/
theorem written_source_uniform [Nonempty R] (L : ℕ) (x j : R) :
    avg L (fun p => if x ∈ p.map Prod.fst ∧ srcC p x = j then (1 : ℝ) else 0)
      = avg L (fun p => if x ∈ p.map Prod.fst then (1 : ℝ) else 0) / Fintype.card R := by
  rw [avg_written_source, avg_written]

end Average

end TulExploration.Anchors

#print axioms TulExploration.Anchors.step_copy
#print axioms TulExploration.Anchors.run_eq
#print axioms TulExploration.Anchors.src_append
#print axioms TulExploration.Anchors.src_eq_self_of_untouched
#print axioms TulExploration.Anchors.value_thought_full_of_injective
#print axioms TulExploration.Anchors.value_compositional_of_injective
#print axioms TulExploration.Anchors.value_not_compositional
#print axioms TulExploration.Anchors.value_not_compositional_swaps
#print axioms TulExploration.Anchors.prefix_thought_eq_value
#print axioms TulExploration.Anchors.prefix_thoughts_miss_inner_block
#print axioms TulExploration.Anchors.prefix_determines_inner_of_injective
#print axioms TulExploration.Anchors.blind_le_opt
#print axioms TulExploration.Anchors.blind_opt_attained
#print axioms TulExploration.Anchors.acc_le_codebook
#print axioms TulExploration.Anchors.acc_le_image_card_mul
#print axioms TulExploration.Anchors.acc_le_threshold
#print axioms TulExploration.Anchors.kill_test_sound
#print axioms TulExploration.Anchors.full_map_acc
#print axioms TulExploration.Anchors.value_thought_image_card_le
#print axioms TulExploration.Anchors.count_copy
#print axioms TulExploration.Anchors.avg_selfSource
#print axioms TulExploration.Anchors.avg_written
#print axioms TulExploration.Anchors.avg_written_source
#print axioms TulExploration.Anchors.written_source_uniform
