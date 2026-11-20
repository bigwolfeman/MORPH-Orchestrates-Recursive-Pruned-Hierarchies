/-
Copyright (c) 2026 MORPH contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: MORPH theory agent (Sofia)
-/
import Mathlib

/-!
# The nature of a hierarchy of thoughts: values against maps

## The thesis in one paragraph

Text gives a sequence of spans.  Span `i` has a MAP `f i : Q → Q` ("enter me with `x`, leave
with `f i x`").  There are two things a thought about a span can hold.

* A VALUE: `f i (x)` for the one entry `x` that the earlier text fixed.  Values form an ACT
  of the monoid of maps: `x · f₁ · f₂ · …`.  An act can only be extended on the right, from
  a finished left end.  This is the relay.  It is serial by its algebra.
* A MAP: `f i` itself, a monoid ELEMENT.  Elements can be bracketed in any way
  (associativity), so they can be combined in a tree.  This is a hierarchy.

So "hierarchy" is another word for "associativity", and associativity lives on the maps, not
on the values.

## Main results

Storage (question 1)
* `summary_card_lower` : a span summary that is built before the entry is known, and that a
  reader can use for every entry, needs `|Y| ^ |X|` states (`X` = open entries of the span,
  `Y` = exits).  `value_summary_insufficient` : a state the size of one value fails as soon
  as there are two entries and two exits.  `resolved_value_suffices` : if the entry is known
  first, one value is enough.
* `funMat_comp`, `funMat_injective` : a `k × k` matrix holds any map on `k` states, and the
  matrix product is the composition.  So one width-`d` state, read as a `√d × √d` matrix,
  holds every map of interface width `√d` with an exact, parameter-free, associative compose.

The root theorem (question 4)
* `compositional_summary_is_map` : ANY summary with a combine rule
  (`σ (a ++ b) = comb (σ a) (σ b)`) that lets a reader get even ONE fixed-entry value
  separates all maps.  `compositional_card_lower` : it needs `|Q| ^ |Q|` states.
  `no_value_hierarchy` : no combine rule exists on states the size of a value.  A flat level
  of value thoughts cannot be the leaves of any hierarchy.
* `group_value_compositional` (the honesty check): if the maps are a GROUP acting on itself
  the value `x₀ * prod` IS compositional.  Counting, parity, coordinates on a path: a
  hierarchy buys no storage there.
* `value_relay` : values extend on the right, one map per step.
* `prefix_thoughts_miss_inner_span` : a flat level of prefix thoughts (the sequential
  schedule) cannot serve a read that enters an inner span with a new value.
  `group_prefix_gives_inner_span` : in a group it can.

Cost (question 2)
* `Tree.eval_eq_prod` : every bracketing gives the same thought.  `Tree.cost_add_one` :
  every bracketing of `n` thoughts costs exactly `n - 1` composes.  So a hierarchy buys NO
  FLOPs against the sequential schedule.  `Tree.length_le_two_pow_depth` : serial depth is at
  least `log₂ n`; `Tree.balanced_exists` : depth `⌈log₂ n⌉` exists; `Tree.comb_depth` : the
  sequential schedule has depth `n - 1`.
  `Tree.consistency_forces_assoc` : if two bracketings must agree, the compose is associative.
* `level_sum_le` : the level-parallel forward (pass `l` runs on `n / 2^l` positions) costs at
  most `n` composes in total over all levels.

Mutable against fixed (question 3)
* The append-only binary counter of maps, `buildSt`.  `buildSt_val` : the live thoughts
  compose to the prefix map.  `buildSt_cost` : composes + live thoughts = tokens, so fewer
  than one compose per token.  `buildSt_live` : `2 ^ live ≤ n + 1`, so a read is `log₂ (n+1)`
  thoughts.  `buildSt_log_prefix` : the record of thoughts ever made only grows at its end; no
  finished thought is rewritten.  `buildSt_log_length` : at most `2 n` thoughts are stored.
  `buildSt_log_spans` : every thought is the product of `2 ^ level` tokens in a row and of
  nothing else, so it is final when its span ends.  `live_thoughts_persist` : a read touches
  only thoughts that last.  `train_eq_infer` : any bracketing used in training gives the map
  that the append-only hierarchy holds at inference.

Not formalised: the read of an inner span from at most `2 log₂ n` block thoughts (segment
tree), the parallel prefix down-sweep, and the storage bound for a general dependency graph
(here it is the abstract `summary_card_lower` with `X` = the open entries of the span).
-/

namespace TulExploration.Hierarchy

/-! ## 1. Storage: what a span summary must hold -/

section Storage

variable {C X Y S : Type*}

/-- **Two spans with the same summary look the same to every reader.**  (Nerode.) -/
theorem summary_separates (beh : C → X → Y) (σ : C → S) (read : S → X → Y)
    (hread : ∀ c x, read (σ c) x = beh c x) {c c' : C} (h : σ c = σ c') : beh c = beh c' := by
  funext x
  rw [← hread c x, ← hread c' x, h]

/-- **Storage lower bound.**  The summary `σ c` is built from the span alone (it does not see
the entry `x`).  If a reader can get the exit for every entry from it, and every map from
entries to exits is the map of some span, the summary has at least `|Y| ^ |X|` states:
`|X| * log |Y|` bits, one exit per open entry. -/
theorem summary_card_lower [Fintype X] [DecidableEq X] [Fintype Y] [Fintype S]
    (beh : C → X → Y) (hall : Function.Surjective beh) (σ : C → S) (read : S → X → Y)
    (hread : ∀ c x, read (σ c) x = beh c x) :
    Fintype.card Y ^ Fintype.card X ≤ Fintype.card S := by
  have hsurj : Function.Surjective read := by
    intro g
    obtain ⟨c, rfl⟩ := hall g
    exact ⟨σ c, funext (hread c)⟩
  have h := Fintype.card_le_of_surjective read hsurj
  rwa [Fintype.card_fun] at h

/-- **A value-size state is not enough.**  With two open entries and two exits, a summary
with no more states than there are exits cannot serve every entry. -/
theorem value_summary_insufficient [Fintype X] [DecidableEq X] [Fintype Y] [Fintype S]
    (beh : C → X → Y) (hall : Function.Surjective beh) (σ : C → S) (read : S → X → Y)
    (hread : ∀ c x, read (σ c) x = beh c x)
    (hX : 2 ≤ Fintype.card X) (hY : 2 ≤ Fintype.card Y) :
    Fintype.card Y < Fintype.card S := by
  have h := summary_card_lower beh hall σ read hread
  have h2 : Fintype.card Y ^ 2 ≤ Fintype.card Y ^ Fintype.card X :=
    Nat.pow_le_pow_right (by omega) hX
  have h3 : Fintype.card Y * 2 ≤ Fintype.card Y ^ 2 := by
    rw [pow_two]; exact Nat.mul_le_mul_left _ hY
  omega

/-- **The other side.**  If the entry is known before the summary is made, the value is a
sufficient summary: `|Y|` states. -/
theorem resolved_value_suffices (beh : C → X → Y) :
    ∃ (σ : X → C → Y) (read : Y → Y), ∀ c x, read (σ x c) = beh c x :=
  ⟨fun x c => beh c x, id, fun _ _ => rfl⟩

end Storage

/-! ## 2. The root theorem: a thought that composes must be the map -/

section Root

variable {Q S : Type*}

/-- Run a span (a list of maps, in text order) from entry `x`. -/
def run (c : List (Q → Q)) (x : Q) : Q := c.foldl (fun x f => f x) x

theorem run_append (a b : List (Q → Q)) (x : Q) : run (a ++ b) x = run b (run a x) := by
  simp [run, List.foldl_append]

/-- **The relay.**  A value is extended on the right by one map. -/
theorem value_relay (c : List (Q → Q)) (f : Q → Q) (x : Q) : run (c ++ [f]) x = f (run c x) := by
  simp [run, List.foldl_append]

/-- **A thought that composes must be the map.**  Let `σ` be any summary of spans with a
combine rule: the summary of `a ++ b` is `comb (σ a) (σ b)`.  Let a reader get from it the
value for ONE fixed entry `x₀`.  Then two spans with the same summary have the same map on
EVERY entry.  A hierarchy cannot be built from thoughts that hold less than the map. -/
theorem compositional_summary_is_map (σ : List (Q → Q) → S) (comb : S → S → S) (rd : S → Q)
    (x₀ : Q) (hcomb : ∀ a b, σ (a ++ b) = comb (σ a) (σ b)) (hrd : ∀ c, rd (σ c) = run c x₀)
    {c c' : List (Q → Q)} (h : σ c = σ c') : run c = run c' := by
  funext q
  have h1 := hrd ([fun _ => q] ++ c)
  have h2 := hrd ([fun _ => q] ++ c')
  rw [hcomb, h, ← hcomb, h2] at h1
  simpa [run] using h1.symm

/-- **Size of a thought that composes.**  It has at least `|Q| ^ |Q|` states. -/
theorem compositional_card_lower [Fintype Q] [DecidableEq Q] [Fintype S]
    (σ : List (Q → Q) → S) (comb : S → S → S) (rd : S → Q) (x₀ : Q)
    (hcomb : ∀ a b, σ (a ++ b) = comb (σ a) (σ b)) (hrd : ∀ c, rd (σ c) = run c x₀) :
    Fintype.card Q ^ Fintype.card Q ≤ Fintype.card S := by
  have hinj : Function.Injective (fun f : Q → Q => σ [f]) := by
    intro f g hfg
    have := compositional_summary_is_map σ comb rd x₀ hcomb hrd hfg
    funext x
    exact congrFun this x
  have h := Fintype.card_le_of_injective _ hinj
  rwa [Fintype.card_fun] at h

/-- **No hierarchy of values.**  With two or more values, no combine rule exists on states
the size of one value.  Whatever is trained, a level of value thoughts cannot be combined
into a higher level that still gives the value. -/
theorem no_value_hierarchy [Fintype Q] [DecidableEq Q] (hQ : 2 ≤ Fintype.card Q)
    (σ : List (Q → Q) → Q) (comb : Q → Q → Q) (rd : Q → Q) (x₀ : Q)
    (hcomb : ∀ a b, σ (a ++ b) = comb (σ a) (σ b)) (hrd : ∀ c, rd (σ c) = run c x₀) : False := by
  have h := compositional_card_lower σ comb rd x₀ hcomb hrd
  have h2 : Fintype.card Q ^ 2 ≤ Fintype.card Q ^ Fintype.card Q :=
    Nat.pow_le_pow_right (by omega) hQ
  have h3 : Fintype.card Q * 2 ≤ Fintype.card Q ^ 2 := by
    rw [pow_two]; exact Nat.mul_le_mul_left _ hQ
  omega

/-- **The honesty check: groups.**  If the maps are a group acting on itself, the value
`x₀ * prod` of a span IS compositional.  The value is a coordinate, and a difference of two
coordinates is the map.  On such tasks a hierarchy of maps stores nothing a flat level of
values does not. -/
theorem group_value_compositional {G : Type*} [Group G] (x₀ : G) :
    ∃ comb : G → G → G, ∀ a b : List G,
      x₀ * (a ++ b).prod = comb (x₀ * a.prod) (x₀ * b.prod) :=
  ⟨fun u v => u * x₀⁻¹ * v, fun a b => by simp [List.prod_append, mul_assoc]⟩
/-- **What a flat level of prefix thoughts cannot do: a read of an inner span.**  Two texts
whose prefix maps agree at EVERY position, and whose maps of the span after position 1
differ.  A reader that enters that span with a new value (a late entry, a call of an earlier
passage with a new argument) gets nothing from the prefix thoughts.  It needs the map of the
span itself, which is what a block thought of the hierarchy holds. -/
theorem prefix_thoughts_miss_inner_span :
    ∃ c c' : List (Bool → Bool),
      (∀ i, run (c.take i) = run (c'.take i)) ∧ run (c.drop 1) ≠ run (c'.drop 1) := by
  refine ⟨[fun _ => true, id], [fun _ => true, fun _ => true], ?_, ?_⟩
  · intro i
    funext x
    rcases i with _ | _ | i <;> simp [run]
  · intro h
    have := congrFun h false
    simp [run] at this

/-- **The honesty check again: groups.**  In a group the prefix thoughts give every inner
span: `b = a⁻¹ * (a * b)`.  Prefix coordinates are enough and block thoughts add nothing. -/
theorem group_prefix_gives_inner_span {G : Type*} [Group G] (a b : List G) :
    b.prod = a.prod⁻¹ * (a ++ b).prod := by
  simp [List.prod_append]

end Root

/-! ## 3. A map in a width-`d` state: the matrix thought -/

section MatrixThought

variable {Q : Type*} [Fintype Q] [DecidableEq Q]

/-- The 0/1 matrix of a map: column `j` has its one in row `f j`. -/
def funMat (f : Q → Q) : Matrix Q Q ℕ := Matrix.of fun i j => if f j = i then 1 else 0

/-- **The matrix product is the composition.**  It needs no parameters and it is exactly
associative. -/
theorem funMat_comp (f g : Q → Q) : funMat (f ∘ g) = funMat f * funMat g := by
  ext i j
  simp [funMat, Matrix.mul_apply]

omit [Fintype Q] in
/-- **Nothing is lost.**  A `k × k` matrix holds every map on `k` states. -/
theorem funMat_injective : Function.Injective (funMat : (Q → Q) → Matrix Q Q ℕ) := by
  intro f g h
  funext j
  have := congrFun (congrFun h (f j)) j
  simp only [funMat, Matrix.of_apply, if_true] at this
  by_contra hne
  rw [if_neg (fun h' => hne h'.symm)] at this
  exact one_ne_zero this

end MatrixThought

/-! ## 4. Cost: every bracketing costs the same FLOPs; only the depth differs -/

/-- A bracketing of thoughts: a binary tree with the level-0 thoughts at the leaves. -/
inductive Tree (M : Type*) : Type _ where
  | leaf : M → Tree M
  | node : Tree M → Tree M → Tree M

namespace Tree

variable {M : Type*}

/-- The level-0 thoughts, in text order. -/
def leaves : Tree M → List M
  | leaf x => [x]
  | node a b => leaves a ++ leaves b

/-- The thought at the root. -/
def eval [Mul M] : Tree M → M
  | leaf x => x
  | node a b => eval a * eval b

/-- FLOPs: the number of composes. -/
def cost : Tree M → ℕ
  | leaf _ => 0
  | node a b => cost a + cost b + 1

/-- Serial depth: the longest chain of composes. -/
def depth : Tree M → ℕ
  | leaf _ => 0
  | node a b => max (depth a) (depth b) + 1

/-- **Every bracketing gives the same thought.**  The sequential schedule (a left comb) and
the balanced hierarchy compute the same state, if the compose is associative. -/
theorem eval_eq_prod [Monoid M] : ∀ t : Tree M, t.eval = t.leaves.prod
  | leaf x => by simp [eval, leaves]
  | node a b => by simp [eval, leaves, eval_eq_prod a, eval_eq_prod b]

/-- **Every bracketing costs the same.**  `n` thoughts take exactly `n - 1` composes.  A
hierarchy saves no FLOPs against the sequential schedule. -/
theorem cost_add_one : ∀ t : Tree M, t.cost + 1 = t.leaves.length
  | leaf x => by simp [cost, leaves]
  | node a b => by
    have ha := cost_add_one a
    have hb := cost_add_one b
    simp only [cost, leaves, List.length_append]
    omega

/-- **Serial depth is at least `log₂ n`.** -/
theorem length_le_two_pow_depth : ∀ t : Tree M, t.leaves.length ≤ 2 ^ t.depth
  | leaf x => by simp [leaves, depth]
  | node a b => by
    have ha := length_le_two_pow_depth a
    have hb := length_le_two_pow_depth b
    have h1 : 2 ^ a.depth ≤ 2 ^ max a.depth b.depth :=
      Nat.pow_le_pow_right (by norm_num) (le_max_left _ _)
    have h2 : 2 ^ b.depth ≤ 2 ^ max a.depth b.depth :=
      Nat.pow_le_pow_right (by norm_num) (le_max_right _ _)
    simp only [leaves, depth, List.length_append, pow_succ]
    omega

/-- The sequential schedule: fold the next thought into the finished prefix. -/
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

/-- **The sequential schedule has serial depth `n - 1`.** -/
theorem comb_depth (x : M) (ys : List M) : (comb x ys).depth = ys.length := by
  cases ys with
  | nil => simp [comb, depth]
  | cons y ys =>
    simp only [comb, comb'_depth, depth, List.length_cons]
    omega

/-- **Log depth at the same FLOPs exists.**  Every text of `n ≥ 1` thoughts has a bracketing
of serial depth at most `⌈log₂ n⌉`.  By `cost_add_one` it costs `n - 1` composes, the same as
the sequential schedule; by `length_le_two_pow_depth` no bracketing is shallower. -/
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

/-- **Agreement of two bracketings forces associativity.**  If the training forward (a
balanced tree) and the inference forward (the sequential comb) must give the same thought on
all inputs, the learned compose is associative. -/
theorem consistency_forces_assoc [Mul M]
    (h : ∀ t t' : Tree M, t.leaves = t'.leaves → t.eval = t'.eval) (a b c : M) :
    a * b * c = a * (b * c) :=
  h (node (node (leaf a) (leaf b)) (leaf c)) (node (leaf a) (node (leaf b) (leaf c)))
    (by simp [leaves])

end Tree

/-- **The level-parallel forward costs at most `n` composes.**  Pass `l + 1` of the loop runs
on `n / 2 ^ (l + 1)` positions (one compose each).  Summed over any number of levels this
is at most `n`: less than one full pass. -/
theorem level_sum_le (n k : ℕ) : ∑ l ∈ Finset.range k, n / 2 ^ (l + 1) ≤ n := by
  have key : ∀ k, ∑ l ∈ Finset.range k, n / 2 ^ (l + 1) + n / 2 ^ k ≤ n := by
    intro k
    induction k with
    | zero => simp
    | succ k ih =>
      rw [Finset.sum_range_succ]
      have h : n / 2 ^ (k + 1) = n / 2 ^ k / 2 := by
        rw [pow_succ, Nat.div_div_eq_div_mul]
      omega
  exact le_trans (Nat.le_add_right _ _) (key k)

/-! ## 5. Fixed thoughts: the append-only hierarchy -/

section Counter

variable {M : Type*} [Monoid M]

/-- Add a finished thought of level `l` to the live stack (newest first).  Two live thoughts
of the same level are composed into one NEW thought of the next level. -/
def carry : ℕ → M → List (ℕ × M) → List (ℕ × M)
  | l, x, [] => [(l, x)]
  | l, x, (l', y) :: rest => if l' = l then carry (l + 1) (y * x) rest else (l, x) :: (l', y) :: rest

/-- The number of composes that `carry` makes. -/
def carryCost : ℕ → List (ℕ × M) → ℕ
  | _, [] => 0
  | l, (l', _) :: rest => if l' = l then carryCost (l + 1) rest + 1 else 0

/-- The thoughts that `carry` creates, in the order it creates them. -/
def carryNew : ℕ → M → List (ℕ × M) → List (ℕ × M)
  | l, x, [] => [(l, x)]
  | l, x, (l', y) :: rest => if l' = l then (l, x) :: carryNew (l + 1) (y * x) rest else [(l, x)]

/-- The map that the live stack holds: the product, oldest first. -/
def val : List (ℕ × M) → M
  | [] => 1
  | (_, y) :: rest => val rest * y

/-- The number of tokens under the live stack. -/
def wt : List (ℕ × M) → ℕ
  | [] => 0
  | (l, _) :: rest => 2 ^ l + wt rest

/-- Levels rise strictly from the newest thought to the oldest, and all are at least `a`. -/
def Inc : ℕ → List (ℕ × M) → Prop
  | _, [] => True
  | a, (l, _) :: rest => a ≤ l ∧ Inc (l + 1) rest

theorem val_carry (l : ℕ) (x : M) (s : List (ℕ × M)) : val (carry l x s) = val s * x := by
  induction s generalizing l x with
  | nil => simp [carry, val]
  | cons p rest ih =>
    obtain ⟨l', y⟩ := p
    by_cases h : l' = l
    · simp [carry, h, val, ih, mul_assoc]
    · simp [carry, h, val]

theorem wt_carry (l : ℕ) (x : M) (s : List (ℕ × M)) : wt (carry l x s) = wt s + 2 ^ l := by
  induction s generalizing l x with
  | nil => simp [carry, wt]
  | cons p rest ih =>
    obtain ⟨l', y⟩ := p
    by_cases h : l' = l
    · subst h
      simp only [carry, if_true, ih, wt, pow_succ]
      omega
    · simp only [carry, h, if_false, wt]
      omega

theorem length_carry (l : ℕ) (x : M) (s : List (ℕ × M)) :
    (carry l x s).length + carryCost l s = s.length + 1 := by
  induction s generalizing l x with
  | nil => simp [carry, carryCost]
  | cons p rest ih =>
    obtain ⟨l', y⟩ := p
    by_cases h : l' = l
    · have := ih (l + 1) (y * x)
      simp only [carry, carryCost, h, if_true, List.length_cons]
      omega
    · simp [carry, carryCost, h]

theorem length_carryNew (l : ℕ) (x : M) (s : List (ℕ × M)) :
    (carryNew l x s).length = carryCost l s + 1 := by
  induction s generalizing l x with
  | nil => simp [carryNew, carryCost]
  | cons p rest ih =>
    obtain ⟨l', y⟩ := p
    by_cases h : l' = l
    · simp [carryNew, carryCost, h, ih]
    · simp [carryNew, carryCost, h]

omit [Monoid M] in
/-- **Worst case of one token.**  One arrival makes at most as many composes as there are
live thoughts. -/
theorem carryCost_le (l : ℕ) (s : List (ℕ × M)) : carryCost l s ≤ s.length := by
  induction s generalizing l with
  | nil => simp [carryCost]
  | cons p rest ih =>
    obtain ⟨l', y⟩ := p
    by_cases h : l' = l
    · have := ih (l + 1)
      simp only [carryCost, h, if_true, List.length_cons]
      omega
    · simp [carryCost, h]

omit [Monoid M] in
theorem Inc.mono {a b : ℕ} (hab : a ≤ b) : ∀ {s : List (ℕ × M)}, Inc b s → Inc a s
  | [], _ => trivial
  | (_, _) :: _, h => ⟨hab.trans h.1, h.2⟩

theorem inc_carry (l : ℕ) (x : M) (s : List (ℕ × M)) (hs : Inc l s) : Inc l (carry l x s) := by
  induction s generalizing l x with
  | nil => exact ⟨le_rfl, trivial⟩
  | cons p rest ih =>
    obtain ⟨l', y⟩ := p
    obtain ⟨h1, h2⟩ := hs
    by_cases h : l' = l
    · subst h
      simp only [carry, if_true]
      exact Inc.mono (Nat.le_succ _) (ih (l' + 1) (y * x) h2)
    · simp only [carry, h, if_false]
      exact ⟨le_rfl, by omega, h2⟩

omit [Monoid M] in
/-- A stack with strictly rising levels over `wt` tokens is short: it is the binary
expansion of `wt`. -/
theorem two_pow_length_le (a : ℕ) (s : List (ℕ × M)) (hs : Inc a s) :
    2 ^ a * 2 ^ s.length ≤ wt s + 2 ^ a := by
  induction s generalizing a with
  | nil => simp [wt]
  | cons p rest ih =>
    obtain ⟨l, y⟩ := p
    obtain ⟨h1, h2⟩ := hs
    have ih' := ih (l + 1) h2
    have hA : 2 ^ a ≤ 2 ^ l := Nat.pow_le_pow_right (by norm_num) h1
    have hK : 1 ≤ 2 ^ rest.length := Nat.one_le_two_pow
    simp only [wt, List.length_cons, pow_succ] at ih' ⊢
    obtain ⟨D, hD⟩ := Nat.exists_eq_add_of_le hA
    obtain ⟨E, hE⟩ := Nat.exists_eq_add_of_le hK
    rw [hD, hE] at ih' ⊢
    nlinarith [Nat.zero_le (D * E), Nat.zero_le (2 ^ a * E)]

/-- The state of the append-only hierarchy. -/
structure St (M : Type*) where
  /-- The live thoughts, newest first. -/
  stack : List (ℕ × M)
  /-- Every thought ever made, in order of creation. -/
  log : List (ℕ × M)
  /-- The number of composes so far. -/
  cost : ℕ

/-- One token (one level-0 thought) arrives. -/
def St.push (s : St M) (x : M) : St M :=
  ⟨carry 0 x s.stack, s.log ++ carryNew 0 x s.stack, s.cost + carryCost 0 s.stack⟩

/-- Run the hierarchy over a text, left to right. -/
def buildSt (xs : List M) : St M := xs.foldl St.push ⟨[], [], 0⟩

theorem fold_val (xs : List M) (s : St M) :
    val (xs.foldl St.push s).stack = val s.stack * xs.prod := by
  induction xs generalizing s with
  | nil => simp
  | cons x xs ih => simp [ih, St.push, val_carry, mul_assoc]

theorem fold_wt (xs : List M) (s : St M) :
    wt (xs.foldl St.push s).stack = wt s.stack + xs.length := by
  induction xs generalizing s with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, ih, St.push, wt_carry, List.length_cons]
    omega

theorem fold_inc (xs : List M) (s : St M) (hs : Inc 0 s.stack) :
    Inc 0 (xs.foldl St.push s).stack := by
  induction xs generalizing s with
  | nil => simpa using hs
  | cons x xs ih => exact ih _ (inc_carry 0 x s.stack hs)

theorem fold_cost (xs : List M) (s : St M) :
    (xs.foldl St.push s).stack.length + (xs.foldl St.push s).cost
      = s.stack.length + s.cost + xs.length := by
  induction xs generalizing s with
  | nil => simp
  | cons x xs ih =>
    have := length_carry 0 x s.stack
    simp only [List.foldl_cons, ih, St.push, List.length_cons]
    omega

theorem fold_log_length (xs : List M) (s : St M) :
    (xs.foldl St.push s).log.length + s.cost
      = s.log.length + xs.length + (xs.foldl St.push s).cost := by
  induction xs generalizing s with
  | nil => simp
  | cons x xs ih =>
    have h := ih (s.push x)
    have h2 := length_carryNew 0 x s.stack
    simp only [St.push, List.length_append] at h
    simp only [List.foldl_cons, List.length_cons, St.push]
    omega

theorem fold_log_prefix (xs : List M) (s : St M) : s.log <+: (xs.foldl St.push s).log := by
  induction xs generalizing s with
  | nil => simp
  | cons x xs ih => exact (List.prefix_append _ _).trans (ih (s.push x))

/-- **The live thoughts hold the prefix map.**  Their product is the product of all tokens. -/
theorem buildSt_val (xs : List M) : val (buildSt xs).stack = xs.prod := by
  simp [buildSt, fold_val, val]

/-- **Amortised cost.**  Composes + live thoughts = tokens.  So `n` tokens cost fewer than `n`
composes: under one compose per token. -/
theorem buildSt_cost (xs : List M) : (buildSt xs).stack.length + (buildSt xs).cost = xs.length := by
  simpa [buildSt] using fold_cost xs ⟨[], [], 0⟩

/-- **Read depth.**  At most `log₂ (n + 1)` thoughts are live, so a read of the whole prefix
touches at most that many thoughts. -/
theorem buildSt_live (xs : List M) : 2 ^ (buildSt xs).stack.length ≤ xs.length + 1 := by
  have h := two_pow_length_le 0 (buildSt xs).stack (fold_inc xs ⟨[], [], 0⟩ trivial)
  have hw : wt (buildSt xs).stack = xs.length := by simpa [buildSt, wt] using fold_wt xs ⟨[], [], 0⟩
  simpa [hw] using h

/-- **No finished thought is rewritten.**  The record of thoughts after more text starts with
the record before it. -/
theorem buildSt_log_prefix (xs ys : List M) : (buildSt xs).log <+: (buildSt (xs ++ ys)).log := by
  simp only [buildSt, List.foldl_append]
  exact fold_log_prefix ys _

/-- **Storage.**  The record holds one thought per token and one per compose: under `2 n`. -/
theorem buildSt_log_length (xs : List M) :
    (buildSt xs).log.length = xs.length + (buildSt xs).cost := by
  simpa [buildSt] using fold_log_length xs ⟨[], [], 0⟩

/-- Storage bound in one line: at most `2 n` thoughts ever exist. -/
theorem buildSt_log_le (xs : List M) : (buildSt xs).log.length ≤ 2 * xs.length := by
  have h1 := buildSt_log_length xs
  have h2 := buildSt_cost xs
  omega

/-! ### A thought is the map of its own span, and of nothing else -/

/-- The live stack tiles the text: the thought of level `l` is the product of a block of
exactly `2 ^ l` tokens in a row, and the blocks follow each other in text order. -/
def Blocks : List (ℕ × M) → List M → Prop
  | [], xs => xs = []
  | (l, y) :: rest, xs => ∃ a b, xs = a ++ b ∧ Blocks rest a ∧ b.length = 2 ^ l ∧ y = b.prod

/-- "Thought `p` is the map of a span of `2 ^ level` tokens of the text `ts`." -/
def IsSpanMap (ts : List M) (p : ℕ × M) : Prop :=
  ∃ b, b <:+: ts ∧ b.length = 2 ^ p.1 ∧ p.2 = b.prod

theorem IsSpanMap.mono {ts ts' : List M} (h : ts <:+: ts') {p : ℕ × M} (hp : IsSpanMap ts p) :
    IsSpanMap ts' p := by
  obtain ⟨b, hb, h1, h2⟩ := hp
  exact ⟨b, hb.trans h, h1, h2⟩

theorem blocks_carry (l : ℕ) (x : M) (s : List (ℕ × M)) (xs blk : List M) (hs : Blocks s xs)
    (hl : blk.length = 2 ^ l) (hx : x = blk.prod) : Blocks (carry l x s) (xs ++ blk) := by
  induction s generalizing l x xs blk with
  | nil =>
    simp only [Blocks] at hs
    subst hs
    exact ⟨[], blk, rfl, rfl, hl, hx⟩
  | cons p rest ih =>
    obtain ⟨l', y⟩ := p
    obtain ⟨a, b, rfl, ha, hb, hy⟩ := hs
    by_cases h : l' = l
    · subst h
      simp only [carry, if_true]
      rw [List.append_assoc]
      refine ih (l' + 1) (y * x) a (b ++ blk) ha ?_ ?_
      · rw [List.length_append, hb, hl, pow_succ]; omega
      · rw [List.prod_append, hy, hx]
    · simp only [carry, h, if_false]
      exact ⟨a ++ b, blk, rfl, ⟨a, b, rfl, ha, hb, hy⟩, hl, hx⟩

theorem spans_carryNew (l : ℕ) (x : M) (s : List (ℕ × M)) (xs blk : List M) (hs : Blocks s xs)
    (hl : blk.length = 2 ^ l) (hx : x = blk.prod) :
    ∀ p ∈ carryNew l x s, IsSpanMap (xs ++ blk) p := by
  induction s generalizing l x xs blk with
  | nil =>
    intro p hp
    simp only [carryNew, List.mem_singleton] at hp
    subst hp
    exact ⟨blk, (List.suffix_append _ _).isInfix, hl, hx⟩
  | cons q rest ih =>
    obtain ⟨l', y⟩ := q
    obtain ⟨a, b, rfl, ha, hb, hy⟩ := hs
    intro p hp
    by_cases h : l' = l
    · subst h
      simp only [carryNew, if_true, List.mem_cons] at hp
      rcases hp with rfl | hp
      · exact ⟨blk, (List.suffix_append _ _).isInfix, hl, hx⟩
      · rw [List.append_assoc]
        refine ih (l' + 1) (y * x) a (b ++ blk) ha ?_ ?_ p hp
        · rw [List.length_append, hb, hl, pow_succ]; omega
        · rw [List.prod_append, hy, hx]
    · simp only [carryNew, h, if_false, List.mem_singleton] at hp
      subst hp
      exact ⟨blk, (List.suffix_append _ _).isInfix, hl, hx⟩

theorem fold_blocks (xs : List M) (s : St M) (ts : List M) (h1 : Blocks s.stack ts)
    (h2 : ∀ p ∈ s.log, IsSpanMap ts p) :
    Blocks (xs.foldl St.push s).stack (ts ++ xs) ∧
      ∀ p ∈ (xs.foldl St.push s).log, IsSpanMap (ts ++ xs) p := by
  induction xs generalizing s ts with
  | nil => exact ⟨by simpa using h1, by simpa using h2⟩
  | cons x xs ih =>
    have hb : Blocks (s.push x).stack (ts ++ [x]) :=
      blocks_carry 0 x s.stack ts [x] h1 (by simp) (by simp)
    have hl : ∀ p ∈ (s.push x).log, IsSpanMap (ts ++ [x]) p := by
      intro p hp
      simp only [St.push, List.mem_append] at hp
      rcases hp with hp | hp
      · exact IsSpanMap.mono (List.prefix_append _ _).isInfix (h2 p hp)
      · exact spans_carryNew 0 x s.stack ts [x] h1 (by simp) (by simp) p hp
    have := ih (s.push x) (ts ++ [x]) hb hl
    simpa [List.append_assoc] using this

/-- **The live thoughts tile the text** in blocks of `2 ^ level` tokens. -/
theorem buildSt_blocks (xs : List M) : Blocks (buildSt xs).stack xs := by
  simpa [buildSt] using (fold_blocks xs ⟨[], [], 0⟩ [] rfl (by simp)).1

/-- **A thought is the map of its own span, and of nothing else.**  Every thought ever made
is the product of `2 ^ level` tokens in a row.  It does not depend on the text before the
span or after it.  So it is final when its span ends, and no later text can make a reader's
copy of it stale. -/
theorem buildSt_log_spans (xs : List M) : ∀ p ∈ (buildSt xs).log, IsSpanMap xs p := by
  simpa [buildSt] using (fold_blocks xs ⟨[], [], 0⟩ [] rfl (by simp)).2

theorem carry_subset (l : ℕ) (x : M) (s : List (ℕ × M)) :
    ∀ p ∈ carry l x s, p ∈ s ∨ p ∈ carryNew l x s := by
  induction s generalizing l x with
  | nil => intro p hp; right; simpa [carry, carryNew] using hp
  | cons q rest ih =>
    obtain ⟨l', y⟩ := q
    intro p hp
    by_cases h : l' = l
    · simp only [carry, h, if_true] at hp
      rcases ih (l + 1) (y * x) p hp with h' | h'
      · left; exact List.mem_cons_of_mem _ h'
      · right; simp [carryNew, h, h']
    · simp only [carry, h, if_false, List.mem_cons] at hp
      rcases hp with rfl | hp
      · right; simp [carryNew, h]
      · left; simpa using hp

theorem fold_stack_subset (xs : List M) (s : St M) (hs : ∀ p ∈ s.stack, p ∈ s.log) :
    ∀ p ∈ (xs.foldl St.push s).stack, p ∈ (xs.foldl St.push s).log := by
  induction xs generalizing s with
  | nil => simpa using hs
  | cons x xs ih =>
    refine ih (s.push x) ?_
    intro p hp
    have hp' : p ∈ carry 0 x s.stack := hp
    show p ∈ s.log ++ carryNew 0 x s.stack
    rcases carry_subset 0 x s.stack p hp' with h | h
    · exact List.mem_append.2 (Or.inl (hs p h))
    · exact List.mem_append.2 (Or.inr h)

/-- **A read touches only thoughts that last.**  Every thought that is live after the text
`xs` is in the record after any longer text `xs ++ ys`, unchanged. -/
theorem live_thoughts_persist (xs ys : List M) :
    ∀ p ∈ (buildSt xs).stack, p ∈ (buildSt (xs ++ ys)).log := by
  intro p hp
  have h1 : p ∈ (buildSt xs).log := fold_stack_subset xs ⟨[], [], 0⟩ (by simp) p hp
  exact (buildSt_log_prefix xs ys).subset h1

/-- **Training and inference build the same thought.**  Any bracketing `t` of the text (for
example the balanced tree of a parallel training forward) evaluates to the map that the
append-only hierarchy holds after reading the same text left to right. -/
theorem train_eq_infer (xs : List M) (t : Tree M) (ht : t.leaves = xs) :
    t.eval = val (buildSt xs).stack := by
  rw [buildSt_val, Tree.eval_eq_prod, ht]

end Counter

end TulExploration.Hierarchy

#print axioms TulExploration.Hierarchy.summary_separates
#print axioms TulExploration.Hierarchy.summary_card_lower
#print axioms TulExploration.Hierarchy.value_summary_insufficient
#print axioms TulExploration.Hierarchy.resolved_value_suffices
#print axioms TulExploration.Hierarchy.value_relay
#print axioms TulExploration.Hierarchy.compositional_summary_is_map
#print axioms TulExploration.Hierarchy.compositional_card_lower
#print axioms TulExploration.Hierarchy.no_value_hierarchy
#print axioms TulExploration.Hierarchy.group_value_compositional
#print axioms TulExploration.Hierarchy.funMat_comp
#print axioms TulExploration.Hierarchy.funMat_injective
#print axioms TulExploration.Hierarchy.Tree.eval_eq_prod
#print axioms TulExploration.Hierarchy.Tree.cost_add_one
#print axioms TulExploration.Hierarchy.Tree.length_le_two_pow_depth
#print axioms TulExploration.Hierarchy.Tree.comb_leaves
#print axioms TulExploration.Hierarchy.Tree.comb_depth
#print axioms TulExploration.Hierarchy.Tree.consistency_forces_assoc
#print axioms TulExploration.Hierarchy.level_sum_le
#print axioms TulExploration.Hierarchy.carryCost_le
#print axioms TulExploration.Hierarchy.buildSt_val
#print axioms TulExploration.Hierarchy.buildSt_cost
#print axioms TulExploration.Hierarchy.buildSt_live
#print axioms TulExploration.Hierarchy.buildSt_log_prefix
#print axioms TulExploration.Hierarchy.buildSt_log_length
#print axioms TulExploration.Hierarchy.buildSt_log_le
#print axioms TulExploration.Hierarchy.buildSt_blocks
#print axioms TulExploration.Hierarchy.buildSt_log_spans
#print axioms TulExploration.Hierarchy.live_thoughts_persist
#print axioms TulExploration.Hierarchy.train_eq_infer
#print axioms TulExploration.Hierarchy.Tree.balanced_exists
#print axioms TulExploration.Hierarchy.prefix_thoughts_miss_inner_span
#print axioms TulExploration.Hierarchy.group_prefix_gives_inner_span
