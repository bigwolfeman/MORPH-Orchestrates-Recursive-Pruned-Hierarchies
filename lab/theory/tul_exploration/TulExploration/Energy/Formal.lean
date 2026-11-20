/-
Copyright (c) 2026 MORPH contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: MORPH theory agent (Emmy)
-/
import Mathlib
import TulExploration.Hops

/-!
# Energy TUL: the "[proved here]" items of `lab/theory/energy_tul/FORMAL.md`, machine checked

Each section names the FORMAL.md item it covers.  A docstring that starts with **FINDING**
marks a place where the prose needed a hypothesis it did not state, or where the prose is
false as written.

## Proposition 3 (a random unseen stop)

* `random_stop_objective` : item 1, `J = ∑ π(t) E[l_t]` for one orbit and one reader.
* `stop_objective_ge_floor`, `stop_objective_eq_floor_iff` : item 1, the floor and the
  equality case (an iff, on the support of `π`).
* `floor_not_attained` : the floor is strict for some model classes.
* `scratch_plan_split`, `scratch_plan_better_iff`, `scratch_price_vs_floor` : item 2.
* `scratch_only_if_fails_without_early_optimal_control` : **FINDING** for item 2.
* `poisson6_clamped_mass` : item 2, the three numbers.
* `early_decodability_not_forced` : item 2, last sentence.
* `runDown_const`, `countdown_objective_const`, `countdown_optimum_le` : item 5.
* `input_stop_oracle`, `input_stop_touches_only_mass`, `input_stop_touches_mass`,
  `independence_needed` : item 6, and **FINDING**: item 1 needs the independence.

## Proposition 6 (a choice at each step against a budget up front)

* `budget_needs_the_walk`, `stepwise_halt_exact`, `stepwise_realises_any_stopping_time`,
  `upper_budget_with_done_set` : item 1.
* `clockless_exact_sum_calls`, `countdown_exact_sum_calls` (**FINDING**: `T (T + 1) / 2`, not
  `T^2`), `stop_objective_affine`, `stop_objective_hasDerivAt` : item 2.  The variance clause
  is not formalised.
* `no_price_no_early_stop`, `no_price_optimal_iff`, `price_gives_signal` : item 3.

## Proposition 4 (a clockless map and budgets)

* `clockless_agree_after`, `countup_is_clockless`, `countup_agree_after`,
  `countdown_next_budget_does_not_factor`, `countdown_path_not_prefix` : item 1.
* `counter_realises_any_answers` : **FINDING**, the limit of item 1 is on paths, not answers.
* `tail_correct_iff_done_set` : item 2.

## Proposition 5 (depth and a run of zero-length thoughts)

* `zero_length_thoughts_are_a_loop` : item 1.
* `no_feed_static_positions_add_no_depth` : item 2 for static positions.
* `layer_count_does_not_bound_hops` : **FINDING**, item 2 is false when extra positions read
  each other across layers.

## Proposition 1, item 4, and Proposition 2

* `walk_vs_double_breakeven`, `walk_vs_loop_breakeven`, `breakeven_numbers`,
  `walk_vs_loop_breakeven_same_rate`.
* `sequential_fixed_points_eq`, `loop_limit_is_fixed` : Proposition 2, item 1.
* `sequential_process_can_fail_to_converge` : **FINDING**, the sequential process needs each
  position to converge on final inputs.
* `sequential_cost_le_loop_cost`, `sequential_cost_const`, `single_thread_passes_lower_bound` :
  Proposition 2, item 2.  `all_token_loop_beats_chain_over_reads` : **FINDING**, the bound on
  `T` fails for the all-token loop with composite states.
-/

namespace TulExploration.Energy

open Finset

/-! ## Proposition 3, item 1 -/

section Prop3

variable {Ω : Type*} [Fintype Ω]

/-- The objective under a stop `T ~ π` on the support `S` that is independent of the sample
`ω ~ μ`: the joint law is the product.  `l t ω` is the loss of sample `ω` at depth `t`. -/
def stopObjective (S : Finset ℕ) (μ : Ω → ℝ) (π : ℕ → ℝ) (l : ℕ → Ω → ℝ) : ℝ :=
  ∑ p ∈ (univ : Finset Ω) ×ˢ S, μ p.1 * π p.2 * l p.2 p.1

/-- The mean loss at depth `t`. -/
def depthLoss (μ : Ω → ℝ) (l : ℕ → Ω → ℝ) (t : ℕ) : ℝ := ∑ ω, μ ω * l t ω

/-- **Proposition 3, item 1, first sentence** (abstract loss table). -/
theorem stop_objective_eq (S : Finset ℕ) (μ : Ω → ℝ) (π : ℕ → ℝ) (l : ℕ → Ω → ℝ) :
    stopObjective S μ π l = ∑ t ∈ S, π t * depthLoss μ l t := by
  unfold stopObjective depthLoss
  rw [Finset.sum_product_right]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun ω _ => by ring

/-- **Proposition 3, item 1, first sentence** (the model).  Samples are pairs `(x, y)`.  The
map `f` sees `x` and the state, never the stop.  One orbit `(f x)^[t] h₀` and one reader `g`
serve every depth. -/
theorem random_stop_objective {X Y H A : Type*} [Fintype X] [Fintype Y]
    (S : Finset ℕ) (μ : X × Y → ℝ) (π : ℕ → ℝ) (f : X → H → H) (g : H → A) (h₀ : H)
    (loss : A → Y → ℝ) :
    stopObjective S μ π (fun t xy => loss (g ((f xy.1)^[t] h₀)) xy.2)
      = ∑ t ∈ S, π t * ∑ xy : X × Y, μ xy * loss (g ((f xy.1)^[t] h₀)) xy.2 :=
  stop_objective_eq S μ π _

/-- **Proposition 3, item 1, the floor.**  `Lθ t` is the model's mean loss at depth `t` and
`lstar t` is any lower bound on it (the best loss a state can reach after `t` passes). -/
theorem stop_objective_ge_floor (S : Finset ℕ) {π Lθ lstar : ℕ → ℝ}
    (hπ : ∀ t ∈ S, 0 ≤ π t) (hstar : ∀ t ∈ S, lstar t ≤ Lθ t) :
    ∑ t ∈ S, π t * lstar t ≤ ∑ t ∈ S, π t * Lθ t :=
  Finset.sum_le_sum fun t ht => mul_le_mul_of_nonneg_left (hstar t ht) (hπ t ht)

/-- **Proposition 3, item 1, the equality case.**  The objective meets the floor iff the
model is optimal at every depth where the stop has mass, all at once. -/
theorem stop_objective_eq_floor_iff (S : Finset ℕ) {π Lθ lstar : ℕ → ℝ}
    (hπ : ∀ t ∈ S, 0 ≤ π t) (hstar : ∀ t ∈ S, lstar t ≤ Lθ t) :
    ∑ t ∈ S, π t * Lθ t = ∑ t ∈ S, π t * lstar t ↔ ∀ t ∈ S, π t ≠ 0 → Lθ t = lstar t := by
  have hle : ∀ t ∈ S, π t * lstar t ≤ π t * Lθ t := fun t ht =>
    mul_le_mul_of_nonneg_left (hstar t ht) (hπ t ht)
  rw [eq_comm, Finset.sum_eq_sum_iff_of_le hle]
  refine forall₂_congr fun t _ => ?_
  constructor
  · intro h hne
    exact (mul_left_cancel₀ hne h).symm
  · intro h
    by_cases h0 : π t = 0
    · simp [h0]
    · rw [h h0]

/-- The floor is not attained in general: two models, each optimal at one depth.  Every
model then sits strictly above `∑ π(t) l*_t`.  This is the content of "one orbit serves every
depth": the per-depth optima can exclude each other. -/
theorem floor_not_attained :
    ∃ (Lθ : Bool → ℕ → ℝ) (lstar π : ℕ → ℝ) (S : Finset ℕ),
      (∀ t ∈ S, 0 < π t) ∧ (∀ t ∈ S, ∃ θ, Lθ θ t = lstar t) ∧ (∀ θ, ∀ t ∈ S, lstar t ≤ Lθ θ t) ∧
        ∀ θ, ∑ t ∈ S, π t * lstar t < ∑ t ∈ S, π t * Lθ θ t := by
  refine ⟨fun θ t => if (θ = true ↔ t = 1) then 0 else 1, fun _ => 0, fun _ => 1 / 2, {1, 2},
    ?_, ?_, ?_, ?_⟩
  · intro t _; norm_num
  · intro t ht
    simp only [Finset.mem_insert, Finset.mem_singleton] at ht
    rcases ht with rfl | rfl
    · exact ⟨true, by simp⟩
    · exact ⟨false, by simp⟩
  · intro θ t _
    dsimp only
    split_ifs <;> norm_num
  · intro θ
    cases θ <;> simp

/-! ## Proposition 3, item 2 -/

/-- **Proposition 3, item 2, the split.**  Plan `A` against plan `B`: the difference of the
objectives is the early part (depth `< k`) plus the late part (depth `≥ k`). -/
theorem scratch_plan_split (S : Finset ℕ) (π LA LB : ℕ → ℝ) (k : ℕ) :
    ∑ t ∈ S, π t * LA t - ∑ t ∈ S, π t * LB t
      = ∑ t ∈ S with t < k, π t * (LA t - LB t)
        - ∑ t ∈ S with ¬ t < k, π t * (LB t - LA t) := by
  rw [← Finset.sum_filter_add_sum_filter_not S (fun t => t < k) (fun t => π t * LA t),
    ← Finset.sum_filter_add_sum_filter_not S (fun t => t < k) (fun t => π t * LB t)]
  simp only [mul_sub, Finset.sum_sub_distrib]
  ring

/-- **Proposition 3, item 2.**  Plan `A` (scratch passes below `k`) is strictly better than
plan `B` iff its gain at depth `≥ k` is larger than its price at depth `< k`.  The price is
measured against `B`. -/
theorem scratch_plan_better_iff (S : Finset ℕ) (π LA LB : ℕ → ℝ) (k : ℕ) :
    ∑ t ∈ S, π t * LA t < ∑ t ∈ S, π t * LB t ↔
      ∑ t ∈ S with t < k, π t * (LA t - LB t) < ∑ t ∈ S with ¬ t < k, π t * (LB t - LA t) := by
  have := scratch_plan_split S π LA LB k
  constructor <;> intro h <;> linarith

/-- **Proposition 3, item 2, as the prose states it**, with the hypothesis the prose leaves
out: the comparison plan `B` is optimal at every depth below `k`.  Then the price is
`∑_{t<k} π(t) (l_t - l*_t)`, and `A` is better only if (and if) its late gain is larger. -/
theorem scratch_price_vs_floor (S : Finset ℕ) (π LA LB lstar : ℕ → ℝ) (k : ℕ)
    (hB : ∀ t ∈ S, t < k → LB t = lstar t) :
    ∑ t ∈ S, π t * LA t < ∑ t ∈ S, π t * LB t ↔
      ∑ t ∈ S with t < k, π t * (LA t - lstar t)
        < ∑ t ∈ S with ¬ t < k, π t * (LB t - LA t) := by
  rw [scratch_plan_better_iff S π LA LB k]
  have : ∑ t ∈ S with t < k, π t * (LA t - LB t) = ∑ t ∈ S with t < k, π t * (LA t - lstar t) :=
    Finset.sum_congr rfl fun t ht => by
      rw [Finset.mem_filter] at ht
      rw [hB t ht.1 ht.2]
  rw [this]

/-- **FINDING (Proposition 3, item 2).**  "It is better only if its gain at depth `≥ k` is
larger [than `∑_{t<k} π(t) (l_t - l*_t)`]" is false against a comparison plan that is itself
not optimal below `k`.  Here `A` beats `B`, and `A`'s late gain (1/4) is smaller than its
price against the floor (1/2).  The hidden hypothesis is `hB` of `scratch_price_vs_floor`. -/
theorem scratch_only_if_fails_without_early_optimal_control :
    ∃ (π LA LB lstar : ℕ → ℝ) (S : Finset ℕ) (k : ℕ),
      (∀ t ∈ S, 0 < π t) ∧ (∀ t ∈ S, lstar t ≤ LA t ∧ lstar t ≤ LB t) ∧
      ∑ t ∈ S, π t * LA t < ∑ t ∈ S, π t * LB t ∧
      ∑ t ∈ S with ¬ t < k, π t * (LB t - LA t)
        < ∑ t ∈ S with t < k, π t * (LA t - lstar t) := by
  refine ⟨fun _ => 1 / 2, fun t => if t = 1 then 1 else 0,
    fun t => if t = 1 then 1 else 1 / 2, fun _ => 0, {1, 2}, 2, ?_, ?_, ?_, ?_⟩
  · intro t _; norm_num
  · intro t _
    constructor <;> dsimp only <;> split_ifs <;> norm_num
  · simp
  · have h1 : ({1, 2} : Finset ℕ).filter (fun t => ¬ t < 2) = {2} := by decide
    have h2 : ({1, 2} : Finset ℕ).filter (fun t => t < 2) = {1} := by decide
    rw [h1, h2]
    simp; norm_num

/-- **Proposition 3, item 2, last sentence**: the objective prices early decodability and does
not force it.  A plan that is worse at depth 1 and has positive stop mass there can be the
strictly better plan. -/
theorem early_decodability_not_forced :
    ∃ (π LA LB : ℕ → ℝ) (S : Finset ℕ),
      (∀ t ∈ S, 0 < π t) ∧ 1 ∈ S ∧ LB 1 < LA 1 ∧
      ∑ t ∈ S, π t * LA t < ∑ t ∈ S, π t * LB t := by
  refine ⟨fun _ => 1 / 2, fun t => if t = 1 then 1 else 0, fun t => if t = 1 then 0 else 2,
    {1, 2}, ?_, by simp, by simp, ?_⟩
  · intro t _; norm_num
  · simp; norm_num

/-- The Poisson mass `λ^k e^{-λ} / k!`. -/
noncomputable def poissonMass (lam : ℝ) (k : ℕ) : ℝ := lam ^ k * Real.exp (-lam) / k.factorial

/-- **Proposition 3, item 2, the numbers.**  Poisson(6) clamped to `[1, 8]` puts the mass of
`{0, 1}` on depth 1.  The three masses round to 0.017, 0.045, 0.089. -/
theorem poisson6_clamped_mass :
    |poissonMass 6 0 + poissonMass 6 1 - 0.017| < 0.0005 ∧
    |poissonMass 6 2 - 0.045| < 0.0005 ∧ |poissonMass 6 3 - 0.089| < 0.0005 := by
  have he : Real.exp (-6) = (Real.exp 1 ^ 6)⁻¹ := by
    rw [← Real.exp_nat_mul, Real.exp_neg]; norm_num
  have h1 := Real.exp_one_gt_d9
  have h2 := Real.exp_one_lt_d9
  have hlo : (403.4 : ℝ) < Real.exp 1 ^ 6 :=
    lt_of_lt_of_le (by norm_num) (pow_le_pow_left₀ (by norm_num) h1.le 6)
  have hhi : Real.exp 1 ^ 6 < (403.5 : ℝ) :=
    lt_of_le_of_lt (pow_le_pow_left₀ (Real.exp_pos 1).le h2.le 6) (by norm_num)
  have hpos : (0 : ℝ) < Real.exp 1 ^ 6 := by positivity
  have elo : (0.002478 : ℝ) < Real.exp (-6) := by
    rw [he, lt_inv_comm₀ (by norm_num) hpos]
    exact lt_of_lt_of_le hhi (by norm_num)
  have ehi : Real.exp (-6) < (0.002479 : ℝ) := by
    rw [he, inv_lt_comm₀ hpos (by norm_num)]
    exact lt_of_le_of_lt (by norm_num) hlo
  unfold poissonMass
  simp only [Nat.factorial]
  refine ⟨?_, ?_, ?_⟩ <;> rw [abs_lt] <;> constructor <;> norm_num <;> linarith

/-! ## Proposition 3, item 5: the map sees the passes remaining -/

/-- A count-down rollout: with budget `T + 1` the first pass sees `T` passes remaining. -/
def runDown {H : Type*} (F : ℕ → H → H) : ℕ → H → H
  | 0, h => h
  | T + 1, h => runDown F T (F T h)

/-- A map that ignores the clock gives the clockless orbit. -/
theorem runDown_const {H : Type*} (f : H → H) : ∀ T h, runDown (fun _ => f) T h = f^[T] h
  | 0, _ => rfl
  | T + 1, h => by rw [runDown, runDown_const f T, Function.iterate_succ_apply]

/-- **Proposition 3, item 5.**  Every clockless solution is a count-down solution with the
same objective. -/
theorem countdown_objective_const {X Y H A : Type*} [Fintype X] [Fintype Y]
    (S : Finset ℕ) (μ : X × Y → ℝ) (π : ℕ → ℝ) (f : X → H → H) (g : H → A) (h₀ : H)
    (loss : A → Y → ℝ) :
    stopObjective S μ π (fun t xy => loss (g (runDown (fun _ => f xy.1) t h₀)) xy.2)
      = stopObjective S μ π (fun t xy => loss (g ((f xy.1)^[t] h₀)) xy.2) := by
  simp only [runDown_const]

/-- **Proposition 3, item 5, the optimum is no worse.**  The best count-down objective is at
most every clockless objective. -/
theorem countdown_optimum_le {X Y H A : Type*} [Fintype X] [Fintype Y]
    (S : Finset ℕ) (μ : X × Y → ℝ) (π : ℕ → ℝ) (g : H → A) (h₀ : H) (loss : A → Y → ℝ)
    (hb : BddBelow (Set.range fun F : X → ℕ → H → H =>
      stopObjective S μ π (fun t xy => loss (g (runDown (F xy.1) t h₀)) xy.2)))
    (f : X → H → H) :
    ⨅ F : X → ℕ → H → H,
        stopObjective S μ π (fun t xy => loss (g (runDown (F xy.1) t h₀)) xy.2)
      ≤ stopObjective S μ π (fun t xy => loss (g ((f xy.1)^[t] h₀)) xy.2) := by
  rw [← countdown_objective_const]
  exact ciInf_le hb (fun x _ => f x)

/-- **Proposition 3, item 5, "the loss touches only the state at zero remaining".**  Two
count-down maps with the same end states on the support have the same objective, whatever
their states at positive remaining count. -/
theorem countdown_only_end_states {X Y H A : Type*} [Fintype X] [Fintype Y]
    (S : Finset ℕ) (μ : X × Y → ℝ) (π : ℕ → ℝ) (F F' : X → ℕ → H → H) (g : H → A) (h₀ : H)
    (loss : A → Y → ℝ) (hend : ∀ x, ∀ t ∈ S, runDown (F x) t h₀ = runDown (F' x) t h₀) :
    stopObjective S μ π (fun t xy => loss (g (runDown (F xy.1) t h₀)) xy.2)
      = stopObjective S μ π (fun t xy => loss (g (runDown (F' xy.1) t h₀)) xy.2) := by
  unfold stopObjective
  refine Finset.sum_congr rfl fun p hp => ?_
  show μ p.1 * π p.2 * loss (g (runDown (F p.1.1) p.2 h₀)) p.1.2
    = μ p.1 * π p.2 * loss (g (runDown (F' p.1.1) p.2 h₀)) p.1.2
  rw [hend p.1.1 p.2 (Finset.mem_product.1 hp).2]

/-! ## Proposition 3, item 6: the stop depends on the input -/

/-- The objective when the stop law is `π ω` and depends on the sample. -/
def inputStopObjective (S : Finset ℕ) (μ : Ω → ℝ) (π : Ω → ℕ → ℝ) (l : ℕ → Ω → ℝ) : ℝ :=
  ∑ ω, μ ω * ∑ t ∈ S, π ω t * l t ω

/-- **Proposition 3, item 6, oracle stop.**  With a stop at `τ ω` the objective is the loss at
that one depth. -/
theorem input_stop_oracle [DecidableEq ℕ] (S : Finset ℕ) (μ : Ω → ℝ) (τ : Ω → ℕ)
    (hτ : ∀ ω, τ ω ∈ S) (l : ℕ → Ω → ℝ) :
    inputStopObjective S μ (fun ω t => if t = τ ω then 1 else 0) l = ∑ ω, μ ω * l (τ ω) ω := by
  unfold inputStopObjective
  refine Finset.sum_congr rfl fun ω _ => ?_
  rw [Finset.sum_eq_single (τ ω)]
  · simp
  · intro t _ ht; simp [ht]
  · intro h; exact absurd (hτ ω) h

/-- **Proposition 3, item 6.**  The loss does not touch a state where the stop has no mass:
two loss tables that agree wherever `μ ω * π ω t ≠ 0` give the same objective.  For the
oracle stop that is every state before completion and every state after it. -/
theorem input_stop_touches_only_mass (S : Finset ℕ) (μ : Ω → ℝ) (π : Ω → ℕ → ℝ)
    (l l' : ℕ → Ω → ℝ) (h : ∀ ω, ∀ t ∈ S, μ ω * π ω t ≠ 0 → l t ω = l' t ω) :
    inputStopObjective S μ π l = inputStopObjective S μ π l' := by
  unfold inputStopObjective
  refine Finset.sum_congr rfl fun ω _ => ?_
  rw [Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun t ht => ?_
  by_cases h0 : μ ω * π ω t = 0
  · rw [← mul_assoc, ← mul_assoc, h0]; simp
  · rw [h ω t ht h0]

/-- **Proposition 3, item 6, the other half.**  The loss does touch every state where the
stop has mass: raising the loss of one sample at one depth by `δ` moves the objective by
`μ ω₀ * π ω₀ t₀ * δ`. -/
theorem input_stop_touches_mass [DecidableEq Ω] (S : Finset ℕ) (μ : Ω → ℝ) (π : Ω → ℕ → ℝ)
    (l : ℕ → Ω → ℝ) (ω₀ : Ω) (t₀ : ℕ) (ht₀ : t₀ ∈ S) (δ : ℝ) :
    inputStopObjective S μ π (fun t ω => l t ω + if t = t₀ ∧ ω = ω₀ then δ else 0)
      = inputStopObjective S μ π l + μ ω₀ * π ω₀ t₀ * δ := by
  unfold inputStopObjective
  have : ∀ ω, μ ω * ∑ t ∈ S, π ω t * (l t ω + if t = t₀ ∧ ω = ω₀ then δ else 0)
      = μ ω * ∑ t ∈ S, π ω t * l t ω + if ω = ω₀ then μ ω₀ * π ω₀ t₀ * δ else 0 := by
    intro ω
    by_cases hω : ω = ω₀
    · subst hω
      simp only [and_true, if_true, mul_add, Finset.sum_add_distrib, mul_ite, mul_zero]
      rw [Finset.sum_ite_eq' S t₀]
      simp [ht₀]; ring
    · simp [hω]
  simp only [this, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, if_true]

/-- **FINDING (Proposition 3, items 1 and 6).**  The identity `J = ∑ π(t) E[l_t]` needs the
independence of the stop and the sample.  Here the stop depends on the sample, its marginal
is `(1/2, 1/2)`, the true objective is 0 and the formula of item 1 gives 1/2. -/
theorem independence_needed :
    ∃ (μ : Bool → ℝ) (π : Bool → ℕ → ℝ) (l : ℕ → Bool → ℝ) (S : Finset ℕ),
      (∀ ω, ∑ t ∈ S, π ω t = 1) ∧
      inputStopObjective S μ π l = 0 ∧
      ∑ t ∈ S, (∑ ω, μ ω * π ω t) * depthLoss μ l t = 1 / 2 := by
  refine ⟨fun _ => 1 / 2, fun ω t => if (ω = true ↔ t = 1) then 1 else 0,
    fun t ω => if (ω = true ↔ t = 1) then 0 else 1, {1, 2}, ?_, ?_, ?_⟩
  · intro ω; cases ω <;> simp
  · simp [inputStopObjective]
  · simp [depthLoss]; norm_num

end Prop3

/-! ## Proposition 6, item 1: power -/

section Prop6

open Prog

/-- The chain `0 → 1 → ..` that ends at node `h` (node `h` points at itself). -/
def endT (h : ℕ) : ℕ → ℕ := fun v => if v < h then v + 1 else v

/-- The same chain cut at node `j`: node `j` points at itself. -/
def cutT (h j : ℕ) : ℕ → ℕ := fun v => if v = j then j else endT h v

/-- `d` is the distance from node 0 to the end of its chain: the first node on the walk that
points at itself. -/
def IsEndDist (f : ℕ → ℕ) (d : ℕ) : Prop :=
  f (f^[d] 0) = f^[d] 0 ∧ ∀ t < d, f (f^[t] 0) ≠ f^[t] 0

lemma endT_iter (h : ℕ) : ∀ t, t ≤ h → (endT h)^[t] 0 = t
  | 0, _ => rfl
  | t + 1, ht => by
    rw [Function.iterate_succ_apply', endT_iter h t (by omega)]
    have : t < h := by omega
    simp [endT, this]

lemma cutT_iter (h j : ℕ) (hj : j < h) : ∀ t, t ≤ j → (cutT h j)^[t] 0 = t
  | 0, _ => rfl
  | t + 1, ht => by
    rw [Function.iterate_succ_apply', cutT_iter h j hj t (by omega)]
    have h1 : t ≠ j := by omega
    have h2 : t < h := by omega
    simp [cutT, endT, h1, h2]

lemma endT_dist (h : ℕ) : IsEndDist (endT h) h := by
  refine ⟨?_, fun t ht => ?_⟩
  · rw [endT_iter h h le_rfl]; simp [endT]
  · rw [endT_iter h t ht.le]; simp [endT, ht]

lemma cutT_dist (h j : ℕ) (hj : j < h) : IsEndDist (cutT h j) j := by
  refine ⟨?_, fun t ht => ?_⟩
  · rw [cutT_iter h j hj j le_rfl]; simp [cutT]
  · rw [cutT_iter h j hj t ht.le]
    have h1 : t ≠ j := by omega
    have h2 : t < h := by omega
    simp [cutT, endT, h1, h2]

/-- **Proposition 6, item 1: an exact budget needs the walk.**  A program that names the
distance to the end of the chain with fewer than `h` lookups (counted on the chain that ends
at `h`) names the wrong distance on that chain or on a chain cut at ONE node it never looked
at.  The prose derives this from `hop_lower_bound`; the direct statement is proved here. -/
theorem budget_needs_the_walk (p : Prog ℕ) (h : ℕ) (hc : cost (endT h) p < h) :
    ∃ (f : ℕ → ℕ) (d : ℕ), IsEndDist f d ∧ eval f p ≠ d := by
  have hpig : ∃ j, j < h ∧ j ∉ asked (endT h) p := by
    by_contra hcon
    simp only [not_exists, not_and, not_not] at hcon
    have hsub : Finset.range h ⊆ (asked (endT h) p).toFinset :=
      fun j hj => List.mem_toFinset.2 (hcon j (Finset.mem_range.1 hj))
    have h1 := Finset.card_le_card hsub
    rw [Finset.card_range] at h1
    have h2 := h1.trans (List.toFinset_card_le _)
    rw [length_asked] at h2
    omega
  obtain ⟨j, hj, hnot⟩ := hpig
  by_cases hs : eval (endT h) p = h
  · refine ⟨cutT h j, j, cutT_dist h j hj, ?_⟩
    have hagree : ∀ x ∈ asked (endT h) p, cutT h j x = endT h x := by
      intro x hx
      have : x ≠ j := fun hxj => hnot (hxj ▸ hx)
      simp [cutT, this]
    rw [(run_congr (endT h) (cutT h j) p hagree).1, hs]
    omega
  · exact ⟨endT h, h, endT_dist h, hs⟩

/-- A walk with a halt test at each step: look the current node up, halt if it points at
itself, else move on.  `n` is a step limit, `c` counts the hops made. -/
def haltWalk : ℕ → ℕ → ℕ → Prog ℕ
  | 0, _, c => ret c
  | n + 1, v, c => ask v (fun w => if w = v then ret c else haltWalk n w (c + 1))

lemma haltWalk_aux (f : ℕ → ℕ) (d : ℕ) (hd : IsEndDist f d) :
    ∀ m n c, c + m = d → m < n →
      eval f (haltWalk n (f^[c] 0) c) = d ∧ cost f (haltWalk n (f^[c] 0) c) = m + 1
  | _, 0, _, _, h => absurd h (Nat.not_lt_zero _)
  | 0, n + 1, c, hcd, _ => by
    have : c = d := by omega
    subst this
    simp [haltWalk, eval, cost, hd.1]
  | m + 1, n + 1, c, hcd, hmn => by
    have hne := hd.2 c (by omega)
    have ih := haltWalk_aux f d hd m n (c + 1) (by omega) (by omega)
    rw [Function.iterate_succ_apply'] at ih
    simp [haltWalk, eval, cost, hne, ih]

/-- **Proposition 6, item 1: a choice at each step finds the stop.**  The halting walk returns
the exact distance `d` on every table, with `d + 1` lookups, under any step limit above `d`. -/
theorem stepwise_halt_exact (f : ℕ → ℕ) (d n : ℕ) (hd : IsEndDist f d) (hn : d < n) :
    eval f (haltWalk n 0 0) = d ∧ cost f (haltWalk n 0 0) = d + 1 :=
  haltWalk_aux f d hd d n 0 (by omega) hn

/-- The states a policy has seen at step `t`. -/
def prefixOf {H : Type*} (o : ℕ → H) (t : ℕ) : List H := (List.range (t + 1)).map o

/-- `t` is the stop of the per-step policy `halt` on the orbit `o`: the first step whose
prefix the policy halts on. -/
def IsStopOf {H : Type*} (halt : List H → Prop) (o : ℕ → H) (t : ℕ) : Prop :=
  halt (prefixOf o t) ∧ ∀ s < t, ¬ halt (prefixOf o s)

/-- **Proposition 6, item 1, first sentence.**  A stop `τ` is "a function of the state so
far" when two orbits that agree up to `τ o` have the same stop.  Every such stop is the stop
of a per-step policy that reads the states so far. -/
theorem stepwise_realises_any_stopping_time {H : Type*} (τ : (ℕ → H) → ℕ)
    (hτ : ∀ o o' : ℕ → H, (∀ s ≤ τ o, o' s = o s) → τ o' = τ o) :
    ∃ halt : List H → Prop, ∀ o, IsStopOf halt o (τ o) := by
  refine ⟨fun l => ∃ o, l = prefixOf o (τ o), fun o => ⟨⟨o, rfl⟩, ?_⟩⟩
  rintro s hs ⟨o', ho'⟩
  have hlen : s = τ o' := by
    have := congrArg List.length ho'
    simpa [prefixOf] using this
  subst hlen
  have hag : ∀ i ≤ τ o', o i = o' i := fun i hi =>
    (List.map_inj_left.1 ho') i (List.mem_range.2 (by omega))
  have := hτ o' o hag
  omega

/-- **Proposition 6, item 1, last sentence.**  A budget that is only an upper limit gives the
right state when the end of the chain is a done state (it points at itself). -/
theorem upper_budget_with_done_set (f : ℕ → ℕ) (d B : ℕ) (hd : IsEndDist f d) (hB : d ≤ B) :
    f^[B] 0 = f^[d] 0 := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hB
  exact fixed_after f 0 d hd.1 m

/-! ## Proposition 6, item 2: signal -/

/-- The state of a count-down rollout with budget `B` after `j` passes. -/
def downState {H : Type*} (F : ℕ → H → H) (B : ℕ) : ℕ → H → H
  | 0, h => h
  | j + 1, h => F (B - 1 - j) (downState F B j h)

lemma runDown_downState {H : Type*} (F : ℕ → H → H) (B : ℕ) (h : H) :
    ∀ j, j ≤ B → runDown F (B - j) (downState F B j h) = runDown F B h
  | 0, _ => rfl
  | j + 1, hj => by
    rw [← runDown_downState F B h j (by omega)]
    obtain ⟨r, hr⟩ : ∃ r, B - j = r + 1 := ⟨B - j - 1, by omega⟩
    have h1 : B - (j + 1) = r := by omega
    have h2 : B - 1 - j = r := by omega
    rw [hr, runDown, downState, h1, h2]

/-- The end state of budget `B` is the state after `B` passes. -/
theorem runDown_eq_downState {H : Type*} (F : ℕ → H → H) (B : ℕ) (h : H) :
    runDown F B h = downState F B B h := by
  have := runDown_downState F B h B le_rfl
  simpa [runDown] using this.symm

lemma downState_const {H : Type*} (f : H → H) (B : ℕ) (h : H) :
    ∀ j, downState (fun _ => f) B j h = f^[j] h
  | 0 => rfl
  | j + 1 => by rw [downState, downState_const f B h j, Function.iterate_succ_apply']

/-- The pairs (budget `B ≤ T`, pass `j < B`): one per pass of the exact sum over budgets. -/
def budgetPairs (T : ℕ) : Finset (Σ _ : ℕ, ℕ) := (range (T + 1)).sigma fun B => range B

theorem budgetPairs_card (T : ℕ) : (budgetPairs T).card * 2 = T * (T + 1) := by
  rw [budgetPairs, Finset.card_sigma]
  simp only [card_range]
  rw [Finset.sum_range_id_mul_two, Nat.add_sub_cancel, Nat.mul_comm]

/-- **Proposition 6, item 2, clockless.**  The exact sum over all budgets up to `T` needs at
most `T` distinct pass inputs: one run of `T` passes gives every `l_t`. -/
theorem clockless_exact_sum_calls {H : Type*} [DecidableEq H] (f : H → H) (h₀ : H) (T : ℕ) :
    ((budgetPairs T).image fun p => downState (fun _ => f) p.1 p.2 h₀).card ≤ T := by
  have hsub : ((budgetPairs T).image fun p => downState (fun _ => f) p.1 p.2 h₀)
      ⊆ (range T).image fun j => f^[j] h₀ := by
    intro s hs
    obtain ⟨p, hp, rfl⟩ := Finset.mem_image.1 hs
    rw [budgetPairs, Finset.mem_sigma, Finset.mem_range, Finset.mem_range] at hp
    rw [downState_const]
    exact Finset.mem_image.2 ⟨p.2, Finset.mem_range.2 (by omega), rfl⟩
  exact (Finset.card_le_card hsub).trans (Finset.card_image_le.trans (by simp))

/-- The pass a count-down rollout makes: the clock value and the input state. -/
def downCall {H : Type*} (F : ℕ → H → H) (h₀ : H) (p : Σ _ : ℕ, ℕ) : ℕ × H :=
  (p.1 - 1 - p.2, downState F p.1 p.2 h₀)

lemma length_downState_cons (B : ℕ) :
    ∀ j, (downState (fun r (h : List ℕ) => r :: h) B j []).length = j
  | 0 => rfl
  | j + 1 => by simp [downState, length_downState_cons B j]

/-- **Proposition 6, item 2, count-down.**  A count-down map whose paths share nothing: the
exact sum over budgets `1 .. T` needs `T (T + 1) / 2` distinct passes.

**FINDING**: the prose says `T_max^2`.  The count is `T_max (T_max + 1) / 2`, half of that. -/
theorem countdown_exact_sum_calls (T : ℕ) :
    ((budgetPairs T).image (downCall (fun r (h : List ℕ) => r :: h) [])).card * 2
      = T * (T + 1) := by
  rw [Finset.card_image_of_injOn, budgetPairs_card]
  rintro ⟨B, j⟩ hp ⟨B', j'⟩ hp' heq
  rw [Finset.mem_coe, budgetPairs, Finset.mem_sigma, Finset.mem_range, Finset.mem_range] at hp hp'
  simp only [downCall, Prod.mk.injEq] at heq
  have hj : j = j' := by
    have := congrArg List.length heq.2
    rwa [length_downState_cons, length_downState_cons] at this
  have h1 := heq.1
  dsimp only at hp hp' h1
  subst hj
  have hB : B = B' := by omega
  subst hB
  rfl

/-- **Proposition 6, item 2.**  The stop objective with a price is affine in the stop law. -/
theorem stop_objective_affine (S : Finset ℕ) (p l : ℕ → ℝ) (lam : ℝ) :
    ∑ t ∈ S, p t * l t + lam * ∑ t ∈ S, (t : ℝ) * p t = ∑ t ∈ S, p t * (l t + lam * t) := by
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun t _ => by ring

/-- **Proposition 6, item 2, the exact gradient.**  For a stop law `p t φ` with a parameter
`φ`, the derivative of the objective is `∑ p'_t (l_t + λ t)`.  It uses every `l_t` of the one
run and no sample of the stop. -/
theorem stop_objective_hasDerivAt (S : Finset ℕ) (p : ℕ → ℝ → ℝ) (p' l : ℕ → ℝ) (lam φ : ℝ)
    (hp : ∀ t ∈ S, HasDerivAt (p t) (p' t) φ) :
    HasDerivAt (fun φ => ∑ t ∈ S, p t φ * (l t + lam * t))
      (∑ t ∈ S, p' t * (l t + lam * t)) φ :=
  HasDerivAt.fun_sum fun t ht => (hp t ht).mul_const _

/-! ## Proposition 6, item 3: the price -/

/-- **Proposition 6, item 3.**  With no price, if the loss at the last depth `T` is the
lowest, no stop law beats "always run to `T`". -/
theorem no_price_no_early_stop (S : Finset ℕ) (p l : ℕ → ℝ) (T : ℕ)
    (hp : ∀ t ∈ S, 0 ≤ p t) (hsum : ∑ t ∈ S, p t = 1) (hl : ∀ t ∈ S, l T ≤ l t) :
    l T ≤ ∑ t ∈ S, p t * l t := by
  calc l T = ∑ t ∈ S, p t * l T := by rw [← Finset.sum_mul, hsum, one_mul]
    _ ≤ ∑ t ∈ S, p t * l t :=
        Finset.sum_le_sum fun t ht => mul_le_mul_of_nonneg_left (hl t ht) (hp t ht)

/-- **Proposition 6, item 3, the optimal laws.**  With no price a stop law is optimal iff
all its mass is on depths that are as good as the last one.  So a strictly falling loss
leaves "always run to `T`" as the only optimum. -/
theorem no_price_optimal_iff (S : Finset ℕ) (p l : ℕ → ℝ) (T : ℕ)
    (hp : ∀ t ∈ S, 0 ≤ p t) (hsum : ∑ t ∈ S, p t = 1) (hl : ∀ t ∈ S, l T ≤ l t) :
    ∑ t ∈ S, p t * l t = l T ↔ ∀ t ∈ S, p t ≠ 0 → l t = l T := by
  have h := stop_objective_eq_floor_iff S (π := p) (Lθ := l) (lstar := fun _ => l T) hp hl
  rw [← Finset.sum_mul, hsum, one_mul] at h
  exact h

/-- **Proposition 6, item 3, the price is a signal.**  With price `λ` per pass, the early stop
`s` beats the late stop `T` as soon as `λ` is above the loss drop per pass between them. -/
theorem price_gives_signal (l : ℕ → ℝ) (s T : ℕ) (lam : ℝ)
    (h : l s - l T < lam * ((T : ℝ) - s)) : l s + lam * s < l T + lam * T := by
  have : lam * ((T : ℝ) - s) = lam * T - lam * s := by ring
  linarith

end Prop6

/-! ## Proposition 4 -/

section Prop4

variable {H Y : Type*}

/-- **Proposition 4, item 1, clockless.**  Two entries with the same state at pass `t` have
the same answer at every later budget.  The next budget's state is `f` of this budget's. -/
theorem clockless_agree_after (f : H → H) (g : H → Y) (a b : H) (t : ℕ)
    (h : f^[t] a = f^[t] b) (m : ℕ) : g (f^[t + m] a) = g (f^[t + m] b) := by
  rw [add_comm, Function.iterate_add_apply, Function.iterate_add_apply, h]

/-- A count-up rollout: pass `t` sees the number of passes done. -/
def runUp (F : ℕ → H → H) : ℕ → H → H
  | 0, h => h
  | t + 1, h => F t (runUp F t h)

/-- **Proposition 4, item 1, a count-up clock is a clockless map** on the state with a pass
counter.  So it keeps the prefix limit. -/
theorem countup_is_clockless (F : ℕ → H → H) :
    ∀ t h, (fun s : H × ℕ => (F s.2 s.1, s.2 + 1))^[t] (h, 0) = (runUp F t h, t)
  | 0, _ => rfl
  | t + 1, h => by
    rw [Function.iterate_succ_apply', countup_is_clockless F t h]
    rfl

/-- **Proposition 4, item 1, count-up keeps the limit.** -/
theorem countup_agree_after (F : ℕ → H → H) (g : H → Y) (a b : H) (t : ℕ)
    (h : runUp F t a = runUp F t b) (m : ℕ) : g (runUp F (t + m) a) = g (runUp F (t + m) b) := by
  have : ∀ m, runUp F (t + m) a = runUp F (t + m) b := by
    intro m
    induction m with
    | zero => exact h
    | succ m ih =>
      show F (t + m) (runUp F (t + m) a) = F (t + m) (runUp F (t + m) b)
      rw [ih]
  rw [this m]

/-- **Proposition 4, item 1, count-down removes the limit.**  Two entries with the same
budget-1 state and different budget-2 states. -/
theorem countdown_next_budget_does_not_factor :
    ∃ (F : ℕ → ℕ → ℕ) (a b : ℕ), runDown F 1 a = runDown F 1 b ∧ runDown F 2 a ≠ runDown F 2 b :=
  ⟨fun r h => if r = 0 then h % 2 else h / 2, 0, 2, by simp [runDown], by simp [runDown]⟩

/-- **Proposition 4, item 1, count-down paths are not prefixes.**  The budget-1 end state is
on no step of the budget-2 path. -/
theorem countdown_path_not_prefix :
    ∃ (F : ℕ → List ℕ → List ℕ), ∀ j, j ≤ 2 → downState F 2 j [] ≠ runDown F 1 [] := by
  refine ⟨fun r h => r :: h, fun j hj => ?_⟩
  interval_cases j <;> simp [downState, runDown]

/-- **FINDING (Proposition 4, item 1).**  "The map cannot run one plan for a short budget and
another for a long one" is a limit on PATHS, not on ANSWERS.  A clockless map whose state
holds the input and a pass counter gives any answer at any budget.  The limit binds only
through the capacity of the state: one state must serve as the short budget's answer and as
the long budget's scratch. -/
theorem counter_realises_any_answers {X : Type*} (a : X → ℕ → Y) :
    ∃ (f : X × ℕ → X × ℕ) (g : X × ℕ → Y), ∀ x T, g (f^[T] (x, 0)) = a x T := by
  refine ⟨fun s => (s.1, s.2 + 1), fun s => a s.1 s.2, fun x T => ?_⟩
  have : ∀ T, (fun s : X × ℕ => (s.1, s.2 + 1))^[T] (x, 0) = (x, T) := by
    intro T
    induction T with
    | zero => rfl
    | succ T ih => rw [Function.iterate_succ_apply', ih]
  rw [this]

/-- **Proposition 4, item 2.**  Correct at every budget `≥ k` iff the state at pass `k` lies
in a set of done states that `f` maps into itself and that the reader maps to `y`. -/
theorem tail_correct_iff_done_set (f : H → H) (g : H → Y) (h₀ : H) (y : Y) (k : ℕ) :
    (∀ T, k ≤ T → g (f^[T] h₀) = y) ↔
      ∃ D : Set H, (∀ h ∈ D, f h ∈ D) ∧ (∀ h ∈ D, g h = y) ∧ f^[k] h₀ ∈ D := by
  constructor
  · intro h
    refine ⟨{s | ∃ m, s = f^[k + m] h₀}, ?_, ?_, ⟨0, rfl⟩⟩
    · rintro s ⟨m, rfl⟩
      exact ⟨m + 1, by rw [← add_assoc, Function.iterate_succ_apply']⟩
    · rintro s ⟨m, rfl⟩
      exact h _ (Nat.le_add_right k m)
  · rintro ⟨D, hD, hg, hk⟩ T hT
    obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hT
    have : ∀ m, f^[k + m] h₀ ∈ D := by
      intro m
      induction m with
      | zero => exact hk
      | succ m ih =>
        rw [← add_assoc, Function.iterate_succ_apply']
        exact hD _ ih
    exact hg _ (this m)

end Prop4

/-! ## Proposition 5 -/

section Prop5

open Prog

/-- A run of `T` thoughts with one think step and no emit step each.  Thought `t + 1` enters
with the exit state of thought `t` (the feed).  `vis R trail` is what a think step may read:
the readable set `R` and the trail of this run's own earlier exit states.  The result is the
last exit state and the trail. -/
def runThoughts {Z : Type*} (f : Z → List Z → Z) (vis : List Z → List Z → List Z)
    (R : List Z) : ℕ → Z → Z × List Z
  | 0, z => (z, [])
  | t + 1, z =>
    ((f (runThoughts f vis R t z).1 (vis R (runThoughts f vis R t z).2)),
      (runThoughts f vis R t z).2 ++ [f (runThoughts f vis R t z).1
        (vis R (runThoughts f vis R t z).2)])

/-- **Proposition 5, item 1.**  With the reads of its own trail masked, a run of `T`
zero-length thoughts is the depth-`T` loop `z ↦ f(z; R)` at one position, and its trail is
the loop's orbit. -/
theorem zero_length_thoughts_are_a_loop {Z : Type*} (f : Z → List Z → Z) (R : List Z) (z : Z) :
    ∀ T, runThoughts f (fun R _ => R) R T z
      = ((fun z => f z R)^[T] z, (List.range T).map fun t => (fun z => f z R)^[t + 1] z)
  | 0 => rfl
  | T + 1 => by
    simp only [runThoughts, zero_length_thoughts_are_a_loop f R z T, List.range_succ,
      List.map_append, List.map_cons, List.map_nil, Function.iterate_succ_apply']

/-- **Proposition 5, item 2, the true part.**  Positions with no feed, each a lookup program
over STATIC facts with fewer than `h` lookups: no position computes the `h`-th hop, however
many positions there are. -/
theorem no_feed_static_positions_add_no_depth {ι : Type*} (p : ι → Prog ℕ) (h : ℕ)
    (hc : ∀ i, cost succT (p i) < h) : ∀ i, ∃ f : ℕ → ℕ, eval f (p i) ≠ f^[h] 0 :=
  fun i => hop_lower_bound (p i) h (hc i)

/-- Extra positions under the causal mask, with no exit-to-entry feed.  Block `0` is one
position per node `v`; it reads the fact of `v`.  Block `d + 1` comes later in the text.  Its
position `v` reads, one layer down, the block-`d` position `v`, then the block-`d` position
that this one names.  Every read is of an earlier position and a lower layer. -/
def blockState {V : Type*} (f : V → V) : ℕ → V → V
  | 0 => f
  | d + 1 => fun v => blockState f d (blockState f d v)

theorem filler_blocks_double {V : Type*} (f : V → V) : ∀ d, blockState f d = f^[2 ^ d]
  | 0 => by simp [blockState]
  | d + 1 => by
    funext v
    rw [blockState, filler_blocks_double f d, pow_succ, Nat.mul_two,
      Function.iterate_add_apply]

lemma succ_lt_two_pow : ∀ D, 2 ≤ D → D + 1 < 2 ^ D := by
  intro D hD
  induction D, hD using Nat.le_induction with
  | base => norm_num
  | succ n _ ih => rw [pow_succ]; omega

/-- **FINDING (Proposition 5, item 2).**  "Every dependence path has at most the layer count
in reads" is true and does not give "extra positions add no serial depth".  With `D ≥ 2`
layers of extra positions that read each other one layer down (no feed, causal order), every
path has `D + 1` reads and the hop reached is `2^D`.  A single position with `D + 1` reads
of static facts fails at that hop.  So the lookup model with composite states predicts that
filler positions CAN raise the solved hop count.  The prediction "the same solved hop count
at every `k`" needs the extra hypothesis that filler states stay static (they do not read
each other across layers). -/
theorem layer_count_does_not_bound_hops (D : ℕ) (hD : 2 ≤ D) :
    (∀ (V : Type) (f : V → V) (x₀ : V), blockState f D x₀ = f^[2 ^ D] x₀) ∧
    (∀ p : Prog ℕ, cost succT p ≤ D + 1 → ∃ f : ℕ → ℕ, eval f p ≠ f^[2 ^ D] 0) :=
  ⟨fun V f x₀ => by rw [filler_blocks_double],
    fun p hp => hop_lower_bound p _ (lt_of_le_of_lt hp (succ_lt_two_pow D hD))⟩

end Prop5

/-! ## Proposition 1, item 4: break-even arithmetic -/

section Prop1

/-- Walk (`q * h` blocks) against ideal doubling (`n * k` blocks, `k = ceil(log2 h)`). -/
theorem walk_vs_double_breakeven (q n h k : ℝ) (hh : 0 < h) :
    q * h < n * k ↔ q < n * k / h := (lt_div_iff₀ hh).symm

/-- Walk against the loop at `c` hops per pass of `L` blocks: the break-even has no `h`. -/
theorem walk_vs_loop_breakeven (q n L h c : ℝ) (hh : 0 < h) (hc : 0 < c) :
    q * h < n * L * h / c ↔ q < n * L / c := by
  rw [lt_div_iff₀ hc, lt_div_iff₀ hc]
  constructor
  · intro H
    have : q * c * h < n * L * h := by linarith
    exact lt_of_mul_lt_mul_right this hh.le
  · intro H
    have := mul_lt_mul_of_pos_right H hh
    linarith

/-- **FINDING (Proposition 1, item 4), a reading aid.**  The table prices the walk at one hop
per block and the loop at the measured `c` hops per pass.  If the walking thought also runs
at the measured rate (`L / c` blocks per hop), the break-even is `q < n`: the walk wins iff
fewer positions walk than loop. -/
theorem walk_vs_loop_breakeven_same_rate (q n L h c : ℝ) (hh : 0 < h) (hc : 0 < c)
    (hL : 0 < L) : q * (L * h / c) < n * L * h / c ↔ q < n := by
  have hpos : 0 < L * h / c := by positivity
  rw [show n * L * h / c = n * (L * h / c) by ring]
  exact ⟨fun H => lt_of_mul_lt_mul_right H hpos.le, fun H => mul_lt_mul_of_pos_right H hpos⟩

/-- **Proposition 1, item 4, the numbers** at `n = 1024`, `L = 6`, `h = 16`, `c = 3.5`. -/
theorem breakeven_numbers :
    Nat.clog 2 16 = 4 ∧ 1024 * Nat.clog 2 16 = 4096 ∧
    |(1024 * 6 * 16 / 3.5 : ℝ) - 28087| < 1 ∧ (1024 * 4 / 16 : ℝ) = 256 ∧
    |(1024 * 6 / 3.5 : ℝ) - 1755| < 1 := by
  have h4 : Nat.clog 2 16 = 4 := by norm_num
  refine ⟨h4, by rw [h4], ?_, by norm_num, ?_⟩ <;> rw [abs_lt] <;> constructor <;> norm_num

end Prop1

/-! ## Proposition 2 -/

section Prop2

open Prog

/-- **Proposition 2, item 1, the fixed-point statement.**  `Φ` is one pass over all
positions and is causal.  `Hs` is a fixed point of the all-token loop.  Each position has at
most one fixed point given the other states.  `S` is the result of a sequential process:
`S i` is a fixed point of position `i` given the finished earlier states (by causality that
is `Φ S i = S i`).  Then `S = Hs` on every position. -/
theorem sequential_fixed_points_eq {H : Type*} (Φ : (ℕ → H) → ℕ → H) (n : ℕ)
    (hc : ∀ X Y i, (∀ j ≤ i, X j = Y j) → Φ X i = Φ Y i)
    (Hs : ℕ → H) (hfix : ∀ i < n, Φ Hs i = Hs i)
    (huniq : ∀ i < n, ∀ (X : ℕ → H) (a b : H),
      Φ (Function.update X i a) i = a → Φ (Function.update X i b) i = b → a = b)
    (S : ℕ → H) (hS : ∀ i < n, Φ S i = S i) : ∀ i < n, S i = Hs i := by
  intro i
  induction i using Nat.strong_induction_on with
  | _ i ih =>
    intro hi
    have h1 : Φ (Function.update Hs i (S i)) i = S i := by
      refine (hc _ S i fun j hj => ?_).trans (hS i hi)
      rcases Nat.lt_or_eq_of_le hj with hlt | rfl
      · rw [Function.update_of_ne (Nat.ne_of_lt hlt)]
        exact (ih j hlt (by omega)).symm
      · rw [Function.update_self]
    have h2 : Φ (Function.update Hs i (Hs i)) i = Hs i := by
      rw [Function.update_eq_self]
      exact hfix i hi
    exact huniq i hi Hs _ _ h1 h2

/-- **Proposition 2, item 1, "converges to `H*`" gives a fixed point** when the pass is
continuous.  This is the hypothesis `hfix` above. -/
theorem loop_limit_is_fixed {H : Type*} [TopologicalSpace H] [T2Space H]
    (Φ : (ℕ → H) → (ℕ → H)) (hΦ : Continuous Φ) (X₀ Hs : ℕ → H)
    (hlim : Filter.Tendsto (fun t => Φ^[t] X₀) Filter.atTop (nhds Hs)) : Φ Hs = Hs :=
  isFixedPt_of_tendsto_iterate hlim hΦ.continuousAt

/-- **FINDING (Proposition 2, item 1).**  "Run position `i` to its fixed point" is not given
by the hypotheses.  Two positions, three states.  The all-token loop reaches its fixed point
in one pass.  Each position has exactly one fixed point given the earlier state.  The
sequential process on position 1, from the same entry state and reading the FINISHED state of
position 0, cycles and never reaches it.  The hidden hypothesis is that each position's own
iteration converges when its inputs are final (for example a contraction in its own state).
The trained loop only ever met unfinished neighbours. -/
theorem sequential_process_can_fail_to_converge :
    ∃ (Φ0 : Fin 3 → Fin 3) (Φ1 : Fin 3 → Fin 3 → Fin 3) (a₀ b₀ a b : Fin 3),
      (∀ t, 1 ≤ t → (fun p : Fin 3 × Fin 3 => (Φ0 p.1, Φ1 p.1 p.2))^[t] (a₀, b₀) = (a, b)) ∧
      (∀ x, Φ0 x = x → x = a) ∧ (∀ a' x y, Φ1 a' x = x → Φ1 a' y = y → x = y) ∧
      Φ1 a b = b ∧ ∀ t, (Φ1 a)^[t] b₀ ≠ b := by
  refine ⟨fun _ => 1, fun a' x => if a' = 0 then 0 else if x = 0 then 0 else if x = 1 then 2
    else 1, 0, 1, 1, 0, ?_, by decide, by decide, by decide, ?_⟩
  · intro t ht
    obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le ht
    clear ht
    induction m with
    | zero => rfl
    | succ m ih => rw [← add_assoc, Function.iterate_succ_apply', ih]; rfl
  · intro t
    have : (fun x : Fin 3 => if (1 : Fin 3) = 0 then (0 : Fin 3) else if x = 0 then 0
        else if x = 1 then 2 else 1)^[t] 1 = 1 ∨
        (fun x : Fin 3 => if (1 : Fin 3) = 0 then (0 : Fin 3) else if x = 0 then 0
        else if x = 1 then 2 else 1)^[t] 1 = 2 := by
      induction t with
      | zero => exact Or.inl rfl
      | succ t ih =>
        rw [Function.iterate_succ_apply']
        rcases ih with h | h <;> rw [h]
        · exact Or.inr (by decide)
        · exact Or.inl (by decide)
    rcases this with h | h <;> rw [h] <;> decide

/-- **Proposition 2, item 2, cost.**  The sequential process costs `L * ∑ τ_i`.  It is at most
the all-token loop's `n * L * T` when no position needs more than `T` passes on final
inputs. -/
theorem sequential_cost_le_loop_cost (n L T : ℕ) (τ : ℕ → ℕ) (hτ : ∀ i < n, τ i ≤ T) :
    L * ∑ i ∈ range n, τ i ≤ n * L * T := by
  have : ∑ i ∈ range n, τ i ≤ ∑ _i ∈ range n, T :=
    Finset.sum_le_sum fun i hi => hτ i (Finset.mem_range.1 hi)
  rw [Finset.sum_const, card_range, smul_eq_mul] at this
  calc L * ∑ i ∈ range n, τ i ≤ L * (n * T) := Nat.mul_le_mul_left L this
    _ = n * L * T := by ring

/-- **Proposition 2, item 2, constant need.**  With `τ_i = τ` the cost is `n * L * τ`: no `h`
in it. -/
theorem sequential_cost_const (n L τ : ℕ) : L * ∑ _i ∈ range n, τ = n * L * τ := by
  rw [Finset.sum_const, card_range, smul_eq_mul]; ring

/-- **Proposition 2, item 2, the bound on `T`, single-thread case.**  A loop that is ONE
lookup program (`b` reads per pass) needs `h ≤ b * T` for the `h`-th hop. -/
theorem single_thread_passes_lower_bound (step : ℕ → Prog ℕ) (b T h : ℕ)
    (hstep : ∀ v, cost succT (step v) ≤ b)
    (hcorrect : ∀ f : ℕ → ℕ, eval f (loop step T 0) = f^[h] 0) : h ≤ b * T := by
  have := passes_needed (ret 0) step ret 0 b 0 T h (by simp [cost]) hstep
    (fun v => by simp [cost]) (fun f => by
      have h1 : ∀ p : Prog ℕ, Prog.bind p ret = p := by
        intro p
        induction p with
        | ret v => rfl
        | ask x k ih =>
          show ask x (fun v => Prog.bind (k v) ret) = ask x k
          congr 1
          funext v
          exact ih v
      show eval f (Prog.bind (loop step T 0) ret) = _
      rw [h1]
      exact hcorrect f)
  omega

/-- **FINDING (Proposition 2, item 2).**  "`T` is at least the longest dependence chain
divided by the reads per pass" is false for the all-token loop in the lookup model of
section 1, where a stored state may hold a composite.  With one read per position per pass,
`T` passes resolve a chain of `2^T` hops (this is Proposition 1, item 2).  The bound holds
for a single thread (`single_thread_passes_lower_bound`) or under the relay conjecture. -/
theorem all_token_loop_beats_chain_over_reads (T : ℕ) (hT : 2 ≤ T) :
    ∃ h, T + 1 < h ∧ ∀ (V : Type) (f : V → V) (x₀ : V), blockState f T x₀ = f^[h] x₀ :=
  ⟨2 ^ T, succ_lt_two_pow T hT, fun V f x₀ => by rw [filler_blocks_double]⟩

end Prop2

end TulExploration.Energy

section AxiomAudit
open TulExploration.Energy
#print axioms random_stop_objective
#print axioms stop_objective_ge_floor
#print axioms stop_objective_eq_floor_iff
#print axioms floor_not_attained
#print axioms scratch_plan_better_iff
#print axioms scratch_price_vs_floor
#print axioms scratch_only_if_fails_without_early_optimal_control
#print axioms early_decodability_not_forced
#print axioms poisson6_clamped_mass
#print axioms countdown_objective_const
#print axioms countdown_optimum_le
#print axioms countdown_only_end_states
#print axioms input_stop_oracle
#print axioms input_stop_touches_only_mass
#print axioms input_stop_touches_mass
#print axioms independence_needed
#print axioms budget_needs_the_walk
#print axioms stepwise_halt_exact
#print axioms stepwise_realises_any_stopping_time
#print axioms upper_budget_with_done_set
#print axioms runDown_eq_downState
#print axioms clockless_exact_sum_calls
#print axioms countdown_exact_sum_calls
#print axioms stop_objective_affine
#print axioms stop_objective_hasDerivAt
#print axioms no_price_no_early_stop
#print axioms no_price_optimal_iff
#print axioms price_gives_signal
#print axioms clockless_agree_after
#print axioms countup_is_clockless
#print axioms countup_agree_after
#print axioms countdown_next_budget_does_not_factor
#print axioms countdown_path_not_prefix
#print axioms counter_realises_any_answers
#print axioms tail_correct_iff_done_set
#print axioms zero_length_thoughts_are_a_loop
#print axioms no_feed_static_positions_add_no_depth
#print axioms layer_count_does_not_bound_hops
#print axioms walk_vs_double_breakeven
#print axioms walk_vs_loop_breakeven
#print axioms walk_vs_loop_breakeven_same_rate
#print axioms breakeven_numbers
#print axioms sequential_fixed_points_eq
#print axioms loop_limit_is_fixed
#print axioms sequential_process_can_fail_to_converge
#print axioms sequential_cost_le_loop_cost
#print axioms single_thread_passes_lower_bound
#print axioms all_token_loop_beats_chain_over_reads
end AxiomAudit
