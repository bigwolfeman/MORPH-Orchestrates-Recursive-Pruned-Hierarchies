/-
Copyright (c) 2026 MORPH contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: MORPH theory agent (Kurt)
-/
import Mathlib
import TulExploration.Hops

/-!
# Energy TUL: which training forward can amortise depth?

## Model

A TRAINING FORWARD (`Forward E P`) is a finite DAG of EVENTS.  One event is one evaluation of
the weight-tied core at one position (unit of cost: `L` blocks at one position).

* `pos e`   : the position (statement) the event evaluates.
* `reads e` : the earlier-computed states the event may read.
* `lvl e`   : the parallel stage the event runs in.  A read goes to a strictly lower stage
  (`lvl_lt`), so all events of one stage run in one batched call.
* `grad e`  : the event carries gradient.

Three costs: `flops` (number of events), `gradFlops` (number of gradient events),
`serialDepth` (number of stages: the wall clock on a GPU, in units of one pass).

The TASK is a set of dependency chains.  A position is a pair `(c, j)`: chain `c`, dependency
depth `j`; `(c, 0)` is the head.  An event is RESOLVED (`Res F r e`) when its state holds the
head label, under the measured RELAY rule with reach `r` per event:

* base: depth `≤ r` resolves from the raw tokens;
* step: the event reads a resolved event on the same chain at most `r` links up
  (or at its own position: a carry);
* in both cases every statement strictly between the source and the event runs in the same
  stage (`CoEv`): the label crosses a statement only where that statement is evaluated.

A reach LAW (`Obeys`) is the map-class abstraction: `span e ≤ g (largest span read)`.
The relay is the additive law `g s = s + r`; pointer doubling is `g s = 2 s + 1`.

## Main results

Lower bounds, for EVERY forward (any schedule, any read pattern, any gradient pattern):
* `span_le_iterate`        : `span e ≤ g^[lvl e + 1] 0`.
* `depth_ge_additive`      : additive law: a span of `h` needs `h ≤ r * serialDepth`.
* `depth_ge_doubling`      : doubling law: `h < 2 ^ serialDepth`.
* `relay_depth_lower`      : a resolved event at depth `h` forces `h ≤ r * serialDepth`.
* `flops_ge_card`          : touching every statement of a set costs one event each.
* `detach_res`, `detach_flops`, `detach_serialDepth` : cutting gradient changes neither what
  is solved nor the two forward costs.  Only `gradFlops` moves.

The five forwards of 2026-11-20:
* `stock_flops`, `stock_solves_iff` : `T` synchronous passes cost `n T` and resolve depth `h`
  iff `h ≤ r T`.  `shallow_fails` is the `T = 2` case.
* `twoStage_gradFlops`, `twoStage_solves_iff` : `k` no-grad passes and `κ` live passes: the
  gradient cost is `n κ`, the solved depth is still `r (k + κ)`: capped by the sweep.
* `seq_resolves_all`, `seq_serialDepth_ge` : the text-order sequential schedule costs `n` and
  resolves every text-ordered chain, at serial depth `≥ n`.

Constructions and optimality:
* `frontier_resolves_all`, `frontier_flops`, `frontier_serialDepth_le` : the WAVEFRONT
  schedule (stage = dependency band, one event per statement) resolves everything with
  `flops = n` and `serialDepth ≤ ⌈h / r⌉`.
* `frontier_depth_optimal`, `frontier_flops_optimal` : both are minimal over all forwards.
* `stock_not_flops_optimal` : a stock loop that solves depth `h` spends at least `⌈h / r⌉`
  times the wavefront's FLOPs at no gain in serial depth.
* `oblivious_single_shot_serial` : a single-shot schedule that does NOT know the dependency
  depths and resolves every text-ordered task has `serialDepth ≥ n`.  So the gap between the
  sequential schedule and the wavefront is the price of not knowing which positions are ready.

FORMAL.md section 5 question 6:
* `seq_resolves_all_iff` : arrival order amortises a chain task iff every link points
  backward in the text.
* `forward_link_unresolvable` : a statement whose predecessor is later in the text is resolved
  by NO causal forward, at any cost.  Its depth must be spent later, at the reader.
-/

open Finset

namespace TulExploration.Energy.Amortise

/-- A training forward: a DAG of core evaluations with a parallel schedule. -/
structure Forward (E P : Type) where
  /-- The position an event evaluates. -/
  pos : E → P
  /-- The parallel stage of an event. -/
  lvl : E → ℕ
  /-- The earlier-computed states an event may read. -/
  reads : E → Finset E
  /-- The event carries gradient. -/
  grad : E → Bool
  /-- A read goes to a strictly earlier stage. -/
  lvl_lt : ∀ e, ∀ e' ∈ reads e, lvl e' < lvl e

namespace Forward

variable {E P : Type}

/-! ## Costs -/

/-- FLOPs: the number of core evaluations. -/
def flops [Fintype E] (_F : Forward E P) : ℕ := Fintype.card E

/-- Gradient FLOPs: the number of evaluations that carry gradient. -/
def gradFlops [Fintype E] (F : Forward E P) : ℕ := (univ.filter fun e => F.grad e = true).card

/-- Serial depth: the number of parallel stages. -/
def serialDepth [Fintype E] (F : Forward E P) : ℕ := univ.sup fun e => F.lvl e + 1

lemma lvl_lt_serialDepth [Fintype E] (F : Forward E P) (e : E) : F.lvl e < F.serialDepth :=
  Finset.le_sup (f := fun e => F.lvl e + 1) (mem_univ e)

lemma gradFlops_le_flops [Fintype E] (F : Forward E P) : F.gradFlops ≤ F.flops := by
  unfold gradFlops flops
  exact (card_filter_le _ _).trans (by simp)

/-- A forward whose stages hold one event each is as deep as it is large. -/
lemma card_le_serialDepth_of_injective [Fintype E] (F : Forward E P)
    (hinj : Function.Injective F.lvl) : Fintype.card E ≤ F.serialDepth := by
  have h := Finset.card_le_card_of_injOn (s := (univ : Finset E)) (t := range F.serialDepth)
    F.lvl (fun e _ => by simpa using F.lvl_lt_serialDepth e) (fun a _ b _ hab => hinj hab)
  simpa using h

/-! ## Reach laws and the serial-depth lower bound -/

/-- `span` obeys the reach law `g`: a state spans at most `g` of the largest span it read. -/
def Obeys (F : Forward E P) (g : ℕ → ℕ) (span : E → ℕ) : Prop :=
  ∀ e, span e ≤ g ((F.reads e).sup span)

/-- **Depth law.**  Under a monotone reach law `g`, stage `ℓ` holds a span of at most
`g^[ℓ + 1] 0`.  No schedule, read pattern or gradient pattern enters. -/
theorem span_le_iterate (F : Forward E P) {g : ℕ → ℕ} (hg : Monotone g) {span : E → ℕ}
    (h : F.Obeys g span) : ∀ e, span e ≤ g^[F.lvl e + 1] 0 := by
  have hmono : Monotone fun n => g^[n] 0 := hg.monotone_iterate_of_le_map (Nat.zero_le _)
  intro e
  induction hn : F.lvl e using Nat.strong_induction_on generalizing e with
  | _ n ih =>
    have hsup : (F.reads e).sup span ≤ g^[n] 0 := by
      refine Finset.sup_le fun e' he' => ?_
      have hl : F.lvl e' < n := hn ▸ F.lvl_lt e e' he'
      exact (ih _ hl e' rfl).trans (hmono hl)
    calc span e ≤ g ((F.reads e).sup span) := h e
      _ ≤ g (g^[n] 0) := hg hsup
      _ = g^[n + 1] 0 := (Function.iterate_succ_apply' g n 0).symm

lemma iterate_add_const (r : ℕ) : ∀ n, (fun s => s + r)^[n] 0 = r * n
  | 0 => by simp
  | n + 1 => by rw [Function.iterate_succ_apply', iterate_add_const r n, Nat.mul_succ]

lemma iterate_double : ∀ n, (fun s => 2 * s + 1)^[n] 0 + 1 = 2 ^ n
  | 0 => by simp
  | n + 1 => by
    rw [Function.iterate_succ_apply', pow_succ]
    have := iterate_double n
    omega

/-- **Lower bound (a), additive law (the relay, the walk).**  If a pass adds at most `r` to the
span, then a span of `h` needs `h ≤ r * serialDepth`: at least `⌈h / r⌉` sequential stages,
on whatever axis the forward lays them. -/
theorem depth_ge_additive [Fintype E] (F : Forward E P) {r : ℕ} {span : E → ℕ}
    (h : F.Obeys (fun s => s + r) span) (e : E) : span e ≤ r * F.serialDepth := by
  have h1 := F.span_le_iterate (g := fun s => s + r) (fun a b hab => by simpa using hab) h e
  rw [iterate_add_const] at h1
  exact h1.trans (Nat.mul_le_mul_left r (F.lvl_lt_serialDepth e))

/-- **Lower bound (a), doubling law.**  If a pass may compose two composites (pointer jumping),
the span is below `2 ^ serialDepth`: at least `log₂ h` stages, and no law of this kind does
better. -/
theorem depth_ge_doubling [Fintype E] (F : Forward E P) {span : E → ℕ}
    (h : F.Obeys (fun s => 2 * s + 1) span) (e : E) : span e < 2 ^ F.serialDepth := by
  have h1 := F.span_le_iterate (g := fun s => 2 * s + 1)
    (fun a b hab => by simpa using hab) h e
  have h2 := iterate_double (F.lvl e + 1)
  have h3 : 2 ^ (F.lvl e + 1) ≤ 2 ^ F.serialDepth :=
    Nat.pow_le_pow_right (by norm_num) (F.lvl_lt_serialDepth e)
  omega

/-- The doubling law is met: `t` compositions reach hop `2 ^ t` (`double_iterate`, HOPS). -/
theorem doubling_reaches {α : Type} (f : α → α) (t : ℕ) :
    (fun g : α → α => g ∘ g)^[t] f = f^[2 ^ t] :=
  TulExploration.double_iterate f t

/-! ## FLOPs lower bound -/

/-- **One event per touched statement.**  A forward that evaluates every position of `S` has
at least `|S|` events. -/
theorem flops_ge_card [Fintype E] [DecidableEq P] (F : Forward E P) (S : Finset P)
    (hS : ∀ p ∈ S, ∃ e, F.pos e = p) : S.card ≤ F.flops := by
  have hsub : S ⊆ univ.image F.pos := fun p hp => by
    obtain ⟨e, he⟩ := hS p hp
    exact mem_image.2 ⟨e, mem_univ e, he⟩
  exact (card_le_card hsub).trans (card_image_le.trans (by simp [flops]))

/-! ## Gradient: detaching is free in the forward costs -/

/-- Keep gradient only on the events `live` marks. -/
def detach (F : Forward E P) (live : E → Bool) : Forward E P :=
  { F with grad := fun e => F.grad e && live e }

theorem detach_flops [Fintype E] (F : Forward E P) (live : E → Bool) :
    (F.detach live).flops = F.flops := rfl

theorem detach_serialDepth [Fintype E] (F : Forward E P) (live : E → Bool) :
    (F.detach live).serialDepth = F.serialDepth := rfl

theorem detach_gradFlops_le [Fintype E] (F : Forward E P) (live : E → Bool) :
    (F.detach live).gradFlops ≤ F.gradFlops := by
  unfold gradFlops
  refine card_le_card fun e he => ?_
  simp only [detach, mem_filter, mem_univ, true_and, Bool.and_eq_true] at he ⊢
  exact he.1

/-! ## The relay rule -/

variable {C : Type}

/-- Every statement strictly between depth `j` and the event's own depth, on the event's
chain, is evaluated in the event's stage. -/
def CoEv (F : Forward E (C × ℕ)) (e : E) (j : ℕ) : Prop :=
  ∀ i, j < i → i < (F.pos e).2 → ∃ e'', F.pos e'' = ((F.pos e).1, i) ∧ F.lvl e'' = F.lvl e

/-- The event's state holds the head label, under the relay rule with reach `r`. -/
inductive Res (F : Forward E (C × ℕ)) (r : ℕ) : E → Prop
  | base (e : E) : (F.pos e).2 ≤ r → F.CoEv e 0 → Res F r e
  | step (e e' : E) : e' ∈ F.reads e → Res F r e' → (F.pos e').1 = (F.pos e).1 →
      (F.pos e').2 ≤ (F.pos e).2 → (F.pos e).2 ≤ (F.pos e').2 + r → F.CoEv e (F.pos e').2 →
      Res F r e

/-- A resolved event at depth `d` sits at stage `ℓ` with `d ≤ r (ℓ + 1)`. -/
theorem res_depth_le (F : Forward E (C × ℕ)) (r : ℕ) {e : E} (h : Res F r e) :
    (F.pos e).2 ≤ r * (F.lvl e + 1) := by
  induction h with
  | base e hd _ => exact hd.trans (Nat.le_mul_of_pos_right r (Nat.succ_pos _))
  | step e e' hr _ _ _ hle _ ih =>
    have hl : F.lvl e' + 1 ≤ F.lvl e := F.lvl_lt e e' hr
    have := Nat.mul_le_mul_left r hl
    rw [Nat.mul_succ]
    omega

/-- **Lower bound (a) for the relay.**  ANY forward that resolves a statement at depth `h` has
`h ≤ r * serialDepth`.  The stock loop puts these stages on the pass axis, the sequential
schedule on the sequence axis; no forward removes them. -/
theorem relay_depth_lower [Fintype E] (F : Forward E (C × ℕ)) (r : ℕ) {e : E}
    (h : Res F r e) : (F.pos e).2 ≤ r * F.serialDepth :=
  (res_depth_le F r h).trans (Nat.mul_le_mul_left r (F.lvl_lt_serialDepth e))

/-- Detaching does not change what is resolved. -/
theorem detach_res (F : Forward E (C × ℕ)) (live : E → Bool) (r : ℕ) (e : E) :
    Res (F.detach live) r e ↔ Res F r e := by
  constructor
  · intro h
    induction h with
    | base e hd hc => exact Res.base e hd hc
    | step e e' hr _ hc hle hle' hco ih => exact Res.step e e' hr ih hc hle hle' hco
  · intro h
    induction h with
    | base e hd hc => exact Res.base e hd hc
    | step e e' hr _ hc hle hle' hco ih => exact Res.step e e' hr ih hc hle hle' hco

/-- **Single-shot relay at reach 1.**  When every position is evaluated once, a resolved event
at depth `≥ 2` has its predecessor statement evaluated in a strictly earlier stage. -/
theorem res_single_shot_pred (F : Forward E (C × ℕ)) (hinj : Function.Injective F.pos) {e : E}
    (h : Res F 1 e) (hd : 2 ≤ (F.pos e).2) :
    ∃ e', F.pos e' = ((F.pos e).1, (F.pos e).2 - 1) ∧ F.lvl e' < F.lvl e := by
  cases h with
  | base _ hle _ => omega
  | step _ e' hr _ hc hle hle' _ =>
    by_cases hsame : (F.pos e').2 = (F.pos e).2
    · have : e' = e := hinj (Prod.ext hc hsame)
      exact absurd (this ▸ F.lvl_lt e e' hr) (lt_irrefl _)
    · exact ⟨e', Prod.ext hc (by simp only; omega), F.lvl_lt e e' hr⟩

end Forward

open Forward

/-! ## Forward 1: the stock synchronous loop (and the shallow loop) -/

/-- `T` synchronous passes over `m` chains of depth `0 .. h`.  Pass `t` reads pass `t - 1`. -/
def stock (m h T : ℕ) : Forward ((Fin m × Fin (h + 1)) × Fin T) (Fin m × ℕ) where
  pos x := (x.1.1, x.1.2.val)
  lvl x := x.2.val
  reads x := univ.filter fun y => y.2.val + 1 = x.2.val
  grad _ := true
  lvl_lt x y hy := by
    have := (mem_filter.1 hy).2
    omega

theorem stock_flops (m h T : ℕ) : (stock m h T).flops = m * (h + 1) * T := by
  simp [Forward.flops]

theorem stock_gradFlops (m h T : ℕ) : (stock m h T).gradFlops = m * (h + 1) * T := by
  simp [Forward.gradFlops, stock]

theorem stock_serialDepth_le (m h T : ℕ) : (stock m h T).serialDepth ≤ T :=
  Finset.sup_le fun x _ => x.2.isLt

/-- After pass `t` (counted from 0) the stock loop holds every depth `≤ r (t + 1)`. -/
theorem stock_res (m h T r : ℕ) : ∀ (n : ℕ) (c : Fin m) (j : Fin (h + 1)) (t : Fin T),
    t.val = n → j.val ≤ r * (n + 1) → Res (stock m h T) r ((c, j), t) := by
  intro n
  induction n with
  | zero =>
    intro c j t ht hj
    refine Res.base _ (by simpa [stock] using hj) ?_
    intro i _ hi
    exact ⟨((c, ⟨i, lt_trans hi j.isLt⟩), t), rfl, rfl⟩
  | succ n ih =>
    intro c j t ht hj
    have htT : n < T := by have := t.isLt; omega
    by_cases hcarry : j.val ≤ r * (n + 1)
    · refine Res.step _ ((c, j), ⟨n, htT⟩) ?_ (ih c j ⟨n, htT⟩ rfl hcarry) rfl le_rfl
        (Nat.le_add_right _ _) ?_
      · simp [stock, ht]
      · intro i h1 h2
        simp only [stock] at h1 h2
        omega
    · have hjr : r ≤ j.val := by
        have : r ≤ r * (n + 1) := Nat.le_mul_of_pos_right r (Nat.succ_pos _)
        omega
      have hsrc : j.val - r < h + 1 := lt_of_le_of_lt (Nat.sub_le _ _) j.isLt
      have hsrc' : j.val - r ≤ r * (n + 1) := by
        rw [Nat.mul_succ] at hj
        omega
      refine Res.step _ ((c, ⟨j.val - r, hsrc⟩), ⟨n, htT⟩) ?_
        (ih c ⟨j.val - r, hsrc⟩ ⟨n, htT⟩ rfl hsrc') rfl ?_ ?_ ?_
      · simp [stock, ht]
      · simp [stock]
      · simp only [stock]
        omega
      · intro i _ hi
        simp only [stock] at hi
        exact ⟨((c, ⟨i, lt_trans hi j.isLt⟩), t), rfl, rfl⟩

/-- **The stock loop solves depth `h` iff `h ≤ r T`.**  Its depth is all on the pass axis. -/
theorem stock_solves_iff (m h T r : ℕ) (c : Fin m) :
    (∃ t : Fin T, Res (stock m h T) r ((c, Fin.last h), t)) ↔ 0 < T ∧ h ≤ r * T := by
  constructor
  · rintro ⟨t, ht⟩
    refine ⟨Nat.pos_of_ne_zero fun h0 => by subst h0; exact t.elim0, ?_⟩
    have := relay_depth_lower _ r ht
    exact this.trans (Nat.mul_le_mul_left r (stock_serialDepth_le m h T))
  · rintro ⟨hT, hh⟩
    refine ⟨⟨T - 1, by omega⟩, stock_res m h T r (T - 1) c (Fin.last h) _ rfl ?_⟩
    rw [Nat.sub_add_cancel hT]
    exact hh

/-- **The shallow loop.**  Two passes cannot hold a chain deeper than `2 r`, whatever is
trained: with `r = 3` that is 6 hops (measured: 4). -/
theorem shallow_fails (m h r : ℕ) (c : Fin m) (hh : 2 * r < h) (t : Fin 2) :
    ¬ Res (stock m h 2) r ((c, Fin.last h), t) := by
  intro hres
  have := ((stock_solves_iff m h 2 r c).1 ⟨t, hres⟩).2
  omega

/-! ## Forward 2: two-stage (no-grad sweep, then live passes) -/

/-- `k` synchronous passes without gradient, then `κ` live passes: the stock loop of
`k + κ` passes with the gradient cut before pass `k`. -/
def twoStage (m h k κ : ℕ) : Forward ((Fin m × Fin (h + 1)) × Fin (k + κ)) (Fin m × ℕ) :=
  (stock m h (k + κ)).detach fun x => decide (k ≤ x.2.val)

theorem twoStage_flops (m h k κ : ℕ) : (twoStage m h k κ).flops = m * (h + 1) * (k + κ) :=
  stock_flops m h (k + κ)

/-- The gradient cost of the two-stage forward is `n κ`. -/
theorem twoStage_gradFlops (m h k κ : ℕ) : (twoStage m h k κ).gradFlops = m * (h + 1) * κ := by
  unfold Forward.gradFlops
  have hset : (univ.filter fun e => (twoStage m h k κ).grad e = true)
      = (univ : Finset ((Fin m × Fin (h + 1)) × Fin κ)).image
          (fun x => (x.1, Fin.natAdd k x.2)) := by
    ext x
    simp only [twoStage, Forward.detach, stock, Bool.true_and, decide_eq_true_eq, mem_filter,
      mem_univ, true_and, mem_image]
    constructor
    · intro hx
      refine ⟨(x.1, ⟨x.2.val - k, by have := x.2.isLt; omega⟩), ?_⟩
      refine Prod.ext rfl (Fin.ext ?_)
      simp only [Fin.natAdd_mk]
      omega
    · rintro ⟨y, rfl⟩
      simp
  rw [hset, card_image_of_injective]
  · simp
  · intro a b hab
    simp only [Prod.mk.injEq] at hab
    exact Prod.ext hab.1 (Fin.natAdd_injective _ _ hab.2)

/-- **The two-stage forward is capped by its sweep.**  It resolves depth `h` iff
`h ≤ r (k + κ)`: the no-grad passes pay the depth in full.  Only the gradient is amortised. -/
theorem twoStage_solves_iff (m h k κ r : ℕ) (c : Fin m) :
    (∃ t, Res (twoStage m h k κ) r ((c, Fin.last h), t)) ↔ 0 < k + κ ∧ h ≤ r * (k + κ) := by
  rw [← stock_solves_iff m h (k + κ) r c]
  exact exists_congr fun t => detach_res _ _ r _

/-! ## Forward 3: the wavefront (frontier) schedule -/

/-- The wavefront: each statement is evaluated ONCE, in the stage of its dependency band
(depths `b r + 1 .. (b + 1) r` are band `b`; the head joins band 0).  It reads every earlier
band's finished states. -/
def frontier (m h r : ℕ) : Forward (Fin m × Fin (h + 1)) (Fin m × ℕ) where
  pos x := (x.1, x.2.val)
  lvl x := (x.2.val - 1) / r
  reads x := univ.filter fun y => (y.2.val - 1) / r < (x.2.val - 1) / r
  grad _ := true
  lvl_lt _ _ hy := (mem_filter.1 hy).2

theorem frontier_flops (m h r : ℕ) : (frontier m h r).flops = m * (h + 1) := by
  simp [Forward.flops]

theorem frontier_gradFlops (m h r : ℕ) : (frontier m h r).gradFlops = m * (h + 1) := by
  simp [Forward.gradFlops, frontier]

/-- The wavefront has `⌈h / r⌉` stages (`(h - 1) / r + 1`). -/
theorem frontier_serialDepth_le (m h r : ℕ) : (frontier m h r).serialDepth ≤ (h - 1) / r + 1 := by
  refine Finset.sup_le fun x _ => Nat.succ_le_succ (Nat.div_le_div_right ?_)
  have := x.2.isLt
  omega

/-- **The wavefront resolves every statement**, one evaluation each. -/
theorem frontier_resolves_all (m h r : ℕ) (hr : 0 < r) (c : Fin m) :
    ∀ (n : ℕ) (j : Fin (h + 1)), j.val = n → Res (frontier m h r) r (c, j) := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro j hj
    by_cases hbase : j.val ≤ r
    · refine Res.base _ hbase ?_
      intro i h1 h2
      refine ⟨(c, ⟨i, lt_trans h2 j.isLt⟩), rfl, ?_⟩
      simp only [frontier] at h2 ⊢
      rw [Nat.div_eq_of_lt (by omega), Nat.div_eq_of_lt (by omega)]
    · obtain ⟨b, hb⟩ : ∃ b, b = (j.val - 1) / r := ⟨_, rfl⟩
      have h1 : b * r ≤ j.val - 1 := hb ▸ Nat.div_mul_le_self _ _
      have h2 : j.val - 1 < b * r + r := by
        have e1 := Nat.div_add_mod (j.val - 1) r
        rw [← hb, Nat.mul_comm] at e1
        have e2 := Nat.mod_lt (j.val - 1) hr
        omega
      have hbpos : 0 < b := by
        rcases Nat.eq_zero_or_pos b with h0 | h0
        · rw [h0, Nat.zero_mul] at h2
          omega
        · exact h0
      have hbr : 0 < b * r := Nat.mul_pos hbpos hr
      have hsrc : b * r < h + 1 := by have := j.isLt; omega
      have hlvl : (b * r - 1) / r < b := (Nat.div_lt_iff_lt_mul hr).2 (by omega)
      refine Res.step _ (c, ⟨b * r, hsrc⟩) ?_ (ih (b * r) (by omega) ⟨b * r, hsrc⟩ rfl) rfl
        ?_ ?_ ?_
      · simp only [frontier, mem_filter, mem_univ, true_and]
        rw [← hb]
        exact hlvl
      · simp only [frontier]
        omega
      · simp only [frontier]
        omega
      · intro i hi1 hi2
        simp only [frontier] at hi1 hi2
        refine ⟨(c, ⟨i, lt_trans hi2 j.isLt⟩), rfl, ?_⟩
        simp only [frontier]
        rw [← hb]
        exact Nat.div_eq_of_lt_le (by omega) (by rw [Nat.succ_mul]; omega)

/-- **The wavefront is depth-optimal.**  Any forward, on any event set, that resolves a
statement at depth `h` has at least as many stages as the wavefront. -/
theorem frontier_depth_optimal {E C : Type} [Fintype E] (G : Forward E (C × ℕ)) (m h r : ℕ)
    (hr : 0 < r) (hh : 0 < h) {e : E} (hres : Res G r e) (hd : (G.pos e).2 = h) :
    (frontier m h r).serialDepth ≤ G.serialDepth := by
  have h1 := relay_depth_lower G r hres
  rw [hd] at h1
  refine (frontier_serialDepth_le m h r).trans (Nat.succ_le_of_lt ?_)
  refine (Nat.div_lt_iff_lt_mul hr).2 ?_
  rw [Nat.mul_comm]
  omega

/-- **The wavefront is FLOP-optimal.**  Any forward that evaluates every statement of the
task has at least as many events as the wavefront. -/
theorem frontier_flops_optimal {E : Type} [Fintype E] (G : Forward E (Fin m × ℕ)) (h r : ℕ)
    (hall : ∀ (c : Fin m) (j : Fin (h + 1)), ∃ e, G.pos e = (c, j.val)) :
    (frontier m h r).flops ≤ G.flops := by
  classical
  rw [frontier_flops]
  have := flops_ge_card G ((univ : Finset (Fin m × Fin (h + 1))).image fun x => (x.1, x.2.val))
    (fun p hp => by
      obtain ⟨x, _, rfl⟩ := mem_image.1 hp
      exact hall x.1 x.2)
  rwa [card_image_of_injective _ (fun a b hab => by
    simp only [Prod.mk.injEq] at hab
    exact Prod.ext hab.1 (Fin.ext hab.2)), card_univ, Fintype.card_prod, Fintype.card_fin,
    Fintype.card_fin] at this

/-- **The stock loop is not FLOP-optimal.**  A stock loop that solves depth `h` spends at
least `⌈h / r⌉` times the wavefront's FLOPs, and its serial depth is no smaller. -/
theorem stock_not_flops_optimal (m h T r : ℕ) (hr : 0 < r) (hh : 0 < h) (c : Fin m)
    (hsolve : ∃ t : Fin T, Res (stock m h T) r ((c, Fin.last h), t)) :
    (frontier m h r).flops * ((h - 1) / r + 1) ≤ (stock m h T).flops ∧
      (frontier m h r).serialDepth ≤ (stock m h T).serialDepth := by
  obtain ⟨t, ht⟩ := hsolve
  have hdepth := frontier_depth_optimal (stock m h T) m h r hr hh ht rfl
  refine ⟨?_, hdepth⟩
  rw [frontier_flops, stock_flops]
  refine Nat.mul_le_mul_left _ ?_
  have h1 := relay_depth_lower _ r ht
  have h2 := stock_serialDepth_le m h T
  have h3 : h ≤ r * T := h1.trans (Nat.mul_le_mul_left r h2)
  refine Nat.succ_le_of_lt ((Nat.div_lt_iff_lt_mul hr).2 ?_)
  rw [Nat.mul_comm]
  omega

/-! ## Forward 4: the sequential schedule, and why an oblivious schedule must be serial -/

/-- The sequential schedule for a text order `τ`: each statement is evaluated once, at its
text index, and reads every earlier finished state. -/
def seqF (m h : ℕ) (τ : Fin m × Fin (h + 1) → ℕ) : Forward (Fin m × Fin (h + 1)) (Fin m × ℕ) where
  pos x := (x.1, x.2.val)
  lvl x := τ x
  reads x := univ.filter fun y => τ y < τ x
  grad _ := true
  lvl_lt _ _ hy := (mem_filter.1 hy).2

theorem seq_flops (m h : ℕ) (τ : Fin m × Fin (h + 1) → ℕ) : (seqF m h τ).flops = m * (h + 1) := by
  simp [Forward.flops]

/-- The sequential schedule is as deep as the row is long. -/
theorem seq_serialDepth_ge (m h : ℕ) (τ : Fin m × Fin (h + 1) → ℕ) (hτ : Function.Injective τ) :
    m * (h + 1) ≤ (seqF m h τ).serialDepth := by
  have := (seqF m h τ).card_le_serialDepth_of_injective hτ
  simpa using this

/-- **FORMAL.md question 6, the characterisation.**  At reach 1 the arrival-order schedule
resolves every statement iff every link (past the free first one) points backward in the
text.  One against-text link and arrival order no longer amortises the depth. -/
theorem seq_resolves_all_iff (m h : ℕ) (τ : Fin m × Fin (h + 1) → ℕ) :
    (∀ x, Res (seqF m h τ) 1 x) ↔
      ∀ (c : Fin m) (j j' : Fin (h + 1)), 1 ≤ j.val → j.val + 1 = j'.val → τ (c, j) < τ (c, j') := by
  constructor
  · intro hall c j j' hj hjj'
    obtain ⟨⟨c', j''⟩, he', hlt⟩ := res_single_shot_pred (seqF m h τ)
      (fun a b hab => by
        simp only [seqF, Prod.mk.injEq] at hab
        exact Prod.ext hab.1 (Fin.ext hab.2))
      (hall (c, j')) (by simp only [seqF]; omega)
    simp only [seqF, Prod.mk.injEq] at he' hlt
    obtain ⟨rfl, h2⟩ := he'
    have : j'' = j := Fin.ext (by omega)
    subst this
    exact hlt
  · intro hτ
    rintro ⟨c, j⟩
    by_cases hj : j.val ≤ 1
    · refine Res.base _ hj ?_
      intro i h1 h2
      simp only [seqF] at h2
      omega
    · have hp : j.val - 1 < h + 1 := lt_of_le_of_lt (Nat.sub_le _ _) j.isLt
      refine Res.step _ (c, ⟨j.val - 1, hp⟩) ?_ ?_ rfl ?_ ?_ ?_
      · simp only [seqF, mem_filter, mem_univ, true_and]
        exact hτ c ⟨j.val - 1, hp⟩ j (by simp only; omega) (by simp only; omega)
      · exact (seq_resolves_aux m h τ hτ c (j.val - 1) ⟨j.val - 1, hp⟩ rfl)
      · simp [seqF]
      · simp only [seqF]; omega
      · intro i h1 h2
        simp only [seqF] at h1 h2
        omega
where
  /-- Induction along one chain. -/
  seq_resolves_aux (m h : ℕ) (τ : Fin m × Fin (h + 1) → ℕ)
      (hτ : ∀ (c : Fin m) (j j' : Fin (h + 1)), 1 ≤ j.val → j.val + 1 = j'.val →
        τ (c, j) < τ (c, j')) (c : Fin m) :
      ∀ (n : ℕ) (j : Fin (h + 1)), j.val = n → Res (seqF m h τ) 1 (c, j) := by
    intro n
    induction n with
    | zero =>
      intro j hj
      refine Res.base _ (by simp [seqF, hj]) ?_
      intro i h1 h2
      simp only [seqF] at h2
      omega
    | succ n ih =>
      intro j hj
      by_cases hn : n = 0
      · refine Res.base _ (by simp [seqF, hj, hn]) ?_
        intro i h1 h2
        simp only [seqF] at h2
        omega
      · have hp : n < h + 1 := by have := j.isLt; omega
        refine Res.step _ (c, ⟨n, hp⟩) ?_ (ih ⟨n, hp⟩ rfl) rfl ?_ ?_ ?_
        · simp only [seqF, mem_filter, mem_univ, true_and]
          exact hτ c ⟨n, hp⟩ j (by simp only; omega) (by simp only; omega)
        · simp only [seqF]; omega
        · simp only [seqF]; omega
        · intro i h1 h2
          simp only [seqF] at h1 h2
          omega

/-- **The sequential schedule resolves every text-ordered chain** at one evaluation per
statement. -/
theorem seq_resolves_all (m h : ℕ) (τ : Fin m × Fin (h + 1) → ℕ)
    (hτ : ∀ (c : Fin m) (j j' : Fin (h + 1)), j.val < j'.val → τ (c, j) < τ (c, j')) :
    ∀ x, Res (seqF m h τ) 1 x :=
  (seq_resolves_all_iff m h τ).2 fun c j j' _ hjj' => hτ c j j' (by omega)

/-- **An oblivious single-shot schedule is serial.**  Fix the stages and the reads of `n` text
positions BEFORE the dependency structure is known, one evaluation per position.  If the
forward resolves every task whose links point backward in the text, it has `n` stages.
The wavefront escapes this bound only because its stages are the dependency depths. -/
theorem oblivious_single_shot_serial {n : ℕ} (lvl : Fin n → ℕ) (reads : Fin n → Finset (Fin n))
    (hlt : ∀ e, ∀ e' ∈ reads e, lvl e' < lvl e)
    (hsolve : ∀ pos : Fin n → Fin n × ℕ, Function.Injective pos →
      (∀ a b, (pos a).1 = (pos b).1 → (pos a).2 < (pos b).2 → a < b) →
      ∀ e, Res (⟨pos, lvl, reads, fun _ => true, hlt⟩ : Forward (Fin n) (Fin n × ℕ)) 1 e) :
    n ≤ (⟨fun e => (e, 0), lvl, reads, fun _ => true, hlt⟩ :
      Forward (Fin n) (Fin n × ℕ)).serialDepth := by
  have hmono : ∀ a b : Fin n, a < b → lvl a < lvl b := by
    intro a b hab
    let pos : Fin n → Fin n × ℕ := fun p => if p = a then (a, 1) else if p = b then (a, 2) else (p, 0)
    have hpa : pos a = (a, 1) := by simp [pos]
    have hpb : pos b = (a, 2) := by simp [pos, hab.ne']
    have hpo : ∀ p, p ≠ a → p ≠ b → pos p = (p, 0) := fun p h1 h2 => by simp [pos, h1, h2]
    have hinj : Function.Injective pos := by
      intro p q hpq
      by_cases hp1 : p = a
      · by_cases hq1 : q = a
        · rw [hp1, hq1]
        · by_cases hq2 : q = b
          · rw [hp1, hq2, hpa, hpb] at hpq
            simp at hpq
          · rw [hp1, hpa, hpo q hq1 hq2] at hpq
            simp at hpq
      · by_cases hp2 : p = b
        · by_cases hq1 : q = a
          · rw [hp2, hq1, hpa, hpb] at hpq
            simp at hpq
          · by_cases hq2 : q = b
            · rw [hp2, hq2]
            · rw [hp2, hpb, hpo q hq1 hq2] at hpq
              simp at hpq
        · rw [hpo p hp1 hp2] at hpq
          by_cases hq1 : q = a
          · rw [hq1, hpa] at hpq
            simp at hpq
          · by_cases hq2 : q = b
            · rw [hq2, hpb] at hpq
              simp at hpq
            · rw [hpo q hq1 hq2] at hpq
              exact (Prod.mk.inj hpq).1
    have hord : ∀ p q, (pos p).1 = (pos q).1 → (pos p).2 < (pos q).2 → p < q := by
      intro p q h1 h2
      by_cases hq1 : q = a
      · by_cases hp1 : p = a
        · rw [hp1, hq1] at h2
          exact absurd h2 (lt_irrefl _)
        · by_cases hp2 : p = b
          · rw [hp2, hq1, hpa, hpb] at h2
            simp at h2
          · rw [hq1, hpa, hpo p hp1 hp2] at h1
            exact absurd h1 hp1
      · by_cases hq2 : q = b
        · by_cases hp1 : p = a
          · rw [hp1, hq2]
            exact hab
          · by_cases hp2 : p = b
            · rw [hp2, hq2] at h2
              exact absurd h2 (lt_irrefl _)
            · rw [hq2, hpb, hpo p hp1 hp2] at h1
              exact absurd h1 hp1
        · rw [hpo q hq1 hq2] at h2
          simp at h2
    have hres := hsolve pos hinj hord b
    obtain ⟨e', he', hl⟩ := res_single_shot_pred
      (⟨pos, lvl, reads, fun _ => true, hlt⟩ : Forward (Fin n) (Fin n × ℕ)) hinj hres
      (by show 2 ≤ (pos b).2; rw [hpb])
    have he'' : pos e' = pos a := by
      have h3 : pos e' = ((pos b).1, (pos b).2 - 1) := he'
      rw [hpb] at h3
      rw [hpa]
      exact h3
    have h4 : lvl e' < lvl b := hl
    rw [hinj he''] at h4
    exact h4
  have hinj : Function.Injective lvl := by
    intro a b hab
    rcases lt_trichotomy a b with h | h | h
    · exact absurd hab (hmono a b h).ne
    · exact h
    · exact absurd hab (hmono b a h).ne'
  have := (⟨fun e => (e, 0), lvl, reads, fun _ => true, hlt⟩ :
    Forward (Fin n) (Fin n × ℕ)).card_le_serialDepth_of_injective hinj
  simpa using this

/-! ## Question 6: a link that points forward in the text -/

/-- **A forward link is not resolvable in place.**  Take any forward, with any number of
evaluations, whose reads are causal in the text order `τ`.  If the predecessor of statement
`(c, j + 1)` comes LATER in the text, no event at `(c, j + 1)` is ever resolved (reach 1,
`j ≥ 1`).  The depth of that link cannot be amortised by arrival order: it must be paid at a
later position, after the question, by a reader that walks. -/
theorem forward_link_unresolvable {E C : Type} (F : Forward E (C × ℕ)) (τ : C × ℕ → ℕ)
    (hcausal : ∀ e, ∀ e' ∈ F.reads e, τ (F.pos e') ≤ τ (F.pos e)) (c : C) (j : ℕ) (hj : 1 ≤ j)
    (hfwd : τ (c, j + 1) < τ (c, j)) {e : E} (hres : Res F 1 e) : F.pos e ≠ (c, j + 1) := by
  induction hres with
  | base e hd _ =>
    intro hp
    rw [hp] at hd
    simp only at hd
    omega
  | step e e' hr _ hc hle hle' _ ih =>
    intro hp
    rw [hp] at hc hle hle'
    simp only at hc hle hle'
    by_cases hsame : (F.pos e').2 = j + 1
    · exact ih (Prod.ext hc hsame)
    · have hpe' : F.pos e' = (c, j) := Prod.ext hc (by simp only; omega)
      have := hcausal e e' hr
      rw [hpe', hp] at this
      omega

end TulExploration.Energy.Amortise

open TulExploration.Energy.Amortise in
#print axioms Forward.span_le_iterate
open TulExploration.Energy.Amortise in
#print axioms Forward.depth_ge_additive
open TulExploration.Energy.Amortise in
#print axioms Forward.depth_ge_doubling
open TulExploration.Energy.Amortise in
#print axioms Forward.relay_depth_lower
open TulExploration.Energy.Amortise in
#print axioms Forward.flops_ge_card
open TulExploration.Energy.Amortise in
#print axioms Forward.detach_res
open TulExploration.Energy.Amortise in
#print axioms stock_solves_iff
open TulExploration.Energy.Amortise in
#print axioms shallow_fails
open TulExploration.Energy.Amortise in
#print axioms twoStage_gradFlops
open TulExploration.Energy.Amortise in
#print axioms twoStage_solves_iff
open TulExploration.Energy.Amortise in
#print axioms frontier_resolves_all
open TulExploration.Energy.Amortise in
#print axioms frontier_depth_optimal
open TulExploration.Energy.Amortise in
#print axioms frontier_flops_optimal
open TulExploration.Energy.Amortise in
#print axioms stock_not_flops_optimal
open TulExploration.Energy.Amortise in
#print axioms seq_serialDepth_ge
open TulExploration.Energy.Amortise in
#print axioms seq_resolves_all_iff
open TulExploration.Energy.Amortise in
#print axioms seq_resolves_all
open TulExploration.Energy.Amortise in
#print axioms oblivious_single_shot_serial
open TulExploration.Energy.Amortise in
#print axioms forward_link_unresolvable
