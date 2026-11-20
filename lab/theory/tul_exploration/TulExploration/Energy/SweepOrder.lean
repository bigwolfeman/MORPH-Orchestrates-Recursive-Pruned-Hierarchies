/-
Copyright (c) 2026 MORPH contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: MORPH theory agent (Ada)
-/
import Mathlib

/-!
# Sweep order on dependency chains

## Model (the relay account of FORMAL.md, Proposition 1 item 6, made exact)

* Nodes are `0, 1, 2, ..`.  Node `0` is the SOURCE: it holds the chain label from the start.
  Node `j ≥ 1` is chain statement `j` (statement 1 is the head statement).  An `h`-statement
  chain is solved when node `h` is resolved.  (`h` = hop count of the CHAIN task: the tail
  statement must hold the head's label.)
* Node `j ≥ 1` becomes resolved by ONE read of a resolved node `j - 1`.  Nothing else resolves
  it.  A read is allowed only if the link into `j` is readable: `ok j = true`.
* A MICRO-STEP has an active set `A`.  Every active node makes one read.  A PASS is `r`
  micro-steps, so one pass moves the label at most `r` links.  `r` is the measured rate
  (about 3 statements per pass for the stock loop).
* The text order is `π : ℕ → ℕ` (`π j` = text position of statement `j`), injective: one
  statement per sentence.
* Because a node resolves only from its predecessor, the resolved set is always a prefix
  `{0, .., R}` (`stepSet_pre`).  So the state is the FRONTIER `R : ℕ`, and one micro-step is
  `adv`: the frontier moves one link iff the next node is active and its link is readable.
* CAUSAL MASK: statement `j + 1` can read statement `j` only if `π j < π (j + 1)`
  (`maskOk`).  The link `0 → 1` is always readable (the head statement holds its own label).

## Main results (all without `sorry`, axioms printed at the end)

1. `run_le_length`, `passes_lower_bound`: ANY schedule of micro-steps, any active sets, any
   mask: the frontier moves at most one link per micro-step, so `h` statements need
   `⌈h / r⌉` passes.  `sync_iff`: the synchronous sweep meets the bound exactly.
2. `seq_sweeps_iff`: text-order sequential schedule (Gauss-Seidel), budget `q = r * D ≥ 1`
   micro-steps per statement, readable links: `S` sweeps solve `h` statements iff
   `desc π h + 1 ≤ S`, where `desc π h` counts the links `j → j + 1`, `1 ≤ j < h`, that point
   against the text (`π (j + 1) < π j`).  `r` and `D` drop out (`visit_eq_adv`).
   `causal_never`: under the causal mask NO schedule of any length passes the first
   against-text link.  `causal_seq_iff`: so under the mask the sequential schedule solves the
   chain iff its statements are in head-first order, and then one sweep is enough.
   `sync_causal_never`: the same wall stops the synchronous sweep at every depth.
   `block_sweeps_iff`: the general `r`, `D` statement.  Several statements per block, a block
   turn is `q = r * D` synchronous micro-steps: sweeps needed = 1 + links to an earlier block
   + `⌈ℓ / q⌉ - 1` for each run of `ℓ` consecutive statements inside one block (`arr`).
   `arr_injective`: singleton blocks give `desc`.  `oneBlock_sweeps_iff`: one block gives
   `h ≤ q S`, the synchronous sweep.
3. `twoStage_fact_iff`, `twoStage_question_iff`, `twoStage_lt_sync`: the two-stage forward
   (`k`-pass cache, `m` live passes) is capped by the cache sweep: `r k` for a reader of the
   cache, `r k + 1` for the live statements, at every `m ≥ 1`.
   `rounds_cache`, `rounds_stall`, `rounds_slower_than_sync`: the cache of round `ρ + 1`
   reaches `r + ρ (r + 1)`; with one live pass the rounds do not move at all.
4. `strictMono_perm_unique`: exactly one of the `h!` orders of `h` statements is head-first.
   The prediction table is at the end of the file.
-/

namespace TulExploration.SweepOrder

/-! ## The set-level model and its frontier -/

/-- One micro-step on resolved SETS.  Node `i` stays resolved, or it is active, its link is
readable, and it reads a resolved predecessor in `view` (the states the schedule lets it
read: the current ones, or a cache). -/
def stepSet (ok A : ℕ → Bool) (view x : ℕ → Prop) : ℕ → Prop :=
  fun i => x i ∨ ∃ j, i = j + 1 ∧ ok i = true ∧ A i = true ∧ view j

/-- The prefix set `{0, .., R}`. -/
def pre (R : ℕ) : ℕ → Prop := fun i => i ≤ R

/-- One micro-step on the frontier. -/
def adv (ok A : ℕ → Bool) (R : ℕ) : ℕ := if ok (R + 1) && A (R + 1) then R + 1 else R

/-- The always-true predicate: no mask, or every node active. -/
def all : ℕ → Bool := fun _ => true

/-- **The frontier is the model.**  A micro-step that reads the current states maps the
prefix `{0..R}` to the prefix `{0..adv R}`. -/
theorem stepSet_pre (ok A : ℕ → Bool) (R : ℕ) :
    stepSet ok A (pre R) (pre R) = pre (adv ok A R) := by
  funext i
  apply propext
  unfold stepSet pre adv
  by_cases hc : (ok (R + 1) && A (R + 1)) = true
  · rw [if_pos hc]
    constructor
    · rintro (h | ⟨j, rfl, -, -, hj⟩) <;> omega
    · intro h
      by_cases hi : i ≤ R
      · exact Or.inl hi
      · have : i = R + 1 := by omega
        subst this
        simp only [Bool.and_eq_true] at hc
        exact Or.inr ⟨R, rfl, hc.1, hc.2, le_rfl⟩
  · rw [if_neg hc]
    constructor
    · rintro (h | ⟨j, rfl, h1, h2, hj⟩)
      · exact h
      · by_contra hlt
        have : j = R := by omega
        subst this
        exact hc (by simp [h1, h2])
    · exact Or.inl

/-- **A read of a cache.**  The live state is the prefix `{0..R}`, the readable cache is the
prefix `{0..C}`, every link up to `C + 1` is readable and every node active.  Then one
micro-step gives `{0..C+1}`: one link past the cache, whatever the live state was. -/
theorem stepSet_cache (ok A : ℕ → Bool) (C R : ℕ) (hR : R ≤ C + 1)
    (hok : ∀ i, 1 ≤ i → i ≤ C + 1 → ok i = true ∧ A i = true) :
    stepSet ok A (pre C) (pre R) = pre (C + 1) := by
  funext i
  apply propext
  unfold stepSet pre
  constructor
  · rintro (h | ⟨j, rfl, -, -, hj⟩) <;> omega
  · intro h
    rcases Nat.eq_zero_or_pos i with rfl | hi
    · exact Or.inl (Nat.zero_le _)
    · obtain ⟨j, rfl⟩ : ∃ j, i = j + 1 := ⟨i - 1, by omega⟩
      exact Or.inr ⟨j, rfl, (hok _ hi h).1, (hok _ hi h).2, by omega⟩

theorem le_adv (ok A : ℕ → Bool) (R : ℕ) : R ≤ adv ok A R := by
  unfold adv; split_ifs <;> omega

theorem adv_le (ok A : ℕ → Bool) (R : ℕ) : adv ok A R ≤ R + 1 := by
  unfold adv; split_ifs <;> omega

/-- A link that is not readable stops every micro-step. -/
theorem adv_blocked (ok A : ℕ → Bool) {b R : ℕ} (hb : ok (b + 1) = false) (hR : R ≤ b) :
    adv ok A R ≤ b := by
  unfold adv
  split_ifs with hc
  · by_contra hlt
    have : R = b := by omega
    subst this
    simp [hb] at hc
  · exact hR

/-! ## Item 1: any schedule, and the synchronous sweep -/

/-- A schedule is a list of active sets, one per micro-step.  This covers every forward that
reads current states: synchronous, sequential, block-sequential, any mix. -/
def run (ok : ℕ → Bool) (sched : List (ℕ → Bool)) (R : ℕ) : ℕ :=
  sched.foldl (fun R A => adv ok A R) R

/-- **One link per micro-step, at most, under any schedule.** -/
theorem run_le_length (ok : ℕ → Bool) (sched : List (ℕ → Bool)) (R : ℕ) :
    run ok sched R ≤ R + sched.length := by
  induction sched generalizing R with
  | nil => simp [run]
  | cons A t ih =>
    have h1 := ih (adv ok A R)
    have h2 := adv_le ok A R
    simp only [run, List.foldl_cons, List.length_cons] at h1 ⊢
    omega

/-- A link that is not readable stops every schedule, of any length. -/
theorem run_blocked (ok : ℕ → Bool) (sched : List (ℕ → Bool)) {b R : ℕ}
    (hb : ok (b + 1) = false) (hR : R ≤ b) : run ok sched R ≤ b := by
  induction sched generalizing R with
  | nil => simpa [run] using hR
  | cons A t ih => exact ih (adv_blocked ok A hb hR)

/-- **Lower bound, any schedule.**  A forward of `T` passes at `r` micro-steps per pass, with
any active sets and any mask, that resolves statement `h` has `⌈h / r⌉ ≤ T`. -/
theorem passes_lower_bound (ok : ℕ → Bool) (sched : List (ℕ → Bool)) (r T h : ℕ) (hr : 0 < r)
    (hlen : sched.length ≤ r * T) (hsolved : h ≤ run ok sched 0) : ⌈(h : ℚ) / r⌉₊ ≤ T := by
  have h1 := run_le_length ok sched 0
  have h2 : h ≤ r * T := by omega
  rw [Nat.ceil_le, div_le_iff₀ (by exact_mod_cast hr)]
  exact_mod_cast (by rw [Nat.mul_comm]; exact h2 : h ≤ T * r)

/-- One synchronous pass: `r` micro-steps with every node active. -/
def syncPass (ok : ℕ → Bool) (r : ℕ) (R : ℕ) : ℕ := (adv ok all)^[r] R

/-- `T` synchronous passes. -/
def sync (ok : ℕ → Bool) (r T : ℕ) (R : ℕ) : ℕ := (syncPass ok r)^[T] R

theorem syncPass_all (r R : ℕ) : syncPass all r R = R + r := by
  induction r with
  | zero => rfl
  | succ n ih =>
    unfold syncPass at ih ⊢
    rw [Function.iterate_succ_apply', ih]
    simp [adv, all]
    omega

theorem sync_all (r T R : ℕ) : sync all r T R = R + r * T := by
  induction T with
  | zero => rfl
  | succ n ih =>
    unfold sync at ih ⊢
    rw [Function.iterate_succ_apply', ih, syncPass_all, Nat.mul_succ]
    omega

/-- **Item 1.  The synchronous sweep needs exactly `⌈h / r⌉` passes.**  With every link
readable, `T` synchronous passes resolve statement `h` iff `⌈h / r⌉ ≤ T`. -/
theorem sync_iff (r T h : ℕ) (hr : 0 < r) : h ≤ sync all r T 0 ↔ ⌈(h : ℚ) / r⌉₊ ≤ T := by
  rw [sync_all, Nat.ceil_le, div_le_iff₀ (by exact_mod_cast hr), Nat.zero_add]
  constructor
  · intro h2
    exact_mod_cast (by rw [Nat.mul_comm]; exact h2 : h ≤ T * r)
  · intro h2
    have : h ≤ T * r := by exact_mod_cast h2
    rw [Nat.mul_comm]; exact this

theorem syncPass_blocked (ok : ℕ → Bool) (r : ℕ) {b R : ℕ} (hb : ok (b + 1) = false)
    (hR : R ≤ b) : syncPass ok r R ≤ b := by
  induction r with
  | zero => exact hR
  | succ n ih =>
    unfold syncPass at ih ⊢
    rw [Function.iterate_succ_apply']
    exact adv_blocked ok all hb ih

theorem sync_blocked (ok : ℕ → Bool) (r T : ℕ) {b R : ℕ} (hb : ok (b + 1) = false)
    (hR : R ≤ b) : sync ok r T R ≤ b := by
  induction T with
  | zero => exact hR
  | succ n ih =>
    unfold sync at ih ⊢
    rw [Function.iterate_succ_apply']
    exact syncPass_blocked ok r hb ih

/-! ## Item 2: the sequential schedule in text order -/

/-- The active set at text position `p`: the statement placed there. -/
def act (π : ℕ → ℕ) (p : ℕ) : ℕ → Bool := fun i => decide (π i = p)

/-- The turn of text position `p`: `q` micro-steps (`q = r * D`: `D` passes of `r` reads)
while every other position is frozen at its newest state. -/
def visit (ok : ℕ → Bool) (π : ℕ → ℕ) (q p : ℕ) (R : ℕ) : ℕ := (adv ok (act π p))^[q] R

/-- The turns of text positions `0, .., P - 1`, in text order. -/
def sweepUpTo (ok : ℕ → Bool) (π : ℕ → ℕ) (q : ℕ) : ℕ → ℕ → ℕ
  | 0, R => R
  | P + 1, R => visit ok π q P (sweepUpTo ok π q P R)

/-- `S` sweeps over a text of `N` positions. -/
def seq (ok : ℕ → Bool) (π : ℕ → ℕ) (q N S : ℕ) (R : ℕ) : ℕ := (sweepUpTo ok π q N)^[S] R

/-- The number of links `j → j + 1` with `1 ≤ j < h` that point AGAINST the text: statement
`j + 1` stands before statement `j`.  (See `desc_eq_card`.) -/
def desc (π : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | 1 => 0
  | j + 2 => desc π (j + 1) + if π (j + 2) < π (j + 1) then 1 else 0

theorem desc_succ (π : ℕ → ℕ) (j : ℕ) (hj : 1 ≤ j) :
    desc π (j + 1) = desc π j + if π (j + 1) < π j then 1 else 0 := by
  cases j with
  | zero => omega
  | succ k => rfl

theorem desc_eq_card (π : ℕ → ℕ) (h : ℕ) :
    desc π h = ((Finset.Ico 1 h).filter (fun j => π (j + 1) < π j)).card := by
  induction h with
  | zero => rfl
  | succ n ih =>
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · rfl
    · rw [desc_succ π n hn, ih, Nat.Ico_succ_right_eq_insert_Ico hn, Finset.filter_insert]
      split_ifs with hd
      · rw [Finset.card_insert_of_notMem (by simp)]
      · rfl

theorem desc_eq_zero_iff (π : ℕ → ℕ) (h : ℕ) :
    desc π h = 0 ↔ ∀ j, 1 ≤ j → j < h → ¬ π (j + 1) < π j := by
  induction h with
  | zero => simp [desc]
  | succ n ih =>
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · exact ⟨fun _ j h1 h2 => by omega, fun _ => rfl⟩
    · rw [desc_succ π n hn]
      constructor
      · intro h0 j hj1 hjn
        by_cases hd : π (n + 1) < π n
        · rw [if_pos hd] at h0; omega
        · rw [if_neg hd] at h0
          rcases Nat.lt_succ_iff_lt_or_eq.1 hjn with hlt | rfl
          · exact ih.1 (by omega) j hj1 hlt
          · exact hd
      · intro hall
        have h1 := ih.2 (fun j hj1 hjn => hall j hj1 (by omega))
        have h2 := hall n hn (by omega)
        rw [if_neg h2, h1]

/-- A statement's turn does the same with any budget `q ≥ 1`: the other statements are
frozen, so the second read of a turn returns what the first one did. -/
theorem visit_eq_adv (ok : ℕ → Bool) (π : ℕ → ℕ) (hπ : Function.Injective π) (q p R : ℕ)
    (hq : 1 ≤ q) : visit ok π q p R = adv ok (act π p) R := by
  have hidem : ∀ R, adv ok (act π p) (adv ok (act π p) R) = adv ok (act π p) R := by
    intro R
    by_cases hc : (ok (R + 1) && act π p (R + 1)) = true
    · have h1 : adv ok (act π p) R = R + 1 := by unfold adv; rw [if_pos hc]
      rw [h1]
      unfold adv
      rw [if_neg]
      intro hc2
      simp only [Bool.and_eq_true, act, decide_eq_true_eq] at hc hc2
      have := hπ (hc.2.trans hc2.2.symm)
      omega
    · have h1 : adv ok (act π p) R = R := by unfold adv; rw [if_neg hc]
      rw [h1, h1]
  obtain ⟨n, rfl⟩ : ∃ n, q = n + 1 := ⟨q - 1, by omega⟩
  unfold visit
  induction n with
  | zero => rfl
  | succ n ih => rw [Function.iterate_succ_apply', ih (by omega), hidem]

/-- The invariant of the sweep: after `s` full sweeps and the turns of positions `< p`,
statement `j` is resolved iff it has fewer than `s` against-text links behind it, or exactly
`s` and its turn has passed. -/
def Inv (π : ℕ → ℕ) (n R s p : ℕ) : Prop :=
  ∀ j, 1 ≤ j → j ≤ n → (j ≤ R ↔ desc π j < s ∨ (desc π j = s ∧ π j < p))

theorem inv_adv {ok : ℕ → Bool} {π : ℕ → ℕ} {n R s p : ℕ} (hπ : Function.Injective π)
    (hok : ∀ j, 1 ≤ j → j ≤ n → ok j = true) (hI : Inv π n R s p) :
    Inv π n (adv ok (act π p) R) s (p + 1) := by
  intro j hj1 hjn
  have hIj := hI j hj1 hjn
  have hle := le_adv ok (act π p) R
  by_cases hc : π (R + 1) = p
  · by_cases hRn : R + 1 ≤ n
    · have hadv : adv ok (act π p) R = R + 1 := by
        simp [adv, act, hc, hok (R + 1) (by omega) hRn]
      rw [hadv]
      constructor
      · intro hjR
        by_cases hjR' : j ≤ R
        · rcases hIj.1 hjR' with h | ⟨h1, h2⟩
          · exact Or.inl h
          · exact Or.inr ⟨h1, by omega⟩
        · have hjeq : j = R + 1 := by omega
          subst hjeq
          rcases Nat.eq_zero_or_pos R with hR0 | hRpos
          · subst hR0
            have hd1 : desc π (0 + 1) = 0 := rfl
            rw [hd1]
            omega
          · have hIR := (hI R hRpos (by omega)).1 le_rfl
            rw [desc_succ π R hRpos]
            split_ifs with hd
            · rcases hIR with h | ⟨h1, h2⟩ <;> omega
            · rcases hIR with h | ⟨h1, h2⟩ <;> omega
      · intro hP
        by_cases hlt : desc π j < s ∨ (desc π j = s ∧ π j < p)
        · have := hIj.2 hlt; omega
        · have hjp : π j = p := by omega
          have : j = R + 1 := hπ (hjp.trans hc.symm)
          omega
    · constructor
      · intro _
        rcases hIj.1 (by omega) with h | ⟨h1, h2⟩
        · exact Or.inl h
        · exact Or.inr ⟨h1, by omega⟩
      · intro _; omega
  · have hadv : adv ok (act π p) R = R := by simp [adv, act, hc]
    rw [hadv]
    constructor
    · intro h
      rcases hIj.1 h with h | ⟨h1, h2⟩
      · exact Or.inl h
      · exact Or.inr ⟨h1, by omega⟩
    · intro hP
      by_cases hlt : desc π j < s ∨ (desc π j = s ∧ π j < p)
      · exact hIj.2 hlt
      · have hjp : π j = p ∧ desc π j = s := by omega
        have hne : j ≠ R + 1 := by rintro rfl; exact hc hjp.1
        rcases Nat.lt_or_ge j 2 with hj2 | hj2
        · omega
        · obtain ⟨k, rfl⟩ : ∃ k, j = k + 1 := ⟨j - 1, by omega⟩
          have hk1 : 1 ≤ k := by omega
          have hIk := hI k hk1 (by omega)
          have hds := desc_succ π k hk1
          have hkR : k ≤ R := by
            apply hIk.2
            by_cases hd : π (k + 1) < π k
            · rw [if_pos hd] at hds; left; omega
            · rw [if_neg hd] at hds
              have hne' : π (k + 1) ≠ π k := fun he => by have := hπ he; omega
              right; omega
          omega

theorem inv_sweepUpTo {ok : ℕ → Bool} {π : ℕ → ℕ} {n R s q : ℕ} (hπ : Function.Injective π)
    (hq : 1 ≤ q) (hok : ∀ j, 1 ≤ j → j ≤ n → ok j = true) (hI : Inv π n R s 0) :
    ∀ P, Inv π n (sweepUpTo ok π q P R) s P
  | 0 => hI
  | P + 1 => by
    have := inv_adv hπ hok (inv_sweepUpTo hπ hq hok hI P)
    simpa [sweepUpTo, visit_eq_adv ok π hπ q P _ hq] using this

theorem inv_seq {ok : ℕ → Bool} {π : ℕ → ℕ} {n q N : ℕ} (hπ : Function.Injective π)
    (hq : 1 ≤ q) (hok : ∀ j, 1 ≤ j → j ≤ n → ok j = true)
    (hN : ∀ j, 1 ≤ j → j ≤ n → π j < N) : ∀ S, Inv π n (seq ok π q N S 0) S 0
  | 0 => by
    intro j hj1 _
    simp [seq]
    omega
  | S + 1 => by
    have h1 := inv_sweepUpTo hπ hq hok (inv_seq hπ hq hok hN S) N
    intro j hj1 hjn
    have h2 := h1 j hj1 hjn
    have h3 := hN j hj1 hjn
    unfold seq at h2 ⊢
    rw [Function.iterate_succ_apply']
    rw [h2]
    omega

/-- **Item 2.  Sweeps needed by the sequential schedule = 1 + against-text links.**
Text order `π` (injective), statements `1..h` inside the text, their links readable, budget
`q ≥ 1` micro-steps per statement per sweep.  Then `S` sweeps in text order resolve statement
`h` iff `desc π h + 1 ≤ S`.  The budget `q = r * D` is not in the answer. -/
theorem seq_sweeps_iff (ok : ℕ → Bool) (π : ℕ → ℕ) (q N S h : ℕ) (hπ : Function.Injective π)
    (hq : 1 ≤ q) (hh : 1 ≤ h) (hok : ∀ j, 1 ≤ j → j ≤ h → ok j = true)
    (hN : ∀ j, 1 ≤ j → j ≤ h → π j < N) :
    h ≤ seq ok π q N S 0 ↔ desc π h + 1 ≤ S := by
  have := inv_seq hπ hq hok hN S h hh le_rfl
  rw [this]
  omega

/-- Item 2 with no mask (a read may go to any text position). -/
theorem seq_sweeps_iff_nomask (π : ℕ → ℕ) (q N S h : ℕ) (hπ : Function.Injective π)
    (hq : 1 ≤ q) (hh : 1 ≤ h) (hN : ∀ j, 1 ≤ j → j ≤ h → π j < N) :
    h ≤ seq all π q N S 0 ↔ desc π h + 1 ≤ S :=
  seq_sweeps_iff all π q N S h hπ hq hh (fun _ _ _ => rfl) hN

/-- The causal mask.  Statement `i` reads statement `i - 1` only if that one stands earlier in
the text.  The head statement (`i = 1`) holds its own label: its link is always readable. -/
def maskOk (π : ℕ → ℕ) : ℕ → Bool := fun i => decide (i ≤ 1 ∨ π (i - 1) < π i)

theorem seq_blocked (ok : ℕ → Bool) (π : ℕ → ℕ) (q N S : ℕ) {b R : ℕ}
    (hb : ok (b + 1) = false) (hR : R ≤ b) : seq ok π q N S R ≤ b := by
  have hvisit : ∀ p R, R ≤ b → visit ok π q p R ≤ b := by
    intro p R hR
    unfold visit
    induction q with
    | zero => exact hR
    | succ n ih => rw [Function.iterate_succ_apply']; exact adv_blocked ok _ hb ih
  have hsweep : ∀ P R, R ≤ b → sweepUpTo ok π q P R ≤ b := by
    intro P
    induction P with
    | zero => exact fun R hR => hR
    | succ P ih => exact fun R hR => hvisit P _ (ih R hR)
  unfold seq
  induction S with
  | zero => exact hR
  | succ n ih => rw [Function.iterate_succ_apply']; exact hsweep N _ ih

/-- A chain with an against-text link below `h` has a mask-blocked link below `h`. -/
theorem exists_blocked (π : ℕ → ℕ) (h : ℕ) (hd : desc π h ≠ 0) :
    ∃ b, b < h ∧ maskOk π (b + 1) = false := by
  rw [Ne, desc_eq_zero_iff] at hd
  push Not at hd
  obtain ⟨j, hj1, hjh, hlt⟩ := hd
  refine ⟨j, hjh, ?_⟩
  simp only [maskOk, decide_eq_false_iff_not, Nat.add_sub_cancel]
  omega

/-- **A link that points against the text is never resolved under the causal mask.**  For ANY
schedule of micro-steps, of any length: if one of the links `1 → 2, .., (h-1) → h` points
against the text, statement `h` is not resolved. -/
theorem causal_never (π : ℕ → ℕ) (sched : List (ℕ → Bool)) (h : ℕ) (hd : desc π h ≠ 0) :
    run (maskOk π) sched 0 < h := by
  obtain ⟨b, hbh, hb⟩ := exists_blocked π h hd
  exact lt_of_le_of_lt (run_blocked _ sched hb (Nat.zero_le _)) hbh

/-- The synchronous sweep under the causal mask stops at the same wall, at every depth. -/
theorem sync_causal_never (π : ℕ → ℕ) (r T h : ℕ) (hd : desc π h ≠ 0) :
    sync (maskOk π) r T 0 < h := by
  obtain ⟨b, hbh, hb⟩ := exists_blocked π h hd
  exact lt_of_le_of_lt (sync_blocked _ r T hb (Nat.zero_le _)) hbh

/-- **Item 2 under the causal mask.**  The sequential schedule with any budget `q ≥ 1` and any
number `S ≥ 1` of sweeps resolves statement `h` iff NO link below `h` points against the
text: the chain's statements stand in head-first order.  Then one sweep is enough, and more
sweeps or a larger budget never help. -/
theorem causal_seq_iff (π : ℕ → ℕ) (q N S h : ℕ) (hπ : Function.Injective π) (hq : 1 ≤ q)
    (hS : 1 ≤ S) (hh : 1 ≤ h) (hN : ∀ j, 1 ≤ j → j ≤ h → π j < N) :
    h ≤ seq (maskOk π) π q N S 0 ↔ desc π h = 0 := by
  constructor
  · intro hsolved
    by_contra hd
    obtain ⟨b, hbh, hb⟩ := exists_blocked π h hd
    have := seq_blocked (maskOk π) π q N S hb (Nat.zero_le b)
    omega
  · intro hd
    have hall := (desc_eq_zero_iff π h).1 hd
    have hok : ∀ j, 1 ≤ j → j ≤ h → maskOk π j = true := by
      intro j hj1 hjh
      simp only [maskOk, decide_eq_true_eq]
      rcases Nat.lt_or_ge j 2 with hj2 | hj2
      · left; omega
      · right
        have h1 := hall (j - 1) (by omega) (by omega)
        have h2 : j - 1 + 1 = j := by omega
        rw [h2] at h1
        have hne : π j ≠ π (j - 1) := fun he => by have := hπ he; omega
        omega
    rw [seq_sweeps_iff (maskOk π) π q N S h hπ hq hh hok hN, hd]
    omega

/-! ## Item 2, general budget: the block-sequential schedule

Now several statements may share a BLOCK (`β j` = the block of statement `j`; `β` need not be
injective).  A block's turn is `q = r * D` synchronous micro-steps inside the block, with
every other block frozen.  `seq ok β q N S` is this schedule (the definitions above never
used injectivity).  Singleton blocks are the sequential schedule; one block is the
synchronous sweep.  Here `r` and `D` matter. -/

/-- The arrival slot of statement `j`: `(sweeps used before it, micro-step inside its block's
turn)`.  Statement `j + 1` takes the first micro-step after statement `j`'s at which its block
is active: the next micro-step of the same turn (same block, turn not used up), the same
sweep (a later block), or the next sweep (an earlier block, or the turn is used up). -/
def arr (β : ℕ → ℕ) (q : ℕ) : ℕ → ℕ × ℕ
  | 0 => (0, 1)
  | 1 => (0, 1)
  | j + 2 =>
    if β (j + 2) = β (j + 1) then
      (if (arr β q (j + 1)).2 < q then ((arr β q (j + 1)).1, (arr β q (j + 1)).2 + 1)
        else ((arr β q (j + 1)).1 + 1, 1))
    else if β (j + 1) < β (j + 2) then ((arr β q (j + 1)).1, 1)
    else ((arr β q (j + 1)).1 + 1, 1)

theorem arr_cases (β : ℕ → ℕ) (q j : ℕ) (hj : 1 ≤ j) :
    (β (j + 1) = β j ∧ (arr β q j).2 < q ∧ (arr β q (j + 1)).1 = (arr β q j).1 ∧
        (arr β q (j + 1)).2 = (arr β q j).2 + 1) ∨
    (β (j + 1) = β j ∧ q ≤ (arr β q j).2 ∧ (arr β q (j + 1)).1 = (arr β q j).1 + 1 ∧
        (arr β q (j + 1)).2 = 1) ∨
    (β j < β (j + 1) ∧ (arr β q (j + 1)).1 = (arr β q j).1 ∧ (arr β q (j + 1)).2 = 1) ∨
    (β (j + 1) < β j ∧ (arr β q (j + 1)).1 = (arr β q j).1 + 1 ∧ (arr β q (j + 1)).2 = 1) := by
  cases j with
  | zero => omega
  | succ k =>
    rw [arr]
    split_ifs with h1 h2 h3
    · left; exact ⟨h1, h2, rfl, rfl⟩
    · right; left; exact ⟨h1, by omega, rfl, rfl⟩
    · right; right; left; exact ⟨h3, rfl, rfl⟩
    · right; right; right
      refine ⟨?_, rfl, rfl⟩
      have e : k + 1 + 1 = k + 2 := rfl
      rw [e]; omega

theorem arr_cases2 (β : ℕ → ℕ) (q j : ℕ) :
    (β (j + 2) = β (j + 1) ∧ (arr β q (j + 1)).2 < q ∧
        (arr β q (j + 2)).1 = (arr β q (j + 1)).1 ∧
        (arr β q (j + 2)).2 = (arr β q (j + 1)).2 + 1) ∨
    (β (j + 2) = β (j + 1) ∧ q ≤ (arr β q (j + 1)).2 ∧
        (arr β q (j + 2)).1 = (arr β q (j + 1)).1 + 1 ∧ (arr β q (j + 2)).2 = 1) ∨
    (β (j + 1) < β (j + 2) ∧ (arr β q (j + 2)).1 = (arr β q (j + 1)).1 ∧
        (arr β q (j + 2)).2 = 1) ∨
    (β (j + 2) < β (j + 1) ∧ (arr β q (j + 2)).1 = (arr β q (j + 1)).1 + 1 ∧
        (arr β q (j + 2)).2 = 1) :=
  arr_cases β q (j + 1) (by omega)

theorem arr_snd_pos (β : ℕ → ℕ) (q : ℕ) : ∀ j, 1 ≤ (arr β q j).2
  | 0 => by simp [arr]
  | 1 => by simp [arr]
  | j + 2 => by
    have := arr_snd_pos β q (j + 1)
    rcases arr_cases2 β q j with h | h | h | h <;> omega

theorem arr_snd_le (β : ℕ → ℕ) (q : ℕ) (hq : 1 ≤ q) : ∀ j, (arr β q j).2 ≤ q
  | 0 => by simpa [arr] using hq
  | 1 => by simpa [arr] using hq
  | j + 2 => by
    have := arr_snd_le β q hq (j + 1)
    rcases arr_cases2 β q j with h | h | h | h <;> omega

/-- The invariant: after `s` sweeps, the turns of blocks `< p` and `u` micro-steps of block
`p`'s turn, statement `j` is resolved iff its arrival slot has passed. -/
def BInv (β : ℕ → ℕ) (q n R s p u : ℕ) : Prop :=
  ∀ j, 1 ≤ j → j ≤ n → (j ≤ R ↔ (arr β q j).1 < s ∨
    ((arr β q j).1 = s ∧ (β j < p ∨ (β j = p ∧ (arr β q j).2 ≤ u))))

theorem binv_adv {ok : ℕ → Bool} {β : ℕ → ℕ} {q n R s p u : ℕ} (hu : u < q)
    (hok : ∀ j, 1 ≤ j → j ≤ n → ok j = true) (hI : BInv β q n R s p u) :
    BInv β q n (adv ok (act β p) R) s p (u + 1) := by
  intro j hj1 hjn
  have hIj := hI j hj1 hjn
  have hle := le_adv ok (act β p) R
  have hup := adv_le ok (act β p) R
  constructor
  · intro hjR
    by_cases hjR' : j ≤ R
    · have := hIj.1 hjR'; omega
    · have hjeq : j = R + 1 := by omega
      have hfire : β (R + 1) = p := by
        by_contra hne
        have : adv ok (act β p) R = R := by simp [adv, act, hne]
        omega
      subst hjeq
      rcases Nat.eq_zero_or_pos R with hR0 | hRpos
      · subst hR0
        have e1 : (arr β q (0 + 1)).1 = 0 := rfl
        have e2 : (arr β q (0 + 1)).2 = 1 := rfl
        omega
      · have hIR := (hI R hRpos (by omega)).1 le_rfl
        rcases arr_cases β q R hRpos with h | h | h | h <;> omega
  · intro hP
    by_cases hlt : (arr β q j).1 < s ∨
        ((arr β q j).1 = s ∧ (β j < p ∨ (β j = p ∧ (arr β q j).2 ≤ u)))
    · have := hIj.2 hlt; omega
    · have hjp : (arr β q j).1 = s ∧ β j = p ∧ (arr β q j).2 = u + 1 := by omega
      have hjR1 : j ≤ R + 1 := by
        rcases Nat.lt_or_ge j 2 with hj2 | hj2
        · omega
        · obtain ⟨k, rfl⟩ : ∃ k, j = k + 1 := ⟨j - 1, by omega⟩
          have hk1 : 1 ≤ k := by omega
          have hIk := hI k hk1 (by omega)
          have hkR : k ≤ R := by
            apply hIk.2
            rcases arr_cases β q k hk1 with h | h | h | h <;> omega
          omega
      by_cases hjR : j ≤ R
      · omega
      · have hjeq : j = R + 1 := by omega
        subst hjeq
        have : adv ok (act β p) R = R + 1 := by simp [adv, act, hjp.2.1, hok _ hj1 hjn]
        omega

theorem binv_sweepUpTo {ok : ℕ → Bool} {β : ℕ → ℕ} {q n R s : ℕ} (hq : 1 ≤ q)
    (hok : ∀ j, 1 ≤ j → j ≤ n → ok j = true) (hI : BInv β q n R s 0 0) :
    ∀ P, BInv β q n (sweepUpTo ok β q P R) s P 0
  | 0 => hI
  | P + 1 => by
    have h0 := binv_sweepUpTo hq hok hI P
    have hturn : ∀ u, u ≤ q →
        BInv β q n ((adv ok (act β P))^[u] (sweepUpTo ok β q P R)) s P u := by
      intro u
      induction u with
      | zero => exact fun _ => h0
      | succ u ih =>
        intro hu
        rw [Function.iterate_succ_apply']
        exact binv_adv (by omega) hok (ih (by omega))
    have hq' := hturn q le_rfl
    intro j hj1 hjn
    have h1 := hq' j hj1 hjn
    have h2 := arr_snd_pos β q j
    have h3 := arr_snd_le β q hq j
    simp only [sweepUpTo, visit]
    rw [h1]
    omega

theorem binv_seq {ok : ℕ → Bool} {β : ℕ → ℕ} {n q N : ℕ} (hq : 1 ≤ q)
    (hok : ∀ j, 1 ≤ j → j ≤ n → ok j = true) (hN : ∀ j, 1 ≤ j → j ≤ n → β j < N) :
    ∀ S, BInv β q n (seq ok β q N S 0) S 0 0
  | 0 => by
    intro j hj1 _
    have := arr_snd_pos β q j
    simp [seq]
    omega
  | S + 1 => by
    have h1 := binv_sweepUpTo hq hok (binv_seq hq hok hN S) N
    intro j hj1 hjn
    have h2 := h1 j hj1 hjn
    have h3 := hN j hj1 hjn
    have h4 := arr_snd_pos β q j
    unfold seq at h2 ⊢
    rw [Function.iterate_succ_apply', h2]
    omega

/-- **Item 2, general `r` and `D`: the block-sequential schedule.**  Blocks `β` (any map),
budget `q = r * D ≥ 1` micro-steps per block turn, links `1..h` readable.  `S` sweeps resolve
statement `h` iff the first component of its arrival slot is below `S`.  By the recursion of
`arr`, sweeps needed = 1 + (links to an EARLIER block) + (for each maximal run of `ℓ`
consecutive statements inside one block, `⌈ℓ / q⌉ - 1`). -/
theorem block_sweeps_iff (ok : ℕ → Bool) (β : ℕ → ℕ) (q N S h : ℕ) (hq : 1 ≤ q) (hh : 1 ≤ h)
    (hok : ∀ j, 1 ≤ j → j ≤ h → ok j = true) (hN : ∀ j, 1 ≤ j → j ≤ h → β j < N) :
    h ≤ seq ok β q N S 0 ↔ (arr β q h).1 + 1 ≤ S := by
  have := binv_seq hq hok hN S h hh le_rfl
  have h4 := arr_snd_pos β q h
  rw [this]
  omega

/-- With one statement per block the arrival slot is `(desc, 1)`: `block_sweeps_iff` is
`seq_sweeps_iff`, and the budget is not in it. -/
theorem arr_injective (β : ℕ → ℕ) (q : ℕ) (hβ : Function.Injective β) :
    ∀ j, 1 ≤ j → (arr β q j).1 = desc β j
  | 0, h => by omega
  | 1, _ => rfl
  | j + 2, _ => by
    have ih := arr_injective β q hβ (j + 1) (by omega)
    have hne : β (j + 2) ≠ β (j + 1) := fun he => by have := hβ he; omega
    have hds : desc β (j + 2) = desc β (j + 1) + if β (j + 2) < β (j + 1) then 1 else 0 := rfl
    rcases arr_cases2 β q j with h | h | h | h
    · exact absurd h.1 hne
    · exact absurd h.1 hne
    · rw [if_neg (by omega)] at hds; omega
    · rw [if_pos h.1] at hds; omega

/-- With ONE block the arrival slots fill the turns in order: `q` statements per sweep. -/
theorem arr_oneBlock (c q : ℕ) (hq : 1 ≤ q) :
    ∀ j, 1 ≤ j → q * (arr (fun _ => c) q j).1 + (arr (fun _ => c) q j).2 = j
  | 0, h => by omega
  | 1, _ => by simp [arr]
  | j + 2, _ => by
    have ih := arr_oneBlock c q hq (j + 1) (by omega)
    have hle := arr_snd_le (fun _ => c) q hq (j + 1)
    rcases arr_cases2 (fun _ => c) q j with h | h | h | h
    · rw [h.2.2.1, h.2.2.2]; omega
    · rw [h.2.2.1, h.2.2.2, Nat.mul_succ]; omega
    · exact absurd h.1 (lt_irrefl _)
    · exact absurd h.1 (lt_irrefl _)

/-- **One block is the synchronous sweep.**  `S` turns of `q = r * D` micro-steps over a
single block resolve statement `h` iff `h ≤ q * S`: item 1 again, from the block theorem. -/
theorem oneBlock_sweeps_iff (c q N S h : ℕ) (hq : 1 ≤ q) (hh : 1 ≤ h) (hc : c < N) :
    h ≤ seq all (fun _ => c) q N S 0 ↔ h ≤ q * S := by
  rw [block_sweeps_iff all (fun _ => c) q N S h hq hh (fun _ _ _ => rfl) (fun _ _ _ => hc)]
  have h1 := arr_oneBlock c q hq h hh
  have h2 := arr_snd_pos (fun _ => c) q h
  have h3 := arr_snd_le (fun _ => c) q hq h
  constructor
  · intro hS
    have := Nat.mul_le_mul_left q hS
    rw [Nat.mul_succ] at this
    omega
  · intro hS
    by_contra hlt
    have : q * S ≤ q * (arr (fun _ => c) q h).1 := Nat.mul_le_mul_left q (by omega)
    omega

/-! ## Item 3: the two-stage forward and rounds

Every link is readable here (head-first text, so the mask allows every link). -/

/-- The live statements after `n` live micro-steps.  They start from the initial state `{0}`
and every read goes to the CACHE `{0..C}` (the finished states of the other sentences). -/
def liveSet (C n : ℕ) : ℕ → Prop := (stepSet all all (pre C))^[n] (pre 0)

/-- The frontier of the live statements. -/
def liveFront (C n : ℕ) : ℕ := if n = 0 then 0 else C + 1

/-- Live statements that read a cache with frontier `C` reach `C + 1` after the first
micro-step, and stay there. -/
theorem liveSet_eq (C n : ℕ) : liveSet C n = pre (liveFront C n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold liveSet at ih ⊢
    rw [Function.iterate_succ_apply', ih]
    have : liveFront C (n + 1) = C + 1 := by simp [liveFront]
    rw [this]
    apply stepSet_cache
    · unfold liveFront; split_ifs <;> omega
    · intro i _ _; exact ⟨rfl, rfl⟩

/-- **Two-stage cap, live statements.**  Cache = `k` synchronous passes; then `m ≥ 1` live
passes.  A live statement `h` is resolved iff `h ≤ r k + 1`.  `m` is not in the answer. -/
theorem twoStage_fact_iff (r k m h : ℕ) (hr : 0 < r) (hm : 1 ≤ m) :
    liveSet (sync all r k 0) (r * m) h ↔ h ≤ r * k + 1 := by
  rw [liveSet_eq, sync_all]
  have : r * m ≠ 0 := Nat.mul_ne_zero (by omega) (by omega)
  simp [liveFront, this, pre]

/-- **Two-stage cap, the reader of the cache.**  A later sentence (the question) reads the
cache only.  It finds statement `h` resolved iff `h ≤ r k`: exactly the `k`-pass sweep. -/
theorem twoStage_question_iff (r k h : ℕ) (hr : 0 < r) :
    pre (sync all r k 0) h ↔ ⌈(h : ℚ) / r⌉₊ ≤ k := sync_iff r k h hr

/-- The two-stage forward with `k + m` passes is strictly behind `k + m` synchronous passes,
for a rate `r ≥ 2`. -/
theorem twoStage_lt_sync (r k m : ℕ) (hr : 2 ≤ r) (hm : 1 ≤ m) :
    r * k + 1 < sync all r (k + m) 0 := by
  rw [sync_all, Nat.mul_add]
  nlinarith

/-- The cache frontier of round `ρ + 1`.  Round 1 reads a 1-pass sweep of the initial state.
The cache of the next round is one synchronous pass (the memory pass) applied to the state
that entered the LAST live pass of this round, that is the live state after `m - 1` passes. -/
def roundCache (r m : ℕ) : ℕ → ℕ
  | 0 => syncPass all r 0
  | ρ + 1 => syncPass all r (liveFront (roundCache r m ρ) (r * (m - 1)))

/-- **Rate of rounds.**  With `m ≥ 2` live passes a round adds `r + 1` links: `r` from the
memory pass and 1 from the live read.  Round `ρ + 1` has cache frontier `r + ρ (r + 1)`. -/
theorem rounds_cache (r m ρ : ℕ) (hr : 0 < r) (hm : 2 ≤ m) :
    roundCache r m ρ = r + ρ * (r + 1) := by
  induction ρ with
  | zero => simp [roundCache, syncPass_all]
  | succ n ih =>
    have : r * (m - 1) ≠ 0 := Nat.mul_ne_zero (by omega) (by omega)
    simp only [roundCache, syncPass_all, liveFront, this, if_false, ih]
    ring

/-- **Rounds with one live pass do not move.**  The state that enters the only live pass is
the initial state, so every round's cache is the 1-pass sweep. -/
theorem rounds_stall (r ρ : ℕ) : roundCache r 1 ρ = r := by
  cases ρ <;> simp [roundCache, syncPass_all, liveFront]

/-- **Rounds are a slower Jacobi iteration.**  `ρ + 1` rounds of 2 live passes cost
`2 (ρ + 1)` live passes.  For a rate `r ≥ 2` the synchronous sweep with the same number of
passes is ahead of the round's cache, at every round. -/
theorem rounds_slower_than_sync (r ρ : ℕ) (hr : 2 ≤ r) :
    roundCache r 2 ρ < sync all r (2 * (ρ + 1)) 0 := by
  rw [rounds_cache r 2 ρ (by omega) le_rfl, sync_all]
  nlinarith

/-! ## Item 4: how many orders are head-first -/

/-- Exactly one order of `h` statements has no against-text link: the head-first order.  So
under a uniform shuffle the chain is in head-first order with probability `1 / h!`. -/
theorem strictMono_perm_unique (h : ℕ) (σ : Equiv.Perm (Fin h)) (hσ : StrictMono σ) : σ = 1 := by
  ext i
  have h1 : hσ.orderIsoOfSurjective σ σ.surjective = OrderIso.refl (Fin h) :=
    Subsingleton.elim _ _
  have h2 := congrArg (fun e : Fin h ≃o Fin h => e i) h1
  simpa using congrArg Fin.val h2

end TulExploration.SweepOrder

open TulExploration.SweepOrder in
#print axioms stepSet_pre
open TulExploration.SweepOrder in
#print axioms passes_lower_bound
open TulExploration.SweepOrder in
#print axioms sync_iff
open TulExploration.SweepOrder in
#print axioms seq_sweeps_iff
open TulExploration.SweepOrder in
#print axioms seq_sweeps_iff_nomask
open TulExploration.SweepOrder in
#print axioms causal_never
open TulExploration.SweepOrder in
#print axioms sync_causal_never
open TulExploration.SweepOrder in
#print axioms causal_seq_iff
open TulExploration.SweepOrder in
#print axioms twoStage_fact_iff
open TulExploration.SweepOrder in
#print axioms twoStage_question_iff
open TulExploration.SweepOrder in
#print axioms twoStage_lt_sync
open TulExploration.SweepOrder in
#print axioms rounds_cache
open TulExploration.SweepOrder in
#print axioms rounds_stall
open TulExploration.SweepOrder in
#print axioms rounds_slower_than_sync
open TulExploration.SweepOrder in
#print axioms strictMono_perm_unique
open TulExploration.SweepOrder in
#print axioms block_sweeps_iff
open TulExploration.SweepOrder in
#print axioms arr_injective
open TulExploration.SweepOrder in
#print axioms oneBlock_sweeps_iff

/-!
## Prediction table (for eval)

Setting: trained loop with rate `r = 3`, sequential schedule in text order, budget `D = 2`
passes per sentence, ONE sweep (the eval's schedule), causal mask.  "Solved" = the tail
statement `h` holds the head's label, so a question that reads finished states can answer.

Assumptions.  Each one is a way the table can fail.
 A1. Relay only: a statement gets the label by reading its chain predecessor, and by nothing
     else.  The question position does not walk the chain itself.
 A2. Causal mask: a read goes to an earlier text position only (`maskOk`).
 A3. One chain statement per sentence (`π` injective), each sentence finished before the next.
 A4. One read of a finished predecessor is enough (budget `q = r D ≥ 1`, `visit_eq_adv`).
     The loop has the relay (stock loop `hops2-tokenloop-s1`, not the from-web finished loop).
 A5. The loop does not use a successor relay (tail label carried toward the head).  It never
     saw one: its training text is head-first.
 A6. No length ceiling.  The stock loop has one at 16 hops (16 at depth 16), outside the model.

Proved: `causal_seq_iff` (solved iff head-first), `causal_never` and `sync_causal_never` (no
schedule and no depth helps), `strictMono_perm_unique` (1 of `h!` orders is head-first).

| chain length h              | 3      | 4      | 6      | 8       | 12      | 16      |
|-----------------------------|--------|--------|--------|---------|---------|---------|
| (a) head-first: solved      | yes    | yes    | yes    | yes     | yes     | yes     |
| (b) reversed: solved        | no     | no     | no     | no      | no      | no      |
| (b) statements labelled     | 1      | 1      | 1      | 1       | 1       | 1       |
| (c) shuffled: P(solved)=1/h!| 0.1667 | 0.0417 | 0.0014 | 2.5e-5  | 2.1e-9  | 4.8e-14 |
| (c) E[statements labelled]  | 1.667  | 1.708  | 1.718  | 1.718   | 1.718   | 1.718   |

(c): the labelled prefix has length `≥ k` with probability `1 / k!`, so its mean is
`Σ_{k=1..h} 1/k!` (limit `e - 1`).  Accuracy on a bucket is P(solved) plus the chance rate of
the unsolved rows.  With the 0.625 line the solved hop count is 1 in rows (b) and (c).

Controls that the same theorems fix:
 * The stock synchronous forward on the same rows: (a) solved iff `⌈h / 3⌉ ≤ depth`
   (`sync_iff`: 3 / 6 / 9 / 12 / 18 statements at depth 1 / 2 / 3 / 4 / 6); (b) and (c) the same
   as the table at EVERY depth (`sync_causal_never`).
 * More budget or more sweeps change no cell (`causal_seq_iff` holds for all `q, S ≥ 1`).

What a miss means.  If (b) solves 3, 4 and 6 but not 8, 12, 16, A1 is false: the question walks
about `r D = 6` links over finished facts (walk bound of FORMAL.md Proposition 1 item 1; this
alternative is NOT formalised here).  If (b) solves everything, A5 is false.

If reads were not causal (bidirectional, each sweep reads the newest state of every
sentence), `seq_sweeps_iff_nomask` gives sweeps needed = 1 + against-text links: (a) 1,
(b) `h`, (c) 1 + an Eulerian number of descents, mean `(h + 1) / 2`;
P(solved in 2 sweeps) = `(2^h - h) / h!` = 0.833, 0.5, 0.081, 0.0062, 8.5e-6, 3.1e-9.

Two-stage forward and rounds at `r = 3` (head-first rows): a `k`-pass cache caps the question
at `3 k` statements (`twoStage_question_iff`) and the live statements at `3 k + 1`
(`twoStage_fact_iff`), for every number of live passes.  Round `ρ` of 2 live passes has cache
frontier `3 + 4 (ρ - 1)` (`rounds_cache`); rounds of 1 live pass stay at 3 (`rounds_stall`).
-/
