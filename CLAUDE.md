# CLAUDE.md — MORPH

For the December Parcae TUL experiments see [the December 15 comparison](docs/tul-wave-2026-12-15.md).
The strict readers and alternate schedules are experimental. Keep the original cyclic control.
See [the selection controls](docs/tul-focus-2026-12-16.md) before reusing a previous thought's locations.
Before shortening a loop or sharing its cache, read [Zhu et al. on what later tokens use](docs/references/paper-notes/do-loops-count-as-reasoning-steps-2612.md).

> **Name arms by what they do.** In docs, notes, filings and messages, call an experiment arm
> by a 1–4 word description ("ungraded fan", "factor fan"), never by a letter or code (A, B,
> a2, nowta). Config names belong only in code and commands.

## Overview

**MORPH** — Orchestrates Recursive Pruned Hierarchies

Production model combining: Parcae-style looped transformer, MORTAR structured sparsity,
CCA+CSA+HCA attention, Cayley HyperConnection residual (n=4 streams), GLA retention branch,
hybrid embeddings, STE ternary shadow weights. PyTorch-first; a JAX/Flax model mirror
exists under `morph/jax/` but lags the PyTorch path (see gotcha below).

> **Naming gotcha:** the residual attributes on `MORPHBlock` are called `mrr_attn` /
> `mrr_mlp` for checkpoint compatibility, but they hold `HyperConnectionResidual`
> (Cayley n=4) modules — there is no `MultiRateResidual` class in the PyTorch tree.
> The JAX mirror (`morph/jax/model/`) still implements the old MRR residual and has
> not been ported to HC-Cayley; do not assume PT/JAX parity.

> **Ternary scale rule (2026-09-09): `training.ternary_scale_mode: norm_match`** — symmetric codes,
> scale `‖W‖_F/√nnz` per tensor, ONE rule shared by the dense STE, the carved MORTAR path and the
> deploy packer (`morph/model/ternary_rule.py`). The absmean rule (`symmetric`) starved the looped
> core (MLP branch out/in 0.2, K1−K6 0.033 vs 0.9 / 0.185 under norm_match). `ttq` / `dual` are
> training-only: the carve and the packer refuse them. Decision note:
> [`2026-09-09-ternary-core-is-a-weak-per-pass-map.md`](.agents/notes/implemented/architecture/2026-09-09-ternary-core-is-a-weak-per-pass-map.md).
>
> **Source of truth for the training recipe is `morph/configs/base.yaml`** (heavily
> commented). Current schedule: 1000-step linear LR ramp then flat 1e-4 (min_lr==lr), taylor saliency,
> prune_start=3000 / prune_interval=167 (density hits 0.25 by ~step 27050) →
> carve at compact_step=29000 → whole-body ReMoE at route_start=30000, all inside a
> 100k-step run with TST superposition for the first 30k steps. Do not restate these
> numbers elsewhere — read the YAML.

## 🚨 STRANGE DIVERGENCE? READ [lab/divergence/DIVERGENCE-README.md](lab/divergence/DIVERGENCE-README.md) FIRST

**Slot-loop spike train after the ramp (2026-09-04): the gain constraint is ON in `base.yaml`
(`model.slot_gain_lambda` 100 @ 0.9, `slot_cot_clip` 4.0). Break glass:
[lab/divergence/BREAK-GLASS-IN-CASE-OF-DIVERGENCE-THE-SLOT-LOOP-GAIN-CONSTRAINT.md](lab/divergence/BREAK-GLASS-IN-CASE-OF-DIVERGENCE-THE-SLOT-LOOP-GAIN-CONSTRAINT.md).
It acts only inside `_tul_core`; a model without a slot loop prints `[slot-levers] ... INERT`.**

Two campaigns (2026-08 slot-loop takeover, 2026-09 paid-axis detonation) already refuted
spectral caps, `core_gain_clip`, ternary-γ EMA and freeze, GLA-as-stabilizer, and dense
warmup. The README has the 60-second triage, the measured abort rule (`preclip/total >
1e4` at any step ≥ 200: 17/17 detonations caught by step 775, 0 false positives in 44
healthy runs), the open levers in priority order, and every instrument that already
exists. Do not re-derive any of it. **The cure is measured (2026-09-03): a 1000-step LR
ramp, now `training.warmup: 1000` in `base.yaml`, 0 detonations in 9 of 9 draws. Do not
override it to 0 on the ternary+AdEMAMix recipe. Second hold, shipped 2026-09-07: the terminal fixed-point term `model.core_fixed_point_lambda 1.0` (0 of 6 warmup-0 detonations vs 4 of 7 controls; free at 5k under the ramp). It runs in `_core_region` (plain model + paid TUL loop) AND, since 7ff72a0 (2026-09-07), in `_tul_core` (the slot loop, per-slot last iteration); every slot-loop arm carries it. Measured on the slot loop (E13/E14, 2026-09-07): free on the healthy arms, and NO hold against the two slot-loop failure modes it was not built for — the first-iteration SCALE growth under a passing hinge (a fixed depth, or MTP heads at weight 1.0: `loop/core_gain_t0` 1.5 → 170 while the term reads 0.01–0.04) and the single-sample gain spike at typical gain 1 (E14). Both are scale-blind terms; the instrument for the scale mode is `loop/core_gain_t0` (leads the tripwire by ~500 steps). Note: [`2026-09-07-fixed-point-objective-as-the-loop-stability-term.md`](.agents/notes/implemented/architecture/2026-09-07-fixed-point-objective-as-the-loop-stability-term.md).**

## 🚨 TUNING THE LOOP'S MAP (gain hinge, floor, cap, contractivity)? READ [READ-BEFORE-TUNING-THE-LOOP-MAP-0.87-IS-THE-INJECTION-FLOOR.md](lab/theory/tul_exploration/READ-BEFORE-TUNING-THE-LOOP-MAP-0.87-IS-THE-INJECTION-FLOOR.md) FIRST

**The slot map's 0.87 is the `DiagonalInjection` floor, not a choice the loss made (2026-09-24,
measured).** A pass whose blocks do not respond still has typical gain
`sqrt((704 + sum A^2) / 1024)` = 0.865 at the decay's init `A = 0.447`, and `A` has not moved
from its init in any model read. The slot map sits 0.005–0.018 above that floor; the plain loop
that earns depth sits 0.05–0.10 above it. So the slot core's BLOCKS are quiet, and any gain
lever is met most cheaply through `A`. Read `injection.log_A` and report "floor + blocks' part"
before you tune the map. Tested 2026-09-25: moving the floor moves the map (0.87 is a
default); the Lean causal account is refuted on its source-once link; and depth use appeared
with the map barely moved (fixed-point term off: coda K1−K6 0.0123, eval map 0.884), while a
gain floor that lifted the TRAINING gain to 0.955 earned nothing. The hinge's logged gain is
bf16 and reads high on a moving map: use `core_map_fd.py` fp32.

## ⭐ Core mental model — MORPH is a NESTED dynamical system (read before optimizing)

The looped core makes MORPH **two** dynamical systems, not one: the **outer** (optimization,
`θ_{t+1}=θ_t−η·u_t` — what every optimizer models) and the **inner** (the forward itself,
`h_{k+1}=f_θ(h_k)` over T loop iterations — exists only because of the loop). The optimizer sees only
`∇_θ L`, which integrates over the inner trajectory and discards its structure → it is **blind to the
inner map's contractivity `ρ(J_core)`**. Consequence: the loss landscape **inherits the bifurcation
structure of `f_θ`** — a `ρ=1` manifold separates a smooth contractive region from an expansive region,
and the cliff's steepness grows like `ρ^T` (razor-sharp at depth ~6). This is the working explanation for
the β1=0 AdEMAMix detonations (Task #276): **clamping the realized magnitude (`core_gain_clip`) masks the
symptom but not the disease — the disease is `ρ(J_core)` crossing 1, which the optimizer can't see and a
magnitude clamp doesn't touch.** Implication for *any* fix here (and for looped/recursive/weight-shared
nets generally): target **contractivity** (`ρ≤1`: spectral/Lipschitz control, direction-preserving carrier
renorm), not symptom-clamping — that also preserves the β1=0 memory win + α·m_slow gains.
**Full writeup + evidence chain + the decisive `ρ(J_core)` probe:**
[`.agents/notes/implemented/architecture/2026-06-19-iterative-map-dynamics.md`](.agents/notes/implemented/architecture/2026-06-19-iterative-map-dynamics.md).
**The 2026-08 campaign settled the cure: the l2cap recipe (full BPTT + hard σ≤1.5
post-step projection, `morph/configs/tul_l2.yaml`) is the ONE recipe whose loop earns
depth (0.233 nats), and the identity-escape law says why every alternative failed —**
[`.agents/notes/implemented/architecture/2026-08-30-l2cap-winning-recipe.md`](.agents/notes/implemented/architecture/2026-08-30-l2cap-winning-recipe.md).

> **2026-08-24 correction, measured.** "Target contractivity" is right about WHERE to look
> and wrong about WHAT to bound. `ρ(J_core)` is now measurable
> ([`morph/training/core_jacobian.py`](morph/training/core_jacobian.py), procedure in
> [docs/cookbook/measuring-the-core-map.md](docs/cookbook/measuring-the-core-map.md)), and on
> the TUL takeover it says the map's per-block gain moves +2.5 % while its blocks' amplifying
> directions ALIGN x2.9 and the backward cotangent collapses from 13 effective slot positions
> to 2.5. Four interventions that bound the core weights’ spectrum — including a hard
> projection that pinned `σ_max` at 1.50 for a whole run — all failed, and two made it worse
> than doing nothing. A uniform rescale leaves every singular vector and every ratio
> `σ_1/σ_2` untouched, so it cannot slow an alignment. Read
> [lab/experiments/failures/2026-08-24-tul-takeover-cure.md](lab/experiments/failures/2026-08-24-tul-takeover-cure.md)
> before reaching for a spectral cap in this tree. What DID hold is upstream of the map: the
> 50 slot states of a row sit at effective rank 1.7–4.8 in 1024 dimensions because a slot's
> input is one shared `E_slot` plus a bag-mean, and the loop's effect on that rank flips sign
> at the onset. `tul.per_slot_embed` (removed from the tree 2026-09-03 with the slot path) was the best lever found and NOT a cure:
> it holds one seed of two, doubles the time to failure (step 1150 -> 2225) and reaches 0.78
> and 0.46 nats better val CE on the two seeds.

## ⭐ FAN RECIPE (Wolfe, 2026-10-11): ungraded fan + set-reader span decoder

`morph/configs/nowta_pointer_fast_spdcells.yaml`: 4 independent cells per slot (no router, no reset), the coda
reads all 4, pointer head, and the training-only span decoder cross-attends to the 4 cells as a set
(`tul.spandec_reads_cells`). 5k, 480 rows, seed 1, 3 runs: CE@6 3.8952, K1-K6 +0.0054, cell cos -0.28, 26.9k tok/s wall
(229 ms/step; the 29.2k in older filings is the pre-2026-10-12 HOST rate, about 1.5x high on GPU-bound steps) on master. Start new loop and speed work from it; it supersedes LXTUL as the loop base (DITTO on the fan is untested).
Caveats (one seed; no 1-cell inference; cached decode refuses the fan) and the full arm table:
[`2026-10-11-ungraded-fan-set-reader.md`](.agents/notes/implemented/architecture/2026-10-11-ungraded-fan-set-reader.md).
Speed base (2026-10-12): `nowta_pointer_fast_spdcells_speed.yaml` = the recipe + packed decoder, head on loss rows,
compiled loop glue: 213.5 ms/step wall (+7.1 %), K1-K6 held, CE@6 +0.003 on one run (`lab/experiments/failures/2026-10-12-fan-speed-package.md`).
**Speed base (2026-10-13): `nowta_pointer_fast_spdcells_speed_bf16c_cellp3.yaml`** = the bf16c config below + a per-batch
Poisson(3.5) cell count in [1, 4] (`tul.cell_count`): CE@6 +0.0002, K1-K6 95.5 %, 0.921x step wall, and it runs at 2 cells for
+0.0002 / 1 cell for +0.005 (`lab/experiments/successes/2026-10-13-fan-variable-cell-count-v1.md`). Bench speed levers on
the bf16c parent (M fixed at 4) with `model.slot_gain_pass_force=3`. Since 2026-10-13 the parent also runs G1 (`model.split_wgrad_triton`, Triton GEMMs in the split op): pinned bench 164.2 ms
at M = 4 (`lab/experiments/successes/2026-10-13-g1-triton-gemm-5k.md`). Also since 2026-10-13: K1 (`model.kv_flat_kernels`, -3.9 ms) and F1 (`model.gemm_epilogue_fusion`, -1.45 ms), both on under Wolfe's paired reading for rounding-only changes (the 95 % K1-K6 rule is tighter than seed noise; `lab/experiments/failures/2026-10-13-k1-5k.md`, `...-f1-epilogue-5k.md`). PDL (P0) is rejected and removed: it passed both byte gates and blew up training (`lab/experiments/failures/2026-10-13-k1-p0-5k.md`).
Its parent (2026-10-12): `nowta_pointer_fast_spdcells_speed_bf16c.yaml` = the above + the HC carrier stored in bf16
(`model.hc_carrier_bf16`): 198.9 ms/step wall (1.15x the locked recipe). Since 2026-10-12 evening it also runs S1 + S2
(`model.slot_gain_stream`, `model.split_wgrad`, exact): 177.2 vs 199.3 ms on the same bench (1.124x); eval has ~0.34 GiB free, so desktop GPU load can OOM it. Since 2026-10-13 it also runs S5 (`model.block_custom_ops`, one compiled graph per block; masks redrawn, 5k 2 seeds CE@6 -0.0047, K1-K6 102 %): 167.85 vs 171.70 ms (1.0229), `lab/experiments/successes/2026-10-13-s5-custom-ops-5k.md`. Free at 5k against matched fp32 controls (2 seeds
each: CE@6 +0.0005, K1-K6 105 %): `lab/experiments/successes/2026-10-12-bf16-carrier-matched-controls.md`. READ THAT FILE before
judging any 5k speed check: K1-K6 spreads 0.0023 between two seeds (44 % of its mean), so one run cannot test the 5 % rule. Fresh 5k draws of the speed recipe read CE@6
3.903-3.908 (5 runs); the earlier seed-1 3.895-3.900 family is NOT the typical value (`lab/experiments/successes/2026-10-12-eval-regime-check.md`). FP8 forward is
rejected (it costs the loop 55 % of K1-K6): `lab/experiments/failures/2026-10-12-fan-speed-lever-split.md`.

## Previous winner (Wolfe, 2026-10-07): LXTUL + pointer + DITTO

`morph/configs/lxtul_pointer.yaml` (5k: `lxtul.yaml` + `tul.pointer_heads: 4`, the output-only copy head)
then the 1000-step `lxtul_pointer_ditto.yaml` phase (DITTO repetition rows). CE 3.9280 at 5k, 0.150 ahead
of plain (plain has no pointer; a plain + pointer ruler is owed), K1-K6 +0.0155, head-off check clean;
DITTO halves sampled repetition (0.307 -> 0.140) at +0.071 val. 11.8k tok/s vs Parcae's 23.5k.
Decision record: [`2026-10-07-lxtul-pointer-ditto-winner.md`](.agents/notes/implemented/architecture/2026-10-07-lxtul-pointer-ditto-winner.md).

### LXTUL base (locked 2026-10-04): `morph/configs/lxtul.yaml`

Strict slot loop + 4-cell fan (the coda reads only the final winner cell per slot) + fixed-point 0.1 + latent-selected loop
(router-followed, rank-only latent head) + per-pass cell RMSNorm (`tul.slot_cell_pass_norm: rms`).
K1-K6 +0.0215 / +0.0172 (two seeds, 5k), +0.0236 at 10k, directional; 12.4k tok/s. Open
problems: CE (gap to plain 10k +0.356) and decode speed (cached decode refuses the fan).
Start new loop work from it. Decision record:
[`2026-10-04-lxtul-primary-candidate.md`](.agents/notes/implemented/architecture/2026-10-04-lxtul-primary-candidate.md).

> **REMIND WOLFE (until this note leaves `proposed/`): variable cell count.** His idea,
> 2026-10-05: Poisson-sample LXTUL's cell count at train and test whether it generalizes,
> e.g. "can I train at 4 and inference at 128 fine? a variable cell count at inference
> would be huge." Under the latent-selected loop the cell count is the search breadth per
> pass, so this would be a test-time compute knob. Raise it whenever cell count, the fan
> or test-time compute comes up and this has not already been discussed in the session.
> Note: [`2026-10-05-lxtul-variable-cell-count.md`](.agents/notes/proposed/architecture/2026-10-05-lxtul-variable-cell-count.md).
> **v1 measured 2026-10-13** (fan, cells keep their trained roles, M <= 4 at train): a FLOP lever (0.921x) and a
> downward knob (M = 1 for +0.005), but NO arm gains above M = 4 (cyclic or fresh cells: +0.05 to +0.14). The "train at 4,
> infer at 128" question is still open and needs v2 (exchangeable cells, pooled coda read; design note
> [`2026-10-12-fan-variable-cell-count-design.md`](.agents/notes/proposed/architecture/2026-10-12-fan-variable-cell-count-design.md)). Keep raising it.
>
> CE work list (status kept there): [`2026-10-04-lxtul-ce-test-queue.md`](.agents/notes/proposed/architecture/2026-10-04-lxtul-ce-test-queue.md).

## 🚨 WHAT TUL IS: variable-length decoding from a latent thought (Wolfe, restated 2026-11-25. DO NOT FORGET THIS AGAIN)

The idea that started TUL: **a latent thought decodes a variable number of tokens, and ZERO is a valid count.** Zero
means "emit nothing, carry the thought forward and think again". Wolfe's main hope for it is **less compute**. Loop
depth, span length and halting are ONE decision in this design: how many tokens does this thought emit. Every TUL
arm is a step toward this, so check each new design against the four parts before you build:

1. **A thought.** A state that moves forward by a recurrence. Measured 2026-11-25: the shifted loop solves
   16+ hop chains at the decode cost of a flat model that stops at 3. Its SWEEPS do that work (16 hops at eval depth
   4, like stock-loop passes with one state per token); a carry of one vector per span lost it (chance past 6 hops).
2. **A mouth.** Something CHEAP that turns a thought into tokens. The compute saving lives here and only here: tokens
   inside a span must not run the expensive part (core once per thought, prelude + coda once per token).
3. **A count.** How many tokens this thought emits. Zero = a silent hop = one more pass of the thought.
4. **A teacher for the count.** A training signal that says when a count was right. Unsolved. Text gives no label for
   a silent hop, and a hop must earn more loss than it costs.

See the [trained eight-token comparison](docs/tul-unpack-2026-12-16.md) for the measured price of holding
a thought, correcting it once or refreshing it fully. The [matched mixed follow-up](docs/tul-running-budget-2026-12-17.md#does-an-eight-token-decoder-lose-long-hop-reasoning)
retained edited 16-hop reasoning with every four-token record active. Keep this control for future changes
to the decoder and the cyclic sequence. Learning the total count remains open.

The [timing and depth studies](docs/tul-policy-2026-12-16.md) separate changing the decoder condition
from resetting the mouth and publishing a new history entry. Keep the four-token record layout fixed for
these comparisons. The controller decides from the observed prefix only.

See the [two-stage token hierarchy](docs/tul-hierarchy-2026-12-17.md) for the later experiment
where the first decision forms records and the second selects the subsequence for cyclic work.
Keep the decoder history until a full revision in the next variable-boundary test. Compare against
the trained midpoint. Check realized work by quarter, including any decisions the quota forced.

For the [running budget](docs/tul-running-budget-2026-12-17.md), inspect raw scores and the
derivative through the clamp. Measure work across prefill and generation as well as the generated
suffix. End settlement can shift work into the prompt.

For [decoder revision](docs/tul-revision-value-2026-12-17.md), compare the value of changing the
condition now with the value of the public write to later readers. Keep future tokens out of the
decision. WhiteMatter's convergence criterion measures prefill and the TUL core also carries state.

For the [TUL storage wave](docs/tul-storage-wave-2026-12-17.md), use descriptive arm names and compare full-exposure models. The auxiliary store preserves the cyclic cache. Only Economical TUL reduces its record count in this wave.

For the [readout policy](docs/tul-readout-policy-2026-12-17.md), report the calibration source
and actual refresh rate. Charge the decision and keep the cyclic writes in the cost total.
Compare live decisions with replay on identical generated tokens.

Rules of engagement: Wolfe's old implementation is lost and "probably poison", so this is engineered from the start,
no shortcuts, and thought through before any build ("don't go off half-cocked"). An arm that moves the carry but
still runs every token through the core (the 2026-11-25 span carry) tests part 1 only and saves nothing. Design note,
with the cost table and the open decisions:
[`2026-11-25-tul-variable-length-decode-from-a-thought.md`](.agents/notes/proposed/architecture/2026-11-25-tul-variable-length-decode-from-a-thought.md).

## ⭐ TUL — Thought Unpack Loop — TWO FORWARDS, ONE TREE (paid loop shipped 2026-09-03; slot loop back with its constraint 2026-09-04)

> **Before any TUL redesign, read [docs/tul-design-history.md](docs/tul-design-history.md)** (2026-10-14: every variant to date, MORPH and Parcae). **Before any loop-contribution work, read [docs/tul-loop-contribution-history.md](docs/tul-loop-contribution-history.md)** (2026-09-23): every TUL attempt to make the loop contribute, 2026-08-16 to LXTUL-GK, with each number's source, the 48 retractions, and the docs that still state a retracted number. Positives ledger: [docs/9-26-TUL-run-history-IMPORTANT.md](docs/9-26-TUL-run-history-IMPORTANT.md).

Status: the **paid loop** is the shipped forward and is ON in `base.yaml`
(`tul.tokens_through_core: true`; `tul.activate_at: ${training.tst_ratio}` — TUL switches
on when the TST phase ends): tokens and slots are ONE sequence and the ordinary per-sample
Poisson-depth core runs over ALL of it (`.agents/notes/rejected/architecture/2026-09-02-tul-paid-loop-recipe.md`). The **slot loop**
(`tul.tokens_through_core: false`: only the slot positions loop, in `_tul_core`, and
`W_prefix` writes each looped state into its `prefix_k` positions) was cut on 2026-09-03
(`d9e04e6` was the last commit that ran it) and came BACK on 2026-09-04 when branch
`tul/think-once` merged: it is the think-once design
(`.agents/notes/proposed/architecture/2026-09-03-tul-loop-contribution-drawing-board.md`),
it carries the slot-loop gain constraint (`model.slot_gain_lambda`, the break-glass doc
above), and every slot-loop config reaches it through `tul_short.yaml`
(`tokens_through_core: false` there; `tul_a1.yaml`, the gist/TG/DB arms and the think-once
panel `tul_to_*.yaml` all compose it). The two paths share the boundary rule, the packer,
`_tul_front`, `_back_region` and `_tul_group_losses`; they differ ONLY in the core stage.
A paid-loop model on this tree gives a bit-identical loss, logits and parameter set to the
pre-merge master (`3a94963`) on the A2 step-5000 checkpoint
(`lab/divergence/paid_loop_gate.py`, run 2026-09-04). Decision records:
[`2026-09-03-ship-the-paid-loop-cut-the-arms.md`](.agents/notes/implemented/architecture/2026-09-03-ship-the-paid-loop-cut-the-arms.md)
(with its 2026-09-04 amendment) and
[`2026-09-04-slot-loop-gain-constraint.md`](.agents/notes/implemented/architecture/2026-09-04-slot-loop-gain-constraint.md).

Why the paid loop and not the slot loop: on the slot-only arms the loop was a free ride
(K1−K6 ≤ 0.011 nats however long it ran); paying the loop on every position is the ONE
arm whose loop earns depth (0.168 nats at 5k, 0.100 at 20k —
`lab/experiments/successes/2026-09-02-*`, `failures/2026-09-02-warmup-20k-pair.md`).
The measured caveat, not to be hidden: at 20k on seq 1024 the paid arm sits 0.022 nats
BEHIND the plain model on 480 identical rows at 1.33x the wall clock; its matched-step
deficit closed 0.132 → 0.012 from 5k to 20k. Wolfe's 2026-09-03 call: ship it as the
recipe — the wall-clock gap is optimization work, not architecture. The `base.yaml`
conjunction (TUL × TST × prune/carve/route × seq 4096 × batch 4) is UNMEASURED beyond a
startup smoke.

Short mental model:

- ONE shared sequence of token positions and **slot positions** (one slot after each span;
  boundary rule `.;!?` + newline + dashes, NO comma; a `.`+`\n` run is ONE boundary;
  min span 4; cap 32; `prefix_k` = 2 positions per slot). Slot input (`slot_seed:
  boundary`) = `E_slot + W_sent · embed(t_last)`, `t_last` the span's LAST token;
  `bag_mean` (spec §3.2, `E_slot` + span mean) is the kept control.
- Prelude, the per-sample Poisson-depth core (`_core_region` — the SAME code the plain
  path runs) and the coda all run on every position. Nothing is gathered, projected or
  scattered. `W_prefix` exists only where something writes through it — the slot loop
  and the FM planner (`cfg.fm`, `n_core: 0`) — never on a paid-loop model
  (`TULSlots(with_prefix=...)`).
- Loss: ONE weighted CE. `emit_weight: 0.0` (the slot's own emit label carries no loss),
  `plast_weight: 1.0` (the boundary token keeps its ordinary label); the `slot_id` logit
  is masked; pad slots are −100. Token-state dropout 0.15 on the coda input (Bowman).
- `slot_layout` is a per-forward ARGUMENT like `bag_size`; `None` ⇒ bit-identical to the
  plain model (invariants §6b). Generation reads a span's first token from the boundary
  TOKEN position (`emit_source="token"`, the only trained head under `emit_weight: 0`).
- Configs: `base.yaml` (production: seq 4096, TST on, prune/carve/route on, batch 4,
  warmup 1000, retention off, `bptt_depth: 8` = full BPTT, spectral cap 0);
  `tul_a2.yaml` (the 5090 panel: seq 1024, batch 6, 20k steps, TUL from step 0,
  TST/prune/route off); `notul.yaml` (the same with `activate_at: never` — the matched
  control); `tul_smoke.yaml` (12-step small smoke); `tul_fm1.yaml` (FM planner arc,
  `tokens_through_core: false` — a planner with the paid loop RAISES at build).
  Slot loop: `tul_short.yaml` is the root (`tokens_through_core: false`), `tul_a1.yaml`
  the classic arm, `tul_to_mnext.yaml` the think-once M-next arm, `tul_to_mnext_y2.yaml`
  the constrained one that reached 5000 steps with zero spikes.
- The detonation (`preclip/total > 1e4` at step ≥ 200) and its cure, the 1000-step LR
  ramp: `lab/divergence/DIVERGENCE-README.md`. The old slot-loop takeover campaign:
  `lab/divergence/takeover-campaign.md` (historical: the slot loop under `warmup: 0`).
  The slot loop's LIVE failure is the spike train at full BPTT under ternary — the map's
  gain drifts 0.87 → 1.00 and spikes at the crossing; the constraint holds it at 0.89
  (`lab/experiments/successes/2026-09-04-tul-forward-levers.md`).
- NEVER decode a span from one vector + offset with no token path (Huginn 2026-08-16
  collapse; MegaByte T7; Bowman T2; Hourglass T6). Never regress onto the slot state
  (LCM, CoCoMix, BT §4.2).
- Pre-2026-09-03 paid-loop checkpoints carry `tul.W_prefix`; the loaders drop that ONE
  key, loudly, for a model whose `TULSlots` has no `W_prefix` (the paid loop —
  `morph/training/train.py::drop_retired_tul_keys`, `tests/test_checkpoint_compat.py`).
  A slot-loop or FM model keeps it. Every other homeless key still raises.

**Where the code is**:

| File | What |
| --- | --- |
| `morph/model/tul_layout.py` | The ONE causal boundary rule (`BoundaryRule.cut`, a resumable state machine used by the loader AND the generator), the fixed-shape row packer (`pack_tul_row` / `pack_tul_batch`), `SlotLayout`. |
| `morph/model/tul.py` | `TULConfig` (`tokens_through_core` picks the path; the paid loop reads `prefix_k`, `slot_id`, `token_state_dropout`, `emit_weight`, `plast_weight`, `slot_seed`; the slot loop reads the rest — depth, mux, gate, TG, DB, think-once knobs), `TULSlots` (`E_slot`, `E_mask`, `W_sent`; `W_prefix` iff `with_prefix`), `TULGate`, `bag_mean`, `boundary_token_index`, gather/scatter, token-state dropout. |
| `morph/model/transformer.py` | `_tul_front` → {`_core_region` (paid) \| `_tul_core` + `prefix_project` (slot loop)} → `_back_region` → `_tul_group_losses`, wired in `_forward_tul`. `_slot_gain_penalty` and the cotangent hooks are the constraint (slot loop only). `_tul_fm_core` / `tul_forward_ablated` are FM-planner only. `slot_layout` is a forward ARGUMENT; `None` is the untouched baseline. |
| `morph/training/tul_setup.py` | Resolves the `tul:` Hydra block once → ids, rule, configs, wandb manifest. Unknown `tul.*` keys RAISE (`KNOWN_TUL_KEYS`). |
| `morph/model/tul_spandec.py` | `tul.spandec` — the span-decoder target: a teacher-forced causal decoder of the WHOLE next span from the slot's exit state, replacing the MUX's order-free bag. Training-only; `_ternary_exclude` on every leaf. `tul.slot_chain` (`TULSlotChain` in `tul.py`) is its sibling arm. |
| `morph/model/tul_code.py`, `morph/model/tul_vq.py` | LCTUL (`tul.code`): E, the flow thinker, the sampler; **LCTUL-D** (`tul.code_discrete`, spec §16, 2026-09-16): the code is N symbols from a cosine codebook, the thinker a masked denoiser, the sampler k unmasking rounds. Why: the flow thinker is context-blind (the past is 1 % of its loss) and Euler depth is provably flat on it (`lab/theory/lctul_euler_depth/`). Tests `tests/test_tul_code.py`, `tests/test_tul_code_d.py`. **The code TARGET** (`tul.code_target`, spec §17, 2026-09-17): the ordinary strict slot loop, its exit state projected (`TULCodeProj`) to the cells the coda reads and REGRESSED onto a frozen E's code of the next span (resume the VAE stage, E + coda frozen, thinker keys dropped loudly); per-pass cosine to the code is the depth instrument. Breaks the "never regress onto the slot state" rule on Wolfe's 2026-09-17 direction. The code-ONLY arms (`tul.code_target_skip_coda`: no coda at train, the loss is the code term alone; `code_target_loss: infonce` the discriminative twin; `train_only` cleared; spec §17.1) are the 2026-09-17 follow-up after arm A's cell read as a rank-16 conditional mean found in one pass. Tests `tests/test_tul_code_target.py`. **The GRADED target** (`tul.code_grade`, spec §17.2, 2026-09-17): the target is COMPUTED, not predicted — the loop's cells (detached) condition the frozen coda, which samples K continuations of the next span; a grader that never sees that span (the coda with the graded slot's own cell zeroed) ranks them; the loop is pushed toward E(best). Affordable only because the strict geometry makes a row's spans mutually invisible, so one forward decodes every span's candidate at once. Tests `tests/test_tul_code_grade.py`. **The frozen reference** (`tul.code_target_ref`, spec §17.1, 2026-09-17): E is frozen but its INPUT is not — it pools the LIVE prelude, so on an arm whose front trains the codes collapse (own cosine 0.61 → 0.99 by step 3000, oracle CE 13.1 nats). A frozen deep copy of the model, snapshotted after the weights load and NOT a registered submodule, computes every VAE-stage reading; the trainer refuses a trainable front without it. Tests `tests/test_tul_code_ref.py`. |
| `morph/inference/tul_generate.py` | Eager recompute-per-step generator (spec §6 v1 — no KV cache by design). |
| `morph/inference/tul_generate_cached.py`, `tul_generate_graphed.py` | KV-cached generators for the STRICT slot-loop model (`code_enum_k` rollouts, per-span Bayes read): same tokens as `generate_tul`, each position computed once (span-local prelude/coda caches, per-(pass, layer) loop caches, permanent coda cell caches). `_graphed` holds fixed-capacity buffers and replays one CUDA graph per token and per slot. Anything else they do not reproduce RAISES (`_check_supported`). Tests `tests/test_tul_generate_cached.py`; note `.agents/notes/implemented/feature/2026-09-26-tul-kv-cached-generation.md`. |
| `tests/test_tul_forward.py`, `test_slot_seed.py`, `test_tul_layout.py`, `test_checkpoint_compat.py`, `test_tul_setup_keys.py`; `test_slot_gain_reg.py`, `test_slot_cot_clip.py`, `test_onset_capture.py` (the constraint) | The contracts, one test per invariant row. |

Two v1 deviations from the spec text, both recorded in `.agents/specs/tul-spec.md` and §6b: run
collapse is CAUSAL (boundary after the FIRST token of a run — the spec's "after the
LAST" needs a lookahead the generator cannot have), and the packer pads a row's last
≤ `prefix_k` positions rather than dropping a boundary.

## Documentation map (where to put / find writing)

Do not dump new markdown at repo root or into `Ai-notes/`. That path is gitignored private scratch.

| Kind of work | Where it goes |
|---|---|
| This file | Model/runtime brief and gotchas. Recipe **numbers** stay in `morph/configs/base.yaml`. |
| Standing orders | [AGENTS.md](AGENTS.md) |
| Specs, invariants, paper notes, figures, ablation table | `docs/` — **do not restructure** that tree; add a file or a section, or link. Start at [docs/MANIFEST.md](docs/MANIFEST.md). |
| Why we chose X, what we gave up | `.agents/notes/{proposed\|implemented\|rejected\|archived}/{class}/yyyy-mm-dd-slug.md` — read [.agents/notes/README.md](.agents/notes/README.md) before writing one |
| Hot-path subtree brief | [morph/model/CLAUDE.md](morph/model/CLAUDE.md) |
| Spikes, Experimental runs | `lab/` |
| wandb, Hydra `outputs/`, throwaway scripts | `ignore/` (private) |

After adding or moving Agent Notes, run `python scripts/verify_template.py`.



## Architecture

Loop hierarchy:
1. **Inner**: Parcae core loop — local **3 prelude + 6 core × T + 3 coda** (cloud target 4:8:4,
   d=2048). T = per-sequence Poisson depth (mean 6, max 8), truncated BPTT depth 4, gradient
   checkpointed. d_model=768, d_ff=2048, seq 4096 locally.
2. **Outer**: TUL

Attention: CCA channel compression → CSA sparse global + HCA dense compressed (alternating layers),
with XSA, Residual Attention, CoPE Clipped RoPE, QK-Norm baked in.

Embeddings: Hybrid (euclidean + Lorentz hyperbolic, `lorentz_fraction=0.25`) + hash-bigram
(`bigram_hash_vocab=49152`). Loss is plain cross-entropy (fused/chunked when
`model.use_kernels=true`).

## Design Principles

- **No runtime feature flags.** Features are baked in at init. No `if use_feature:` in forward pass.
  **torch.compile sees a clean graph with no branching.**
- **PyTorch-first.** The JAX/Flax mirror (`morph/jax/`) and the PT↔JAX converter
  (`morph/interop/checkpoint.py`) exist but lag the PyTorch model; verify parity through bit exactness before relying on them.
- **Hydra configs.** All hyperparams in YAML (`morph/configs/`). Every run reproducible from its wandb config.
- **Custom kernels.** Triton (GPU), SM120 tuned for 5090. (`morph/kernels/pallas/` is currently empty.)

## Commands

### ⚠ ALWAYS export this before any GPU run

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

**Not optional on the 5090.** Without it the TUL path OOMs on the FIRST backward with
8.17 GB reserved-but-unallocated (`docs/ablation-ledger.md`). With it, the TUL arms still
sit at **~26.2 GB resident** on a 31.4 GB card that a 3-monitor desktop already uses ~6 GB
of — roughly 1 GB of slack. That is how the 2026-08-21 gate bake-off died at step 1050
with 157 MiB free. Measured 2026-08-22: the training step only ALLOCATES 22.2–23.6 GB;
the remaining 2.7–4.0 GB is caching-allocator slack driven by the looped core's varying
active-set sizes (1…14 distinct shapes). Neither a bf16 carrier (−1.42 GB allocated) nor
an `empty_cache()` after the compile warmup moves the resident figure — both were tried
and measured. Every script under `ignore/perf/` exports it; a bare `python -m
morph.training.train` does NOT, so export it in your shell.

```bash
# Install
pip install -e .
pip install -e ".[dev]"

# Train (PyTorch, GPU) — Hydra entry point, defaults to morph/configs/base.yaml
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True    # see above — mandatory
python -m morph.training.train
python -m morph.training.train training.steps=50000 training.batch_size=4   # overrides
python -m morph.training.train --config-name pretrain_curriculum            # other configs

# Tests
pytest tests/

# Format
black morph/ --line-length 100
ruff check morph/
```

## Project Structure

```
.agents/notes/           # Public decision records (see AGENTS.md)
lab/                     # Spikes, Test various algorithms, optimizations, and changes on a branch and document FINAL results here. Implementation and intermediate results go in .agents/notes/
morph/
  model/
    transformer.py       # Core looped transformer (Parcae loop, DiagonalInjection; _SwiGLUMortar hosts the ReMoE router)
    attention.py         # CCA+CSA+HCA+XSA+ResAttn+CoPE (one module, no flags)
    embeddings.py        # Hybrid (eucl+Lorentz) + bigram
    hyper_connections.py # HyperConnectionResidual (Cayley n=4, fused kernel)
    mhc.py               # MORPHBlock wiring + ChannelInject (mrr_* attrs = HC modules, legacy names)
    gla.py               # GLA retention branch
    sparsity.py          # MortarLinear (dense pre-carve → MORTAR 128×128 BCSR post-carve)
    routing.py           # TileRouter — whole-body ReMoE over the d_ff hidden-neuron bank
    ternary_qat.py       # ternary forward-STE QAT
    embed_quant.py       # int8/int6 embedding QAT
    attn_proj_quant.py   # attention-projection QAT (opt-in)
    fp8_scope.py         # FP8 scoping (off by default)
    fused_ce.py          # chunked/fused cross-entropy host
    kv_quant.py          # inference KV cache quantization
    layers/              # CMSBlockLinear (block-sparse scoring), topology scorer, norms
  kernels/
    triton/              # GPU kernels (fused attention, HC, GLA, decode, router, CE)
    l2_persist.py        # L2 cache persistence helper
  sparse/stk/            # vendored BCSR sparse execution backend
  training/
    train.py             # Single Hydra entry point
    optimizer.py         # AdamW + STE ternary shadow weights
    ademamix_b1zero.py   # β1=0 AdEMAMix optimizer (+ fused kernel)
    spectral_penalty.py  # core-map spectral-norm penalty
    data.py              # OpenWebText + StarCoder2 tokenizer
    curriculum_data.py / curriculum.py  # context-length curriculum loader + schedule
    sft.py / sft_data.py # SFT fine-tuning
    pruning.py           # CMS schedule (dense → prune → carve → route); density helper logs skips
  inference/             # generation engine, KV cache, deploy quant
  posttrain/             # deploy artifacts, masks, validation
  jax/                   # JAX/Flax model mirror (lags PT: still MRR residual; kernels/ empty)
  interop/
    checkpoint.py        # PT ↔ JAX converter (name-driven)
  configs/               # Hydra YAML (base, cloud, pretrain_curriculum[_smoke], scale30b, sft)
tests/
docs/
```

## Critical Patterns

### MORTAR Sparsity Schedule
Format readout (CMS prune + MORTAR BCSR): [docs/mortar-bcsr.md](docs/mortar-bcsr.md).
Dense → prune (prune_step_blocks, 128×128-aligned) → carve() to MORTAR BCSR at
compact_step → ReMoE route at route_start. MORTAR is the ONLY sparse backend
(there is no sparse_backend knob). Saliency is scored at tile_size=16; pruning and
execution blocks are 128×128.
accumulate_scores() MUST be called between loss.backward() and optimizer.zero_grad().
**GOTCHA: if `prune_start` is disabled (e.g. 9999999), no pruning happens and carve()
then runs on a still-dense model → K/C=1.0. Always confirm `[prune] density=…` actually
fell before trusting a "0.25 sparse" claim.** The `base.yaml` cadence (prune_start=3000,
prune_interval=167) reaches target_density 0.25 by ~step 27050, before carve at
compact_step=29000 and routing at route_start=30000.

### torch.compile
mode="default" (NOT reduce-overhead — CUDA graphs cause eval OOM).
No fullgraph=True (the looped core uses gradient checkpointing, use_reentrant=False).
torch._functorch.config.donated_buffer = False (import the submodule explicitly first).

### Project Cleanliness
Do not litter scripts around the directory. Temporary scripts, Hydra
`outputs/`, and local `wandb/` live under `ignore/`, which is a **private** git repo
(`morph-scratch`) and is gitignored by the public tree. Root paths `Ai-notes`,
`ai-notes`, `Incomplete`, `outputs`, and `wandb` are leftover symlinks into `ignore/`.
**New decision notes go in `.agents/notes/` (public).** Do not write new markdown
to `Ai-notes/`. Do not commit weights, `*.m2g`, `*.optlog`, or perf traces
into the private repo either — see `ignore/.gitignore`.
