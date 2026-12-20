# MORPH Docs

Top-level navigation for project documentation.

## Architecture & Design

- [Forecast carry across a TUL reset](experiments/failures/2026-12-19-tul-persistent-forecast.md) measures first-target savings at fixed boundaries.
- [TUL at 12k with both routing controls](tul-window-2026-12-20.md) compares web and edited curves, live decode cost and repeated-token losses.
- [TUL and Flat14 at 4K](experiments/successes/2026-12-18-tul-4k-context.md) reports matched training, web loss and live generation on the 5090.
- [TUL tied table and routing encoders](experiments/successes/2026-12-20-tul-what-to-freeze.md) compares the four trainability settings on the same Encoder Correction path.
- [TUL local correction comparison at 15k](experiments/failures/2026-12-19-tul-local-corrections.md) compares a prediction error, a hidden state and the local encoder at identical boundaries.
- [TUL gate comparison at 15k](experiments/failures/2026-12-19-tul-bounded-gates.md) and [bf16 replay error](experiments/successes/2026-12-19-tul-bf16-replay.md) separate forecast usefulness from numerical agreement.
- [Paired TUL credit at 15k](experiments/failures/2026-12-19-tul-paired-credit.md) records the web gain, edited accuracy and boundary exchange.
- [TUL forecast training order](experiments/planned/2026-12-19-tul-forecast-training.md) and [causal smoke results](experiments/successes/2026-12-19-tul-forecast-smoke.md) cover forecast routing, paired credit, local correction and feedback across resets.
- [Paper references and MORPH usage notes](references.md)
- [MORTAR BCSR + CMS (sparse MLP path)](mortar-bcsr.md)
- [Runtime invariants (BPTT, kernels, compile, phases)](../lab/runtime-invariants.md)
- [Ablation ledger (accepted / rejected / deferred)](ablation-ledger.md)
- [TUL is LXTUL: the 2026-10-07 winner (LXTUL + pointer + DITTO)](../.agents/notes/implemented/architecture/2026-10-07-lxtul-pointer-ditto-winner.md) — the current TUL recipe: `morph/configs/lxtul_pointer.yaml` (5k) then the 1000-step `lxtul_pointer_ditto.yaml` phase; base `lxtul.yaml` ([2026-10-04 note](../.agents/notes/implemented/architecture/2026-10-04-lxtul-primary-candidate.md)); figures [`figures/tul_mechanism.png`](figures/tul_mechanism.png) (mechanism) and [`figures/tul_results.png`](figures/tul_results.png) (measured results)
- [LXTUL-Parcae testbed snapshot](references/looping-depth/parcae/lxtul-testbed/README.md) — 2026-10 minimal Parcae-based LXTUL testbed (code copy + what it measured)
- [TUL run history: every positive loop-contribution reading (IMPORTANT)](9-26-TUL-run-history-IMPORTANT.md) — 2026-09-22, the 66-row positives ledger; companion of the campaign synthesis note
- [TUL loop contribution: the history](tul-loop-contribution-history.md) — 2026-09-23, every attempt to make the loop contribute, 2026-08-16 to LXTUL-GK: era tables, 144 positives, 48 retractions and qualifications, the docs that still state a retracted number
- [TUL and LXTUL: design history](tul-design-history.md) — 2026-10-14, every TUL, LXTUL and Parcae slot-loop variant from 2026-08-16 to 2026-10-14: ten-step arc, lineage tree, 302-row master index, retractions, held and refuted mechanisms, open threads; written for the from-the-top redesign
- [TUL status, 2026-12-06](tul-status-2026-12-06.md) — the four parts of TUL against measured results after the feedback silent step: thought, mouth and silence work in one model, the teacher for the count is open; seven-backbone table, weak points, next steps.
- [What a thought keeps after a commitment, December 19](tul-feedback-and-commitment-2026-12-19.md) relates five papers on feedback, likelihood and training to the first 12k two-stage results.
- [Two public writes in seven calls, December 18](tul-deferred-publication-2026-12-18.md) compares a live trigger and delayed cyclic publication with cached Flat14.
- [How TUL stores a thought, December 17](tul-storage-wave-2026-12-17.md) compares token boundaries, persistent memory and duplex positions. Includes the December 18 training curves through 12,000 updates.
- [Learning when to refresh the decoder, December 17](tul-readout-policy-2026-12-17.md) compares two return horizons and measures the cost of the live decision.
- [When a thought needs revision, December 17](tul-revision-value-2026-12-17.md) links the WhiteMatter paper note, controlled readout and memory tests, and depth curves.
- [Token boundaries and the running budget, December 17](tul-running-budget-2026-12-17.md) covers the controller, request-length effect, sampled continuations and matched mixed reasoning control.
- [Learning a token hierarchy, December 17](tul-hierarchy-2026-12-17.md) compares trained grouping and decoder resets, plots the timing of cyclic revisions and reports the separate mixed reasoning test.
- [Learning when to correct, December 16](tul-policy-2026-12-16.md) tracks correction timing, shared budgets, depth and the replicated midpoint control.
- [Trained eight-token decoding, December 16](tul-unpack-2026-12-16.md) compares holding, one midpoint correction and a full refresh on two web panels and the local 5090.
- [When TUL chooses earlier detail, December 16](tul-focus-2026-12-16.md) covers cached reader timing, skipped updates and tests of which facts need another pass.
- [TUL follow-up tests, December 15](tul-wave-2026-12-15.md) covers moving attention, training width, cyclic scheduling and silent passes.
- [TUL and cached Flat14, December 15](tul-flat14-2026-12-15.md) compares actual sampling, prompt cost, held-out loss and head-first reasoning.
- [TUL overnight results, December 14](tul-overnight-2026-12-14.md) covers the cached decoder, prompt revisions, state lifetimes and controlled order tests.
- [TUL hand-off, 2026-12-13](tul-handoff-2026-12-13.md) — for an auditing agent: the goal and four parts, the PARCAE-CALM testbed, the 4-token blind loop that walks, every nested hierarchy arm and what each ruled out, the parked ACT test, where to doubt the work, untried ideas, shop rules.
- [Span-only model: vision, results, variants to probe](span-only-model.md) — LIVE since 2026-10-26: Wolfe's span-only vision, the span-CALM / capacity-inversion / series results ledger (Parcae testbed), the laws found, and the planned variants
- [Lessons learned: loops, slot loops and span models](lessons-learned-loops-and-spans.md) — 2026-10-29 hand-off for a fresh start: loop dynamics theorems, loop-contribution behaviour, interpretability readings, measurement pitfalls, systems facts, retracted numbers and open contradictions; every performance verdict treated as inconclusive
- [Loop amortization ideas: tracker](loop-amortization-ideas-tracker.md) — LIVE since 2026-11-17: the ideas for loop contribution at low training cost (hop-task test, Carbon's seven ideas, delayed depth), status and results log
- [External review: Carbon on TUL and loop cost](references/external-reviews/2026-11-17-carbon-loop-amortization-ideas.md) — 2026-11-17, Carbon's full answer, unchanged, with our spot checks
- [MORPH architecture vs H-Net](hnet-morph-architecture-fit.md) — 2026-10-29, for Wolfe's H-Net project: each MORPH part labelled keep / adapt / replace / drop for a byte-level dynamic-chunking model; the encoder-to-decoder residual is a bypass
- [Looped H-Net: seed ideas](hnet-looped-seed-ideas.md) — 2026-10-29: 15 seeds for a looped H-Net from MORPH and Parcae lessons, each with a commitment test and a kill experiment; collisions with the pasted H-Net research; day-one pitfalls
- [Slot cells: distinct vs blurred](slot-cells-distinct-vs-blurred.md) — 2026-09-27, one table: copies, means and mixture-trained readers blur the cells; WTA + write-all keeps them distinct
- [Parcae TUL proof and MORPH depth-selection plan](../.agents/notes/proposed/architecture/2026-09-05-parcae-tul-depth-transfer-plan.md) includes the completed Parcae CE reference and the new VLD paper reading.
- [TUL — Thought Unpack Loop specification v0.1](../.agents/specs/tul-spec.md) — HISTORY: the v0.1 layout, slot input, loss and generation contract (moved to `.agents/specs/` 2026-10-07); its §3.3 slot-only core and §7 arms were retired 2026-09-03
- [SCSE — Source-Centered State Evolution port specification](../.agents/notes/proposed/architecture/2026-08-25-scse-spec.md) — moved to `.agents/notes/` 2026-10-07
- [TUL-Code — the span code, the tape and the sampler](tul-code-spec.md) — PROPOSED 2026-09-14, not built; the slot holds the code of the span it precedes and the core body samples it by flow matching; decision note `.agents/notes/proposed/architecture/2026-09-14-tul-span-code.md`
- [TUL Gate — span-length and halting gates](../.agents/specs/tul-gate-spec.md) — BUILT 2026-08-22, RETIRED 2026-09-03 with the slot-only core (record; last commit that runs it `d9e04e6`)
- [TUL-FM probing doctrine (flow-matching arc: instruments, controls, phase gates)](../.agents/notes/rejected/architecture/2026-08-28-tul-fm-probing.md) — REJECTED with the FM arc (arc note `.agents/notes/rejected/architecture/2026-08-28-tul-fm-arc.md`)
- [The paid loop: how TUL came to earn its depth, and the recipe that trains it](../.agents/notes/rejected/architecture/2026-09-02-tul-paid-loop-recipe.md) — HISTORY: not TUL (Wolfe, 2026-09-09); LXTUL is the TUL recipe. `base.yaml` still ships the paid loop. Decision note `.agents/notes/implemented/architecture/2026-09-03-ship-the-paid-loop-cut-the-arms.md`
- [The Gist-Slot Recipe — the code that made slot content load-bearing](../.agents/notes/proposed/architecture/2026-08-29-gist-mux-recipe.md) — HISTORY: literate record of GL1b (mask + gradient write + MUX target); retired 2026-09-03; its inversion claim was corrected the same day
- [Known-good runs and environment assumptions](../.agents/notes/implemented/process/2026-07-03-known-good-runs.md)
- [Data placement design spec](../.agents/notes/implemented/architecture/2026-07-03-data-placement-design.md)
- [MORPH / Olympiad-AI interop contract](olympiad-interop.md)

## Experiment records

What happened when we measured, one file per experiment, filed by outcome. Decisions
live in `.agents/notes/`; these are the runs behind them.

- [Experiment records — layout, naming and figure regeneration](../lab/experiments/README.md)
- [TUL arms — the first complete comparison](../lab/tul/arms-result.md) — A0 / A0c / A1c / A3 at 20k steps
- [The gated-TUL bake-off](../lab/experiments/failures/2026-08-21-tul-gate-bakeoff.md) — no verdict; every arm died
- [What makes the TUL arms diverge?](../lab/experiments/failures/2026-08-22-tul-divergence-cause.md)
- [Is `ademamix_alpha_cap=1.0` a cure or a delay?](../lab/experiments/failures/2026-08-22-tul-order-parameter.md)
- [Root cause of the TUL core takeover](../lab/experiments/results/2026-08-24-tul-takeover-rca.md) — the per-block backward gain, and what does not stop it
- [The takeover is a forward state collapse](../lab/experiments/failures/2026-08-24-tul-takeover-cure.md) — four weight-space cures fail; per-slot input embeddings double the time to failure and improve CE on both seeds, and still do not cure

## Cookbook

Step-by-step procedures. How to do a thing, not why it is done that way.

- [Replaying the TUL core takeover from a checkpoint](cookbook/replaying-the-core-takeover.md)
- [Measuring the looped core's operator, not its magnitudes](cookbook/measuring-the-core-map.md)
- [Running offline probes on the 3070, beside the Spark](cookbook/running-probes-on-the-second-host.md)

## TUL satellites (not in this folder)

The current TUL is LXTUL (winner note above). The v0.1 contract is `.agents/specs/tul-spec.md`. Campaign logs and spikes live under
[`lab/tul/`](../lab/tul/). Arm CW / Arm D design notes:

- [Arm CW — compaction window (implemented)](../.agents/notes/archived/architecture/2026-08-18-tul-compaction-window.md)
- [Arm D — teacher distill (proposed)](../.agents/notes/proposed/architecture/2026-08-18-tul-teacher-distill.md)

## Local Archives

- [Reference archive by topic](references/MANIFEST.md)
- [Paper notes and ledger (read the note before the paper; required for every paper read or used)](references/paper-notes/README.md). One note per paper. Append dated entries to [`LEDGER.md`](references/paper-notes/LEDGER.md)
- [Figure archive by topic](figures/MANIFEST.md) — TikZ/LaTeX architecture diagrams. Measurement plots from wandb are separate: `../lab/experiments/figures/`.
