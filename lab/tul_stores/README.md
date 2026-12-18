# TUL storage comparison

This lab depends on the local Parcae testbed. The pinned model source is
`90bc236a5b1f614194324af24abeeb84c99a88da`. The experiment helpers live
in the local experiment checkout at `57cfd0d`. Both stay outside MORPH.
Set PYTHONPATH in this order.

1. MORPH root.
2. Pinned Parcae model source.
3. Parcae experiment checkout.
4. The three directories under its `docs/experiments/results` tree
   named `2026-12-17-match-mixed-training-with-all-records-active`,
   `2026-12-17-train-two-level-token-boundaries` and
   `2026-12-16-train-eight-token-unpacking`.

Use the same Python environment that built the mixed parent. The
`wave.yaml` configuration lists the reference artifacts. The CPU
integration check is `python -m lab.tul_stores.check_cache`. It needs the
parent, mixed token stream and pinned source. Standalone tests for the
three modules use unittest and PyTorch.

## Training and measurement

The local supervisor supplies a locked directory, a deadline and an
absolute Hydra output path. The entry points are the modules
`lab.tul_stores.train` and `lab.tul_stores.evaluate`. The latter takes
`action=quality` or `action=timing` and a completed `trained` directory.
The pair selects two models. They have independent weights and optimizer
states. Within a pair they share the batch and policy uniforms.

The dispatcher `python -m lab.tul_stores.queue_wave ROOT` expects the
site's guard files in ROOT/guard. It never launches a GPU worker outside
that supervisor. The deadline is specific to this run. An operator STOP
file in ROOT prevents further dispatch. A running job is subject to the
guard's own deadline, Rust detection, CPU and competing process checks.
Do not run a second dispatcher against the same GPU.

A complete training run writes a sealed pair checkpoint. Resume uses
the last sealed checkpoint and refuses source or recipe changes.
A quality run writes the paired arrays. Timing uses the actual cached
generator, and the dispatcher excludes pause-contaminated sets after
the supervisor closes its timeline. Raw arrays, timings and generated
IDs stay on the local artifact drive. Only reviewed aggregate metrics
belong under docs.

## Scope

Every arm uses all six cyclic passes per published record. Except for
Economical TUL, each eight-token span has one interior close and one
final close. Economical TUL publishes only at the end of each span.
The decoder cannot read the contextual encoder directly. The store
adds a read after the six passes, before detail attention and coda.
These experiments cannot demonstrate an unconstrained emission count,
a replacement for cyclic KV, or a speed advantage over a matched
autoregressive token loop.
