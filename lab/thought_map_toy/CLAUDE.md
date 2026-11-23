# thought_map_toy

Standalone toy (torch, hydra-core, omegaconf, wandb, numpy only; no MORPH or lxtul imports). Question: with a
thought map as the only path from the question to a register program, does cross-entropy on the answer learn keys?

- `toy_data.py` generator (device, vectorised) + pure-Python `simulate` / `parse_row` reference. Block = 32 tokens.
- `toy_model.py` prelude, `ThoughtMap` (same math as `lxtul/thought_map.py`), heads, arms, oracle wiring.
- `toy_train.py` Hydra entry, train loop, eval, `results.json`. `conf/config.yaml` holds every hyperparameter.
- `run_grid.sh` + `grid.txt` run override lines in turn and skip finished `runs/<slug>/results.json`.
- `test_toy.py` CPU tests. Oracle arms are wiring checks: 1.0 from pass 2 / 3 / 4 (n = 1 / 2 / 4 program blocks).
- The oracle arm sets k = n_names (an orthonormal name table needs it); learned arms use `model.tmap_dim`.
- Round 2: `data.free_share` (0.25) makes that share of TRAINING rows ask an unwritten register (walk 0, answer = its entry value);
  free_share 0 reproduces round 1 batches bit for bit (new RNG draws come last). Eval keeps the written-only sets and adds free sets
  (`acc_free` / `loss_free` / `n_free`, rows with no unwritten register dropped, `eval.free_gen_cap`).
- New arms, one key projection `key` for write, source and read: `shared_fixed` (writes at clause-final tokens, a = K(x[t-3]),
  s = K(x[t-1]), 8 clause slots), `shared_fixed_join_off`, `shared_learned` (two block-local causal fetch heads, every token),
  `simplex_fixed` (softmax keys, column-stochastic D = I - b diag(a) + b s a^T, `simplex_maps`, not rank 1), `oracle_simplex` (wiring).
- Round 2 grids: `grid_round2_lane1.txt`, `grid_round2_lane2.txt` (run with `run_grid.sh <file>`).
- Round 3 (fetch split, plan `lab/experiments/planned/2026-11-23-thought-map-toy-fetch-split.md`): `shared_learned_clause` (the learned
  fetch heads, only clause-final tokens write, slots [B, M, 8]), `shared_fixed_all` (no fetch heads; every token writes with
  a_t = K(x[t-3]), s_t = K(x[t-1]), gate 0 for t < 3), `shared_learned_bias` (`shared_learned` + `tmap.fetch_bias` [2, 32] added to the
  fetch scores, zero start). `SharedMap.fetch_weights` is the one attention routine; arm flags live in `resolve_arm`.
- Diagnostics add `fetch_a_mass` / `fetch_s_mass` (head 0 on t-3, head 1 on t-1, at program clause-final tokens) for the learned-fetch arms and
  `fetch_bias` (2 x 8 list) for the bias arm; `flat_eval` flattens the list to `_h{head}_o{offset}` for wandb.
- Round 3 grids: `grid_round3_lane1.txt`, `grid_round3_lane2.txt` (the 45000-step runs have `steps=45000` in the slug, so no clash with round 2).
- Round 4 (plan `lab/experiments/planned/2026-11-23-thought-map-toy-own-key.md`): `shared_own` (s_t = key(x_t) own key, a_t = ONE fetch head over j < t,
  every token writes, token 0 gate forced 0, slots [B, M, L]) and `shared_own_bias` (+ `fetch_bias` [1, L], no weight decay for it, only this arm
  gets the extra optimizer group). The writer is the Y token (clause position 2); diagnostics keep the `gate_clause` / `gate_other` keys,
  `fetch_a_mass` is the head on the X token 2 back, no `fetch_s_mass`. Grids: `grid_round4_lane1.txt`, `grid_round4_lane2.txt`.
