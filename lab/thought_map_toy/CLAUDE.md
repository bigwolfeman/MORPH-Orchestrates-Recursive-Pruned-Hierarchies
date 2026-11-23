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
