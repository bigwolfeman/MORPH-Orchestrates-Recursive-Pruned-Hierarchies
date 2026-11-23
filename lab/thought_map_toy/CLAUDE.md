# thought_map_toy

Standalone toy (torch, hydra-core, omegaconf, wandb, numpy only; no MORPH or lxtul imports). Question: with a
thought map as the only path from the question to a register program, does cross-entropy on the answer learn keys?

- `toy_data.py` generator (device, vectorised) + pure-Python `simulate` / `parse_row` reference. Block = 32 tokens.
- `toy_model.py` prelude, `ThoughtMap` (same math as `lxtul/thought_map.py`), heads, arms, oracle wiring.
- `toy_train.py` Hydra entry, train loop, eval, `results.json`. `conf/config.yaml` holds every hyperparameter.
- `run_grid.sh` + `grid.txt` run override lines in turn and skip finished `runs/<slug>/results.json`.
- `test_toy.py` CPU tests. Oracle arms are wiring checks: 1.0 from pass 2 / 3 / 4 (n = 1 / 2 / 4 program blocks).
- The oracle arm sets k = n_names (an orthonormal name table needs it); learned arms use `model.tmap_dim`.
