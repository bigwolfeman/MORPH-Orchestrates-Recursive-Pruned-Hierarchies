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
- Round 5 (plan `lab/experiments/planned/2026-11-24-thought-map-toy-running-key.md`): `data.ask_tail` (0..3) puts the first `ask_tail` tokens of
  [HAD, WAS, PERIOD] after the asked name, so the answer position is `ask_tail` tokens past it (0 is the old batch bit for bit; `parse_row` and the
  oracle read the name at `BLOCK - 1 - ask_tail`). `shared_own_bias_readfetch` = `shared_own_bias` + a second fetch head (`rq`, `rk`, `read_bias`
  [1, L], no decay) whose softmax over earlier question tokens gives the read key (`read_fetch_mass`). Running-key arms `shared_run`,
  `shared_run_spread`, `shared_run_size`: no fetch heads; `SharedMap.running_state` (a 32-step loop, fp32, PAD leaves the state alone) gives
  r_t = decay (1 - g_t) r_(t-1) + g_t key(x_t); write a = l2(r_(t-1)), s = l2(key(x_t)), read key = l2(r at the answer token). Decay is a buffer
  (`model.run_half_life`, or log-spaced `run_half_life_min..max`). Diagnostics: `state_gate_name/other`, `state_x_share`, `read_name_share`.
  Grids: `grid_round5_lane1.txt`, `grid_round5_lane2.txt` (15 runs, `data.ask_tail=3`; the control arm `shared_own_bias` is in them).
- Round 6 (plan `lab/experiments/planned/2026-11-24-thought-map-toy-key-common-part.md`): three switches under `model:` for `shared_own_bias`, `shared_own_bias_readfetch`,
  `shared_run` (any other arm raises ValueError): `spread_lambda` / `spread_gamma` (key spread term `1 - F`, F = logdet(I + gamma Sigma / e) / (m log(1 + gamma k / m)),
  mean over the write, source and read keys, RAW before any L2; `ThoughtMapToy.spread_loss(tok, x)` uses detached prelude states, so only the map's own parameters move; the
  trainer takes the states from `forward_states` and logs `ce` + `spread_*`, `loss` is the total), `spread_gate` (adds `relu(1 - std z) + relu(b0 - mean z)` on the write
  gate logits, and for the running arm also on the `state_gate` logits, averaged), `key_center` / `key_center_momentum` (`SharedMap.center`: subtract a mean per kind of key
  before the L2; train = batch mean over valid tokens with gradient, eval = buffers `center_mean` / `center_seen`, the first batch sets the buffer). `SharedMap.raw_writes` /
  `raw_read` / `raw_keys` give the raw keys. Diagnostics of these three arms always carry `spread_F_write/source/read` (raw keys, eval batch). Grids:
  `grid_round6_lane1.txt`, `grid_round6_lane2.txt` (27 runs, `ask_tail=3`, 15000 steps).
- Round 7 (many reads per document, a loss on every token; for `shared_own_bias`, `shared_own_bias_readfetch`, `shared_run` only, other arms raise ValueError;
  the round 6 switches still work with them): `data.n_questions` 1 | 8 (8 = question block of 8 clauses `X ASK HAD ,`, X = all 8 registers in a random order drawn
  LAST so the other blocks equal the 1-question batch of the same seed; the answer is the LABEL at each clause's last token, 3 after its name, never a token;
  `ask_tail` / `free_share` ignored; unwritten registers are walk-0 questions). `Batch` adds `answers`, `asked_q`, `walk_q`, `source_q` [B, Q] (Q = 1 keeps the old fields valid;
  with 8 the old fields hold question 0); `parse_row` reads both layouts. `ThoughtMapToy.forward_all(tok, passes) -> ({pass: probs [B, nb, L, V]}, x)`: a token of block m >= 1
  reads `G_(m-1)` with its own read key (own: key(x_t); readfetch: `SharedMap.read_weights_all` over the strictly earlier tokens of its block; run: r_t), pointer candidates =
  non-PAD tokens of blocks < m (candidate j copies tok[j+1], as in `forward`); at the answer position of a 1-question batch it equals `forward` (tested, 1e-5). Block 0 has no
  map and no candidates: it outputs the vocabulary head alone, or uniform 1/V without one (no loss there). `loss.vocab_head` adds `vocab_out` + `mix_vocab` (a 1-output gate column,
  `model.vocab_gate_bias`), created LAST so no other init moves. `loss.dense` (needs vocab_head) = mean CE over every non-PAD position of blocks >= 1 with a label (`labels`: next
  token in the block, block-last token -> first token of the next block, answer positions -> the answer, PAD ignored); otherwise the loss is the mean over the answer positions.
  `all_mode` (n_questions 8 or dense) switches the trainer to `forward_all` (uncompiled), logs `ce_answer` / `ce_dense` (+ `ce`, spread stats), and the eval to `evaluate_all`:
  accuracy over (row, question) PAIRS with walk >= 1 under the old keys, `acc_free` / `loss_free` / `n_free` over the walk-0 pairs, `n` = written pairs. Diagnostics in all_mode add
  `mix_plain_share`, `mix_map_share` (`mix_vocab_share`) at the answer positions; `read_fetch_mass`, `read_name_share` average over the 8 answer positions (name 3 back); `spread_F_read`
  uses the answer positions' read keys. `key_center` centers the read key with the mean over valid positions of blocks >= 1. `grid_round7_template.txt` holds commented example lines.
- Round 8 (plan `lab/experiments/failures/2026-11-24-thought-map-toy-answer-share.md`): `loss.answer_share` (null | 0 < share < 1, needs `loss.dense`, else ValueError):
  `ce = share * mean CE of the answer positions + (1 - share) * mean CE of the other labelled positions` (`ThoughtMapToy.labels_other` = the dense labels with the
  answer positions set to -100). Grid: `grid_round8_5090.txt`.
- Round 9 (plan `lab/experiments/planned/2026-11-24-thought-map-toy-slot-cells.md`; `shared_run` in `all_mode` only, else ValueError): `model.combine` `mix` (default, the probability mixture) | `sum` (ONE softmax, no mixture gate,
  `mix` / `mix_vocab` are NOT created): candidate score c_j = plain logit + sum over map heads of their logits (masked stay -1e30); without the vocab head p = softmax_j(c) scattered by the copy rule, with it ONE softmax over
  [V vocab logits, c] (fp32) and the candidate part scattered then added (`ThoughtMapToy._sum_probs`, `_scatter_pos`, shared with the mix path). Block 0 unchanged. `forward_states` (the old forward) raises for `sum`. Diagnostic `sum_ptr_mass`
  (candidate mass at the answer positions, via `_forward_all(..., mass)`; 1.0 without vocab head) replaces `mix_*_share`. `model.read` `run` (default) | `cells` (+ `model.n_cells`, null = data.n_names): `SharedMap.add_cells`
  (created LAST: `cell_q` [R,k] randn, `cell_sel` Linear(d,k) no bias, `cell_log_scale` = log sqrt(k)); alpha = softmax_r(scale * cos(cell_sel(x_t), Qn_r)), read key q_t = sum_r alpha_r Qn_r, NOT re-normalised
  (so u = G q_t selects among the cells G Qn_r); the write side is unchanged (running key). `raw_read_all` returns q_t, `forward_all` skips `center`; `cells` + `key_center` raises. The spread term's read kind = raw q_t at the answer
  positions (prelude states detached as before). Diagnostics in cells mode: `cell_sel_max`, `cell_name_match` (mean over the 8 asked names of max_r cos(Qn_r, l2(key(emb(name))))), `read_name_share` is dropped (the read is no longer r_t). Grid: `grid_round9_5090.txt`.
