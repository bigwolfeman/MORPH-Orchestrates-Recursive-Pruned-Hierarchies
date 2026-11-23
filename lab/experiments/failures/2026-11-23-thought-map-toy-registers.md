# Thought map toy: does the answer loss learn usable keys?

Status: not supported

Name (Wolfe, 2026-11-23): the latent store is the **thought map**, a rule from keys to keys for one span. Two
thought maps join by a matrix product.

## Question

On a tiny model where a question can reach a register program ONLY through the thought map of each block, does
plain cross-entropy on the answer learn write keys, source keys, a gate and a read key that make the joined map
answer the question?

This is the fast precursor of the testbed run
(Parcae `lxtul/thought-map`, `planned/2026-11-23-parcae-thought-map-registers.md`). The 5090 is busy; the toy
runs on the 3070 in minutes.

## Hypothesis

I think it learns them at 8 clauses and I am unsure at 32. The join is built in (supported on chains,
Parcae `successes/2026-11-22-parcae-pointer-doubling-chains.md`), so the loss only has to find keys. The toy is
kinder than the testbed in three ways: no web text, one document per row, and the answer is the only loss. It
is as hard in the way that matters: no key is told what to be, and rules with overlapping keys blur under a
product of up to 32 rules.

## Task and arms (code `lab/thought_map_toy/`)

Synthetic late-call registers: 8 registers with fresh names per document, a default block, 1 / 2 / 4 program
blocks of 8 clauses `X TAKES Y`, the entry block (8 distinct values, after the program), one question. The
prelude is 2 causal layers with BLOCK-LOCAL attention, so no state crosses a block except through the heads.

- thought map: each token writes C_t = I + b_t (s_t - a_t) a_t^T, a block's map is the ordered product, blocks
  join by a prefix scan (one doubling per pass), the answer position reads G q and a copy head looks the result
  up. The same math as `lxtul/thought_map.py`.
- join off: the question reads only the entry block's own map.
- no map: the plain copy head alone.
- open view: no map, full causal attention, 4 layers. The level a walk reaches on this toy.
- oracle keys: keys and gates set by hand, no training. A wiring check that must read 1.0.

Anchor lines for one question on a written register (`lab/theory/energy_tul/FORMAL.md` 6.5): no thought 0.125;
value note 0.2895 / 0.2832 / 0.2573 at 8 / 16 / 32 clauses; full map 1.

## Predictions

The measure is held-out answer accuracy at 5 passes for each program length (2,000 documents each).

Main prediction: the thought-map arm is above the value line on every program length. "Above" means above by
more than three binomial standard errors. Supported if it is above on all three. Not supported if it is above
on none. Can't tell if it is above on some.

Other predictions:
- The thought-map arm is above the join-off arm and the no-map arm on every program length.
- At 8 clauses the thought-map arm's accuracy does not arrive later for longer walks: walk 1 and walk 3 each
  pass half of their 5-pass accuracy at the same number of passes.

Readings with no prediction: accuracy by passes against the scan's reach (the question needs 2 / 3 / 5 blocks
back, covered at 2 / 3 / 4 passes); the open-view level; mean gate on clause-final tokens against other tokens;
overlap of the 8 write keys of a document; share of wrong answers that is a default value; the grid below.

Gates: the oracle-keys arm reads 1.0 on every length at 5 passes and shows the scan staircase; finite loss.

If supported, we do: run the testbed arm as planned when the 5090 is free, with the start values the toy
liked. If not supported, we do: read the gates and the key overlap to say what failed (gate never opens, keys
overlap, read key does not match the entry block), and take that to the design table the formal pass is
building before any testbed run.

## Method

- Host: the 3070 (8 GB). d = 128, key size 32, batch 256, passes drawn from 1 to 5 for each batch, answer loss
  only, AdamW. Every value is in the Hydra config of the run and in `results.json`.
- Main runs: each of the four learned arms at the config defaults, 3 seeds each (the toy is cheap, so seeds
  are free here).
- Grid on the thought-map arm, read as a map of what the design tolerates, not as a search for a winner: write
  gate start (-4, -2, 0), key size (16, 32, 64), 1 seed each.
- Step count: set once from the builder's measured speed so one run takes about 10 minutes, written here as a
  dated amendment before the first learned run.
- Scope: a toy. It says whether the answer loss CAN find keys for this design. It does not say the testbed arm
  works in a web-text stream, and it says nothing on web text.

### Method amendment, 2026-11-23 01:25, before the first learned run on the 3070

- Measured on the 3070: about 30 steps/s at batch 256. Step count set to 15,000 for every learned run (about
  8 minutes), eval every 1,000 steps. Environment: `~/hnet-graph/.venv` on the 3070 (torch 2.14.1).
- Gate passed on the 3070: oracle keys read 1.0 at 2 / 3 / 4 passes for 8 / 16 / 32 clauses and 1.0 at 5
  passes on all three; oracle keys with the join off read 0.12 to 0.13.
- One code fix before the runs: the attention mask constant overflowed a bf16 logit (`toy_model.py`).
- The builder's CPU pre-look, recorded so it is not hidden (it is not a result: 600 to 2,500 steps at batch
  64, 8 clauses only): the thought-map arm stayed at loss ln 8 and accuracy 0.09 to 0.14, the write keys of
  the 8 registers had overlap 0.98 to 0.99 (one shared direction), and the write gate did not tell clause
  tokens from other tokens. The predictions above were written before this and are unchanged.
- Three lanes run side by side on the one GPU (each run is launch-bound and uses about 1 GB).

## Results (2026-11-23, 3070, 15 learned runs of 15,000 steps)

Data: `lab/experiments/results/2026-11-23-thought-map-toy-registers/` (one `results.json` for each run, lane logs,
the sanity script and its logs).

Held-out answer accuracy at 5 passes, 8 / 16 / 32 clauses, seeds 0 / 1 / 2. Chance is 0.125.

| Arm | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| thought map | 0.132 / 0.125 / 0.124 | 0.124 / 0.134 / 0.124 | 0.124 / 0.125 / 0.119 |
| join off | 0.132 / 0.125 / 0.124 | 0.126 / 0.134 / 0.125 | 0.124 / 0.125 / 0.119 |
| no map | 0.132 / 0.125 / 0.124 | 0.130 / 0.128 / 0.123 | 0.124 / 0.125 / 0.119 |
| open view | 0.120 / 0.126 / 0.131 | 0.139 / 0.123 / 0.127 | 0.124 / 0.125 / 0.119 |
| oracle keys (no training) | 1.0 / 1.0 / 1.0 | | |

- Every learned run ends at loss 2.0794 = ln 8 on every length and every pass count. The curve is flat from the
  first eval (step 1,000) to the end. The model learned "the answer is one of the 8 entry values" and nothing more.
- Grid on the thought-map arm (seed 0): write gate start -4: 0.130 / 0.125 / 0.128; start 0: 0.132 / 0.125 / 0.124;
  key size 16: 0.122 / 0.128 / 0.132. Key size 64 ran out of memory (three lanes on the 8 GB card) and was not
  rerun, because no arm left chance.
- Readings on the thought-map arm: mean write gate on clause-final tokens against other tokens 0.328 / 0.324
  (seed 0), 0.210 / 0.193, 0.141 / 0.139. Overlap of the 8 write keys 0.993 to 1.000 in every run: one shared
  direction. No wrong answer is a default value.
- Gates: the oracle-keys arm passed (1.0 from pass 2 / 3 / 4, 1.0 at 5 passes). Loss finite.

### Sanity check after the result (not preregistered, fixed anchor 1.0)

Question: can this training path learn any name match? The script `scratch/lookup_check.py` asks for a register's
OWN entry value (the program is ignored). Open view and no map, bf16 and fp32, 2,500 steps: all four reach
accuracy 1.0 and loss 0.0. The optimiser, the copy head and bf16 are sound.

## Verdict

Main prediction: **not supported**. The thought-map arm is above the value line on no program length. The two
other predictions also fail (the arm equals join off and no map; there is no walk reading at chance).

The verdict says little about the thought map design. The open-view arm has no restriction and also stays at
chance, so the toy does not separate "the design cannot learn keys" from "this task gives no first step".

## Updated hypothesis

The task has no first step. Every question asks a register the program wrote. So the simplest skill, "find the
entry of the name in the question", is always the wrong answer and gets no gradient. The first useful skill is
already a composition of two lookups (the last clause that writes X, then the entry of its source), and a model
at ln 8 gets almost no signal toward it. The testbed runs did not show this, because they start from a
web-trained model with a copy head that already matches names.

The thought-map arm has a second problem on top. Its write key, source key and read key come from three
separate layers on the clause-final token, and nothing ties them (design problem 3 of
`lab/theory/energy_tul/store_designs/DECISION-TABLE.md`). The key overlap near 1.0 fits this.

Next experiment: `planned/2026-11-23-thought-map-toy-shared-keys.md`. It adds questions on registers the program
did not write (the first step), and it tests one shared key for each item.
