# Nov 30th: great success, potential golden recipe

Date: 2026-11-30. Status: one seed, 7,000 web steps plus 20,000 mixed hop steps. Called out on Wolfe's word.

## What it is

An H-Net style two-level hierarchy on the Parcae LXTUL testbed, with a token loop that goes down to the tokens
in every pass, and a run-once coda after the loop. It is the first hierarchy arm whose loop depth works.

```
tokens
  -> encoder 0 (2 blocks before the loop; block 0 on tokens with a 64-token window, block 1 on the cells)
  -> LOOP, mean 6 passes, max 8:
       token adapter (state + token embedding)
       thoughts: cut tokens into cells (about 4 tokens), cells into thoughts (about 3 cells)
       top: 2 blocks on the thought rows
       back down: decoder 1 on cells, then add to the token state
       6 token blocks at full rate                  <- the looped token stage
  -> CODA: 3 token blocks, run once                 <- the fix of 2026-11-29
  -> output norm, pointer head (4 heads)
```

Config: `lxtul/configs/arm/ht_two_down_tok6_after3.yaml` in the Parcae worktree
`/home/wolfe/clones/parcae/parcae-wt-hcoda` (branch `lxtul/hcoda`, local only). The keys that matter:

| Key | Value | What it does |
|---|---|---|
| `kind` | `hthought` | The two-level hierarchy forward (`lxtul/hthought.py`) |
| `loop` | `down` | Each pass goes down to the tokens and back up |
| `tok_blocks` | 6 | Looped token blocks per pass |
| `after_blocks` | 3 | Run-once blocks after the loop (the coda) |
| `levels`, `n0`, `n1` | 2, 4, 3 | Two levels, about 4 tokens per cell and 3 cells per thought |
| `mean_depth`, `max_depth`, `eval_depth` | 6, 8, 6 | Poisson depth per row |
| `pointer_heads` | 4 | The output-only copy head |
| `stage_lr` | 3.03, 1.75, 0.72 | Learning-rate scale per stage |
| `enc0_window`, `dec0_window` | 64, 4096 | Narrow read on the way in, wide read on the way out |
| `down_ckpt` | true | Gradient checkpointing, for memory only |
| shape | 2 / 2 / 10 | Parcae layer lists: prelude / recurrent / coda |

Run it (through the queue, never by hand on the GPU):

```
train.sh /home/wolfe/clones/parcae/parcae-wt-hcoda <run name> arm=ht_two_down_tok6_after3 training.steps=7000 run.seed=1
```

## Why it is called out

Solved hops by number of loop passes (longest chain above 0.625 accuracy, chance 0.25, 32 is the longest chain
in the test):

| Model | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| This recipe | 3 | 6 | 8 | 12 | 16 | 24 | 32 | 32 |
| Same with no coda (7 looped token blocks) | 1 | 1 | 1 | 1 | 1 | 1 | not run | 1 |
| Stock Parcae 1 + 6 + 1 | 2 | 4 | 6 | 8 | 12 | 16 | not run | 16 |
| Stock Parcae 2 + 6 + 0 | 2 | 3 | 4 | 6 | 8 | 8 | not run | 12 |

Web text, same eval rows:

| Model | CE at depth 6, 7k steps | K1-K6 at 7k | After the hop mix | K1-K6 after the mix |
|---|---|---|---|---|
| This recipe | 3.4999 | +0.0966 | 3.4489 | +0.1407 |
| Same with no coda | 3.5267 | +0.1125 | 3.4758 | +0.1600 |
| Stock Parcae 1 + 6 + 1 | 3.5942 | +0.1455 | 3.4432 | +0.1819 |
| Stock Parcae 2 + 6 + 0 | 3.6373 | +0.0969 | 3.4608 | +0.1811 |

It has the lowest web CE of the series at 7k, a loop that earns depth on web text, and the longest hop walk on
file: 3 to 4 hops per pass.

## Speed path (added 2026-11-30, same model)

Config `ht_two_down_tok6_after3_fast` in the worktree `/home/wolfe/clones/parcae/parcae-wt-hspeed` (branch
`lxtul/hspeed`). Two changes that keep the function and the gradients:

- `row_compact: true`. A pass runs only the rows that are still below their drawn depth.
- `down_ckpt_from: 5`. Gradient checkpointing only from pass 6 on.

A 7,000-step web run reads CE at depth 6 3.4957 and K1-K6 +0.0972 (first run 3.4999 and +0.0966) at 19.1k tok/s
(first run 13.8k, stock 4 + 6 + 4 20.8k). Peak memory 24.7 GiB: it needs a quiet GPU. Evidence:
`docs/experiments/successes/2026-11-30-parcae-hnet-coda-recipe-speed-path.md` in that worktree.

## What is not good yet

- **Speed.** 19.1k tok/s on the speed path, against 20.8k for stock Parcae 4 + 6 + 4. Every token still runs the
  full loop: 44 block evaluations per token, like stock. The TUL shape (loop on the cells, tokens once) is about 13.
- **Memory.** 21.8 GiB peak on the hop run with checkpointing on.
- **The thoughts do not pay yet.** The same model with the thought rows cut out solves the same hop table and
  reads web CE 3.4979 at 7k. One seed cannot read that gap. In this arm every token runs the full loop, so the
  thoughts cannot save compute. A cheap token path is not built.
- **One seed.** No second seed is run.
- **The cause is a reading.** "The looped state cannot be the chain pointer and the read-out at once" fits the
  runs. No run isolates it. A stock loop with no coda still walks, at a lower rate.

## Where the evidence is

Parcae worktree `parcae-wt-hcoda`:

- `docs/experiments/successes/2026-11-29-parcae-hnet-down-loop-with-a-coda.md` (the recipe run)
- `docs/experiments/failures/2026-11-30-parcae-hnet-coda-hieroff-twin.md` (thoughts cut out: can't tell)

Parcae worktree `parcae-wt-hdown`:

- `docs/experiments/successes/2026-11-29-parcae-loop-end-and-tok7-twin.md` (stock loop with no coda)
- `docs/experiments/failures/2026-11-29-parcae-hnet-down-loop-seven-token-blocks.md` (the no-coda control)
- `docs/experiments/successes/2026-11-29-parcae-plain-loop-which-blocks-walk.md` (which blocks walk)

Runs: `/home/wolfe/parcae-runs/ht-two-down-tok6-after3-7k-s1` and `hhops-down-tok6-after3-20k-s1` (weights kept).
Tracker rows: `docs/loop-amortization-ideas-tracker.md`, 2026-11-29 and 2026-11-30.
