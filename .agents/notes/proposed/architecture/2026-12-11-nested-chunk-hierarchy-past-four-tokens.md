# Agent Note: A nested chunk hierarchy to take the thought past 4 tokens

Status: proposed

Progress and design outline as of 2026-12-11 (Wolfe asked for both in one note). Testbed: PARCAE-CALM on the Parcae
worktrees (`pcalm/cyclic-base` for code, `pcalm/base` for filings), token mouth, Gated DeltaNet-2 mouth, d = 1024.
It serves the TUL goal in
[`2026-11-25-tul-variable-length-decode-from-a-thought.md`](2026-11-25-tul-variable-length-decode-from-a-thought.md).
Numbers live in the filings named below and in `docs/loop-amortization-ideas-tracker.md`; this note links to them.

## Problem

The chunk loop works at 4 tokens per thought and stops there.

- At 4 tokens the zero-start blind loop walks 16 hops and reads web CE 3.8042.
- At 8 tokens per chunk the walk is lost and web CE is 0.073 worse
  (Parcae `successes/2026-12-10-latent-target-at-8-token-chunks.md`).
- The hop task writes one fact per 4 tokens. A looped state that must hold two facts does not walk. So a longer
  thought by a longer chunk is closed. Wolfe, 2026-12-11: "Going past 4 is going to require a hierarchy".

### Progress so far (one seed each, 7,000 web steps, 20,000 hop steps)

Terms. A **chunk** is 4 tokens, fixed. A **parent** is a group of chunks. The **core** is the looped 6-block stack.

| Step | What it showed | Filing (Parcae `docs/experiments/`) |
|---|---|---|
| Parent states only, fixed parents of 8 chunks | Web CE worse, hops lost. A chunk must keep its own read. | `successes/2026-12-10-nested-parent-level-under-the-cyclic-read.md` |
| Nested with a chunk read, fixed parents of 8 | Web CE 0.03 BELOW the 4-token loop at 1.21x its speed. Walks 4 hops (the depth of its 4 decoder blocks); the core over parents adds none. | same file |
| Learned parent boundaries (H-Net end-of-chunk router at the chunk level) | Same web CE. Stable at 4.07 chunks per parent on web text. Wall moves to 6 hops. With no price on hop rows the router leaves fine parents. | `successes/2026-12-11-learned-parent-boundaries-on-the-nested-model.md` |
| Fixed parents, core also reads chunk states | Same web CE. Wall moves to 6 hops, at 47.7k tok/s. | `failures/2026-12-11-nested-core-that-reads-chunk-states.md` (the prediction was "no gain") |
| Order read of the chunk state | The state favours only the next word; a said token's weight drops after it is said. | `successes/2026-12-11-chunk-state-holds-upcoming-tokens-with-order-open.md` |
| Latent target (next-chunk regression) | Web CE gain on three bases (4-token loop, normed loop, 8-token loop). Not yet on a nested model. | `successes/2026-12-10-latent-target-at-8-token-chunks.md` and earlier |

Also shipped: a trainer gate against a torch 2.11 inductor miscompile of the compiled group step (wrong bf16
gradients at memory length 128), with a fusion cap as the cure (`training.compile_check`, `compile_max_fusion`).

Running or in build at the time of writing: the hop stage with the ratio term on at a fine target
(`planned/2026-12-11-learned-boundaries-held-fine-on-hop-rows.md`, job 1216), and the code for learned boundaries
plus the core's chunk read in one model.

## Proposal

A rough outline. Three levels, with the expensive loop at the top and learned boundaries between the top two.

```
parent   learned ends, about 4 chunks on web text     looped core, 6 blocks, N passes
  |        reads: earlier parent states + chunk states up to its own end
chunk    4 tokens, fixed                               encoder blocks, decoder blocks, one pass
  |        reads: earlier chunks + the newest finished parent state
token    1                                             small recurrent mouth, reads only its chunk state
```

1. **Fresh parents.** A parent state is made with a view of the newest chunk states. Both builds that moved the
   wall share this; the fixed control does not have it. The combined arm (router + core chunk read) tests if the
   two gains add.
2. **The router's cut is the count.** Where a parent ends is "how many tokens does this thought emit", in units of
   4. On web text a per-row ratio term teaches it. On hop rows the main loss alone does not hold a fine cut. If the
   fine-target hop stage recovers the walk, the cut is the limit and its teacher is the open part (TUL part 4,
   which Wolfe places in RL).
3. **A target for the parent.** The latent target regresses a state onto the next chunk's encoding. On a nested
   model it moves up one level: a parent predicts the encoding of the next parent's span. That gives the loop a
   future job at the 16-token scale. The code refuses the target on nested arms today.
4. **Silence.** A parent with zero new chunks is one more core pass over the same inputs. The cyclic schedule
   already runs N passes per parent; a learned pass count per parent is the later step and belongs with the count
   decision, not with pre-training.
5. **Cost.** The loop already runs once per parent. The encoder, decoder and mouth still run per chunk and are most
   of the step (1.21x, not 4.6x). The saving at scale needs the per-chunk stacks thin relative to the core. That
   sizing is not tested here.

## Alternatives considered

- **Longer fixed chunks (8 tokens).** Tested; loses the walk and 0.073 web CE.
- **Fixed parents only.** Tested; equal web CE, cheaper and simpler than a router, but the parent can not follow
  the text's units. Kept as the control and as the fallback if the router's teacher stays unsolved.
- **Boundaries given by hand on hop rows.** A parent at every chunk is the 4-token blind loop, which already walks.
  Not run as an arm; `router_force: all` exists as the exact bound.
- **A second parent level (parents of parents).** The Lean exactness result covers it. Not built: the first level
  does not yet walk past 6 hops.
- **Token-level learned cuts.** Three earlier failures (2026-11-28, 2026-12-03 filings in the Parcae tree).

## Acceptance criteria

- A nested arm holds the fixed hierarchy's web CE and walks 8 or more hops above the fixed control, by a paired
  bootstrap interval wholly above 0.
- The parent target, once built, lowers web CE against the same arm without it.
- Each result is one preregistered filing with samples, tok/s and GiB.

## Risks

- One seed per arm. The 6-hop gains are large against their intervals, but no arm is replicated.
- The hop task has one fact per chunk by construction, so it punishes any coarse state. Web CE says the hierarchy
  is free on real text. The two instruments pull in different directions, and no task yet rewards a parent state
  for holding several facts.
- The router's stability on web text rests on the ratio term. With no price it drifts.
- "Fresh parents" as the shared cause of the two 6-hop gains is an interpretation, not a tested claim.
