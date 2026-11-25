# Agent Note: TUL is variable-length decoding from a latent thought

Status: proposed

## Problem

The idea that started TUL was lost twice from working context: a latent thought decodes a variable number of
tokens, and zero is a valid count (zero = carry the thought forward, emit nothing). Wolfe's earlier implementation
(full token depth, "an advanced PonderNet setup, inspired by Quiet-STaR", and a version where the model output the
number of tokens to decode) cannot be found, and he judges it "probably poison". The slot-loop arms since then
tested pieces (a slot state, a loop over slots, a span decoder) without the count, and none of them made the
tokens cheap. Wolfe's main hope for TUL is less compute.

Wolfe's account of why loops work (2026-11-25, his words in my summary): the weights become an iterative map, and
only when the depth is random (Poisson works; a fixed depth gives a "sequential, semi-iterative map"). The map does
not minimise an energy. It picks a trajectory at the start and takes shrinking steps along it. So halting may have
to be learned, and he hopes learned halting also gives a truly iterative map. Measured the same day: on web text
the stock loop's gain per pass shrinks about 4x each pass (0.042, 0.010, 0.003, 0.001), and on chain hops the same
loop takes one real hop per pass, so the shrinking steps come from what the loss asks, not from the map.

## Proposal

Engineer the design from the start, as four parts, and check every arm against them:

1. A thought: a state that moves forward by a recurrence. The shifted loop (P2N, `parcae-wt-p2n`) gives this at
   token rate and it does serial work (Parcae `successes/2026-11-25-parcae-shifted-loop-follow-on.md`).
2. A mouth: a cheap path from a thought to tokens. The saving exists only if tokens inside a span skip the
   expensive part: core once per thought, prelude + coda once per token.
3. A count: how many tokens this thought emits. Zero is a silent hop, one more pass of the thought. Span length,
   loop depth and halting are this one decision.
4. A teacher for the count: a signal that says when a count was right.

Cost at the testbed shape (prelude 4, core 6, coda 4), layer passes for each token: flat or token carry 14; core
once per 10-token span 8.6; the same with 6 silent hops per span 12.2. At a 2 + 10 + 2 split, core once per
10-token span is about 5. So the mouth must be thin relative to the core, and each silent hop must be earned.

Order of decisions: (1) what runs per token and what runs per thought, incl. what the core reads when it runs only
at span ends (first guess: the mouth's states of the span's tokens plus the earlier thoughts); (2) who makes the
cut (fixed rule, the model, a learned chunker as in H-Net); the carry only needs a mask, so this can wait; (3) what
teaches a silent hop. First candidate signal: a thought is worth a refresh when the loss on the next tokens falls
by more than the hop costs. Measure that directly before any halter is trained.

## Alternatives considered

- Count chosen once, before decoding, against a stop decision token by token. Not decided; they train differently
  and Wolfe does not recall which the old version used.
- Boundaries from the fixed punctuation rule against a learned chunker against the model's own stop signal. The
  rule is the starting point because it costs nothing and the carry is indifferent to the source of the mask.
- The span-rate carry as built on 2026-11-25 (`parcae-wt-p2nspan`, `arm.p2n.carry=span`): every token still runs
  the core, so it tests part 1 at span rate and saves no compute. Kept as the first test, not as the design.
- Halting "for free" from convergence of the loop. Wolfe doubts it: the map takes shrinking steps toward a
  direction picked at the start, so convergence does not mark a finished thought.

## Acceptance criteria

- An arm exists in which the core runs once per thought (plus silent hops) and tokens run only the mouth, with its
  measured layer passes for each token below the flat model's.
- That arm solves chain hops a flat model of the same per-token cost does not.
- The count is produced by the model at decode, zero included, and a matched control with the count fixed shows
  what the learned count buys.

## Risks

- The carry may be too slow at span rate to do serial work (the 2026-11-25 span hop run reads this).
- Our slot loop never lacked a carry; tokens did not use what the slots held. A thin mouth may ignore the thought.
- A learned count with a compute price tends to collapse to never or always (PonderNet family).
- Web-text loss may give silent hops nothing to earn, so the count may need hop or execution rows in the mix.
