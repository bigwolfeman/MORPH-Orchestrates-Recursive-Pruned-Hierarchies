# TUL hand-off, 2026-12-13

For an agent who audits the work of 2026-12-07 to 2026-12-13 and proposes design changes. Written by the agent who
ran that work. It gives the goal, the testbed, what was measured, what is still open, and where I think my own
readings are weakest. Numbers are copied from the filings; when this file and a filing differ, the filing is right.

Read first, in this order:

1. `CLAUDE.md` (repo root), section "WHAT TUL IS". Wolfe's own statement of the goal.
2. [`tul-status-2026-12-06.md`](tul-status-2026-12-06.md). The state one week ago.
3. [`.agents/notes/proposed/architecture/2026-11-25-tul-variable-length-decode-from-a-thought.md`](../.agents/notes/proposed/architecture/2026-11-25-tul-variable-length-decode-from-a-thought.md). The design note with the cost table.
4. [`.agents/notes/proposed/architecture/2026-12-11-nested-chunk-hierarchy-past-four-tokens.md`](../.agents/notes/proposed/architecture/2026-12-11-nested-chunk-hierarchy-past-four-tokens.md). The hierarchy outline. Its progress table stops at 12-11; this file has the later rows.
5. [`loop-amortization-ideas-tracker.md`](loop-amortization-ideas-tracker.md), rows 2026-12-06 to 2026-12-13. One row per round, with every filing path.
6. [`tul-design-history.md`](tul-design-history.md) and [`tul-loop-contribution-history.md`](tul-loop-contribution-history.md) before you propose a design. Many ideas were tried in 2026-08 to 2026-11.

## 1. The goal

TUL is the Thought Unpack Loop. **A latent thought decodes a variable number of tokens, and zero is a valid count.**
Zero means "say nothing, keep the thought, think again". Wolfe's hope is less compute per token at a 1 to 4 B
parameter scale, and a model that can choose to be silent and reason in latent space.

The four parts every design is checked against:

| Part | What it is | State on 2026-12-13 |
|---|---|---|
| 1. A thought | A state that moves forward by a recurrence (a loop) | Works at 4 tokens per thought. Fails past 4. |
| 2. A cheap mouth | Turns a thought into tokens. Tokens inside a thought must not run the expensive part | Works. A small recurrent mouth (Gated DeltaNet-2, context 4). |
| 3. A count | How many tokens this thought emits, zero included | Fixed at 4. A learned count per parent exists (router). A learned pass count exists (ACT, parked). |
| 4. A teacher for the count | A signal that says a count was right | Open. Wolfe places it in RL, not pre-training. |

Wolfe's rulings that shape the design space (each one is a correction he gave, so treat them as fixed):

- The base of TUL is a **chunk loop**. A base change is his decision.
- "Going past 4 is going to require a hierarchy." Longer flat chunks are closed.
- A model needs a coda (blocks after the loop). The mouth must have no path around the chunk state.
- Judge loops against loops. A flat model is an eyeball row only. Do not predict a loop beating a flat model at equal time at short horizons.
- Only the main CE buys depth. No auxiliary depth terms, no depth curriculum, no learned-sigma arms, no distillation.
- Size loops at 6 or more blocks per pass. A narrow core is not acceptable.
- The when-to-loop decision is RL. ACT (section 5) was a one-time exception: "a quick test to see if it worked on chunks ... It is not the whole design."
- Never argue that NLP does not need loop depth. Never assert that a thought must commit to one meaning.
- A small CE loss at 5,000 to 7,000 steps does not drop an arm. Deep models converge slower.
- Everything stays on tokens. No GRU proposals.

## 2. The testbed

PARCAE-CALM: a chunk model on the Parcae code base, d = 1024, text in chunks of 4 tokens.

```
token   mouth, small and recurrent, reads only its chunk state      cheap, per token
chunk   4 tokens. flat blocks before the loop, flat blocks after     per chunk
loop    6-block core, N passes, shared weights                       the expensive part
```

- Code: `/home/wolfe/clones/parcae/parcae-wt-pcalm-cycbase`, branch `pcalm/cyclic-base`, head dbcc2b8. The model is
  `lxtul/pcalm/feedback.py`. Its docstring and `lxtul/pcalm/CLAUDE.md` are the exact definition of every key. Read
  them before you trust my one-line descriptions below.
- Filings: `/home/wolfe/clones/parcae/parcae-wt-pcalm/docs/experiments/{successes,failures,planned,results}`, branch
  `pcalm/base`, head 4442340. Every run has a plan committed before the run.
- Runs: `/home/wolfe/parcae-runs/<run>/{summary.json,sweep.json,hops.json,metrics.jsonl,final.pt}`. Samples:
  `/home/wolfe/parcae-runs/loop-arms-samples/<web run>/gen.md`.
- Queue: `/home/wolfe/morph-scratch/abq/queue` (`queue.sh`, `pcalm_lib5.sh`, `logs/`, `done/`, `held/`).

Recipe of every arm: a web stage (OpenWebText, 7,000 steps of 16 rows), then a hop stage (20,000 steps on the hop
task, started from the web weights). One seed per arm.

Two instruments:

- **Web CE.** Validation cross-entropy per token after the web stage. Paired bootstrap over rows.
- **Hop task `semswap_k4`.** Synthetic rows of facts, one fact per 4-token chunk, then a question that needs n facts
  chained. Scored as chain + alias answer accuracy at 1, 2, 3, 4, 6, 8, 12, 16 hops. Chance is about 0.3. Training
  rows have short chains; long chains test if the loop walks. The standard summary is accuracy at 6 + 8 hops, by
  paired bootstrap.

Terms used in the tables:

- **Cyclic schedule.** The chunks of a row are split into groups; passes run over the groups; a chunk reads a table
  of finished states of earlier chunks. From the WhiteMatter paper. It trains 3.4 to 3.7 times faster than a
  sequential schedule at equal result.
- **Carry.** A chunk keeps its own state from one pass to the next.
- **Blind.** The flat blocks before and after the loop read only their own chunk. Then only the loop can combine
  facts, so the loop has to do the walk. With non-blind flat blocks, the flat blocks solve short chains and the loop
  stays idle.
- **Zero start.** The carry starts at zero, so it does not drown the table read.
- **Parent.** A group of chunks with one state, for the hierarchy.

## 3. Where the chunk loop stands (the base that works)

The **4-token zero-start blind carry loop** (`carry0blind464`) is the base candidate.

| Hops | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| Accuracy | 1.000 | 0.999 | 1.000 | 0.988 | 0.987 | 0.969 | 0.927 | 0.771 |

Web CE 3.8042, 41.0k tok/s, 16.2 GiB. It was reached in steps from 12-08 to 12-10 (tracker rows of those dates):

- A pass that reads the states of the pass before does not walk. The cyclic schedule does.
- A carry loop walks only when the carry starts at zero or is normed. Both repairs add.
- Flat blocks that read other chunks take the short chains. Blind flat blocks give the work to the loop.
- A next-chunk latent target (regress the state onto the next chunk's encoding, from StepJEPA) lowers web CE on
  three bases. It is not yet on a nested model. It breaks an older rule on Wolfe's direction.

## 4. The open problem: past 4 tokens

At 8 tokens per chunk the walk is lost and web CE is 0.073 worse. So the route is a hierarchy: chunks stay at 4
tokens, parents group chunks, and the looped core runs over parents. Every nested arm so far:

| Arm | Web CE | 6 hops | 8 hops | 6 + 8 | tok/s |
|---|---|---|---|---|---|
| 4-token blind loop (reference) | 3.8042 | 0.987 | 0.969 | 0.979 | 41.0k |
| Nested, parent states only, fixed 8 | worse | lost | lost | | |
| Nested, chunk read, fixed 8 | 3.7738 | | | 0.329 | about 1.21x the loop |
| Nested, learned boundaries, price off on hop rows | 3.7734 | 0.617 | 0.319 | 0.490 | 40.4k |
| Nested, core reads chunks, fixed 8 | 3.7741 | 0.565 | 0.316 | 0.458 | 47.7k |
| Learned boundaries held fine (1.15 chunks per parent) | | 0.484 | 0.281 | 0.397 | |
| Learned boundaries + core reads chunks | 3.7712 | 0.372 | 0.326 | 0.353 | 38.5k |
| Forced parent at every chunk (exactly 1.0) | | 0.534 | 0.316 | 0.440 | 28.0k |
| Core reads chunks + parent carry, 6 passes | 3.7748 | 0.477 | 0.299 | 0.400 | 41.9k |

What this says:

- **Web text likes the hierarchy.** Every nested arm reads 0.03 below the 4-token loop on web CE, at about its speed.
- **The hop task does not.** No nested arm passes 8 hops. All of them are whole to 4 hops, which is the depth of the
  4 flat decoder blocks. The loop over parents adds one or two hops at most.
- **More eval passes never help a nested arm.** The hop grid is flat in pass count for every one. On the blind loop
  it is a staircase.

Ruled out as the cause, each by its own filing:

| Suspect | Test | Result |
|---|---|---|
| Where the parent boundaries fall | Router held fine; forced parent at every chunk | Still 0.40 to 0.44 |
| The soft mix and confidence scale of the router | Forced boundaries | Cost about 0.04, not the wall |
| The core cannot see chunk states | Core chunk read | Moves 6 hops only |
| The two 6-hop gains add | Combined arm | They do not add (0.353) |
| No carried state on the parent core | Parent carry, 12-13 | -0.058 [-0.106, -0.009]; flat in passes; the carry parameters did train |

Still open:

1. **The web-trained start.** The plan of the parent-carry run names the hop stage from random weights as its next
   test. Not run.
2. **What the loop iterates over.** My reading, untested. In the blind loop each chunk is looped and reads the other
   chunks' states at every pass, so one pass moves a chain one or more hops. In the nested model each chunk goes
   through the flat encoder once and only the parents loop. Facts inside one parent have no repeated step to walk
   across, and the parent state is one vector for 8 facts. A nested model whose chunk level also loops would test
   this. Not built.
3. **The forced-parent arm is a puzzle I did not solve.** A parent at every chunk should be close to the 4-token
   blind loop, and it reads 0.440 against 0.979. Something else differs between the routed code path and the blind
   loop. I named the missing carry; the parent-carry result now weakens that. An exact diff of the two forwards at
   one parent per chunk is the cleanest audit target in this file.

## 5. ACT on the chunk loop (parked)

Wolfe asked for a quick test of ACT (Graves' halting head) per chunk. Three runs:

| Run | Result |
|---|---|
| Price from step 0 | Broken. The head collapses to 1 pass in 100 steps. AdamW scales the ponder gradient, so any price collapses. |
| Price starts late (step 2,000, ramp 1,000), halted chunks freeze | The count follows hop depth (3.6 passes at 1 hop, 6.0 from 3 hops). The walk is lost at 4 hops (6 + 8 = 0.198). Web CE 4.1906. |
| Same, halted chunks keep running, the halt only picks the read-out | Walk whole: 0.997 at 6 + 8, 0.970 at 12 + 16 (blind loop 0.860). Passes 4.2 at 1 hop, 6.0 from 6 hops. Web CE 4.2039. |

Readings: a pass count can be learned in pre-training on this loop; the freeze was what broke the walk; the price
costs 0.40 nats of web CE (the head settles at 1.8 passes on web text); no compute is saved, because a deep chunk
keeps the chunks before it live (`need_mean` 5.79 of 6). ACT is parked on Wolfe's word. Do not build the design
around it unless he reopens it.

## 6. Where to doubt my work

An audit should start here. These are the points I would attack.

- **One seed everywhere.** No arm is replicated. Intervals are bootstrap over eval rows, not over seeds. Second
  seeds need Wolfe's word.
- **The hop task may be the wrong judge for a hierarchy.** It writes exactly one fact per chunk, so it punishes any
  state that holds more than one fact. Web CE says the hierarchy is free. No task here rewards a parent for holding
  several facts. A hop task with facts of 8 or 16 tokens, or facts that span chunks, was never built.
- **Hop-stage weights are judged on hops only.** Web CE is read after the web stage. Nobody measured web CE after the
  hop stage, or hops on a mixed stream, for the December arms.
- **7,000 web steps is short.** A deep model converges slower. Every web CE gap here is small (0.03).
- **The nested models were trained at 2 passes** (their passes are exact solver steps without a carry). The
  parent-carry arm ran 6 passes with gradient on the last 2. The blind loop's own pass recipe may not transfer.
- **"Whole to 4 hops = the 4 decoder blocks" is an inference.** It fits every arm, and no arm varied the decoder
  depth to test it.
- **Speed numbers are training tok/s on one 5090** with a desktop sharing the card. The true goal is cost at 1 to 4 B,
  and nothing here measures the cost split at that size. The per-chunk flat blocks are most of the step today.
- **A compiler bug.** torch 2.11 inductor miscompiled the compiled group step (wrong bf16 gradients). A step-0
  gradient check (`training.compile_check`, default on) and a fusion cap (`training.compile_max_fusion=2`) guard
  it. Runs before that gate (before about 12-10) were not checked this way.
- **My pattern of work.** Since 12-11 I tested one suspect per run and each came back "not this". That is five runs
  of ruling out. I did not step back and ask if the nested design itself has a category error. Section 4, item 2
  is my late attempt at that.

## 7. Ideas not yet tried

Listed without ranking. None has a plan file.

- A looped chunk level under the parents (both levels repeat).
- The latent target moved up one level: a parent predicts the encoding of the next parent's span.
- A hop task whose facts are longer than one chunk, so a parent state has a job.
- Parents as a second table the chunk loop reads, in place of parents as the thing that loops. The chunk loop keeps
  its walk and the parent gives reach.
- Variable chunk length under the blind loop with the router at the token level. Three older token-level cut
  attempts failed (2026-11-28, 2026-12-03 filings); none used the blind loop.
- Held jobs with plans: the carry loop trained at 12 passes, and the carry loop with more steps and full gradient
  (`planned/2026-12-09-*`, jobs 1206 and 1207 in `held/`).
- Wolfe's standing reminder: a variable cell count (test-time breadth). See `CLAUDE.md`.

## 8. Rules of the shop

- Every test is a preregistered experiment: plan with at most three behavior predictions, one main, committed
  before the run. Verdict words: supported, not supported, can't tell. See `lab/experiments/README.md`.
- Name arms by what they do, in 1 to 4 words. No letters or codes.
- Report tok/s and GiB with every result, and generation samples for every web run.
- GPU: one training at a time, under `flock /home/wolfe/morph-scratch/gpu.lock`, with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The card is shared with Wolfe's desktop and games. Ask before
  you start the queue. On 12-12 a queue started earlier than he wanted.
- The UPS trips when the GPU is at full load and the CPU carries more than about one core. CPU tests run one file
  at a time, niced, pinned to one core.
- Never edit code that a running job reads. Jobs run from frozen worktree copies (`parcae-wt-pcalm-cycbase-run1` to
  `-run14`).
- No deletes without Wolfe's word. Broken and partial run folders are kept (`.broken-*`, `carry0blindact-*`).
- Do not push `pcalm/*` branches to the Parcae upstream. MORPH master is ahead of origin and a push needs his word.
- Final reports in simplified English, no em dashes, with a 1 to 10 confidence line. Wolfe is red-green colorblind.
