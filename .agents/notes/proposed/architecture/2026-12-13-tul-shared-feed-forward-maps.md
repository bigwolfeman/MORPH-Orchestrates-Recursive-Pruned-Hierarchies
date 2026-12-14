# Agent Note: TUL shares feed-forward maps across chunks

Status: proposed

## Problem

This is a candidate. Start with the [cost and quality comparisons](../testing/2026-12-13-tul-cost-per-emitted-token.md).
They determine whether sharing feed-forward work warrants a training run.

**Keep the four-token chunk loop. In this design, two chunks share the expensive part of each block.**
Every chunk must still be able to ask a new question, revise its own state and write an answer that a later
chunk can read. This proposal changes what a parent owns in the
[December 11 hierarchy](2026-12-11-nested-chunk-hierarchy-past-four-tokens.md).
The [definition of TUL](2026-11-25-tul-variable-length-decode-from-a-thought.md) still applies.

The nested design reduced the number of recurrent states to reduce the number of expensive computations.
Even the arm with a separate read of every fact updated only the parent states. We can reduce the number
of wide matrix products while keeping every fact and every question active.

### What the two forwards actually compute

The [handoff](../../../../docs/tul-handoff-2026-12-13.md) compares 0.440 with 0.979 on 6 and 8 hops.
The [December 11 note](2026-12-11-nested-chunk-hierarchy-past-four-tokens.md) calls a parent at every chunk an
exact bound. That equivalence fails in the source. These are the paths in PARCAE-CALM at
`pcalm/cyclic-base` commit `dbcc2b8`. The archived runs use the configurations below.

| Operation at input chunk i | Blind loop | Forced parents | Fixed parent carry |
|---|---|---|---|
| Four prelude blocks produce e | Self only | Read earlier raw chunks too | Read earlier raw chunks too |
| Core positions | Every chunk | Every chunk | Last chunk of each eight |
| Start of pass s | Inject e and own prior state, learned decay starts at zero | Restart at e, no carry | Inject end state and own prior state, decay starts at zero |
| Each core block reads self plus | Earlier chunk entries, updated by group | Earlier parent entries, updated by group | Earlier parents and static encoder entries through the end |
| Input to four coda blocks | Own final state x | e plus projected, normalized, smoothed own parent | e plus projected, normalized previous parent, or start |
| Coda history | None | Earlier coda inputs | Earlier coda inputs |
| Web initialization of hop stage | Blind loop | Learned boundaries | Fixed parent carry |

All three use 16 groups, six passes and the last two passes for gradients. The two-pass description applies to
some fixed controls. Forcing every end fixes the gather indices. It leaves a path from other chunks through
the flat stacks even with the core removed. Also, the moving average clamps 1 to 0.9999. The straight-through
confidence multiplier already returns ones on the ordinary forward. The small forced-versus-fine gain does
not isolate a forward confidence penalty. I would rank the shortcuts above that clamp as a cause. The score
gap alone cannot apportion blame among the changed paths and training histories.

There is a stronger conclusion for **fixed** parents. Let i be the four-token question, with the answer in
chunk i+1. The mouth uses state i. The last parent visible at i ends at
`P * floor(i/P) - 1`, strictly before i, even at P=1. Changing just the question cannot change any parent
input to that prediction. The old parent can have prepared useful facts. The question can only use them
through the flat path and the mouth. A carried state at a parent that processes the question arrives too late.
The forced router does see its own end. These are different experiments.

One direct check uses the same prefix with two different question names. Record the parent contribution
before the coda at i. The fixed arm must give identical contributions. The forced arm has a path for a
difference. Hold the context tokens fixed within each question and swap only the parent contribution.
Score the answer log probability. This measures use of the parent without treating the training gap as
a causal estimate.

Source paths below start at `/home/wolfe/clones/parcae/parcae-wt-pcalm-cycbase/lxtul/`.

- `pcalm/feedback.py:947-953,1035-1105,1204-1378` defines dispatch, block math, table versions and both shifts.
  Lines 663-667 and 741-742 reject a routed carry. See also `pcalm/CLAUDE.md` and the frozen forced forward
  at `08bb1ef`, `feedback.py:1104-1137`.
- `hnet_port/chunking.py:36,98-106,133-146` defines the clamp and multiplier.
  `hnet_port/routers.py:222-253` selects the newest end through the current position.
  `pcalm/mouth.py:185-218` and `pcalm/hops.py:285-296` define the target shift and local token context.
- Compare `config.json` under `/home/wolfe/parcae-runs/` for
  `{carry0blind464,nestedrouterforced,nestedcorereadcarry}-gdnmouth-hops-20k-s1`.
  The filings are in the sibling worktree `parcae-wt-pcalm/docs/experiments/`, under
  `successes/2026-12-10-zero-start-carry-loop-with-blind-prelude-and-coda.md`,
  `successes/2026-12-12-forced-parent-at-every-chunk-on-the-routed-model.md` and
  `failures/2026-12-12-carried-state-on-the-parent-core.md`.

### What the scores can establish

I used the [tracker](../../../../docs/loop-amortization-ideas-tracker.md) and the saved run data to choose the base.

- November 19 to 21. On the token loop, deep statements and a shallow question solved 12 hops.
  Reversing the allocation solved three. Changing statement order exposed a relay through earlier facts.
  This is a warning about the task. It does not establish how the December chunk loop solves it.
- December 8 to 10. Groups change how rapidly facts propagate. On the normed blind loop at three passes,
  16-hop accuracy went from 0.132 with 16 groups to 0.875 with 64. Fix the group count when testing depth.
  Use the **normed blind loop** for the new build. It improved pooled 12 and 16 hops by 0.095 over the
  unnormed blind loop, with web cross-entropy, CE, of 3.8047 versus 3.8042. The unnormed run remains the
  reference for the forced-parent puzzle. Removing the normed carry cost only 0.0003 CE on web text.
- December 11 to 13. The nested web gain coincides with opening two flat reads. We cannot credit the parent
  for it. The live ACT run recovered the hop score when earlier states kept updating. It saved no work in
  that implementation. Keep the updates. Leave ACT parked.
- The hop stage already mixes seven synthetic rows with one web row per batch. It also records held-out web
  CE. In the three run directories above, `summary.json` at `eval.depths["1"].energy` reads 4.4691, 4.4591
  and 4.4598 respectively. The key "1" names the sole feedback reading. The schedule still uses six passes.
  Compare web retention within each arm. The forced run inherited a different web policy.
  See `hops/mix.py:72-85` and `pcalm/train_lm.py:108-125,276-306`.
  Training chain lengths reach 16. Only 24 and 32 extend that range. See `hops/chain.py:186-195,242-298`.

## Proposal

### Two levels of state

A parent starts **after reading** input chunk a. Its thought is the set of channel-wise affine maps that its
full loop produces, one per pass and block. A child keeps its own recurrent state. It uses those maps while
looking up facts with its own queries. The first chunk of a span performs both jobs. No future child contributes
to the parent. The next parent can read the finished entries of the children before it.

```
input index             0              1              2              3
prelude                 local          local          local          local
chunk loop              read/write     read/write     read/write     read/write
full feed-forward       make maps      use 0          make maps      use 2
blind coda and mouth    predict 1      predict 2      predict 3      predict 4
tokens per parent       |--------- eight ---------|   |--------- eight ---------|
```

If chunk 1 is a question, it can use all six passes to query the table. It need not wait for chunk 2.
If chunk 1 is a fact, its updated entry is available to chunk 2 under the same schedule as the blind loop.

Keep width d = 1024, eight heads, four blind prelude blocks, six shared full-width loop blocks and four blind
coda blocks. Keep the two-block Gated DeltaNet-2 mouth. The historical runs give it four previous tokens too.
For exact replay use that setting. For the proposed strict comparison set `model.mouth.context=0` on **all**
new arms. Only the coda state and the already emitted tokens inside the target chunk reach the mouth.
This closes a literal local bypass. Compare to a newly trained dense control with the same mouth.

### One pass

Let P be the number of four-token outputs per parent. Start at P=2. Use P=1 for equivalence.
Let `a = P * floor(i/P)`. Initialize the chunk table with the prelude states e and the carries with zero.
Use the existing learned zero-start decay and RMS-normalized injection. Run each group in order.
The following quantities are vectors of width d. Products of vectors are elementwise.

```
x = adapter(previous_x_i, e_i)
for each of six blocks l in pass s
    y = x + attention_l(x, earlier_chunk_table, self)
    z = norm2_l(y)
    if i == a
        r = mlp_proj_l(gelu(fc_l(z)))
        g = tanh(alpha_l * rms_norm(r) + beta_l)
        b = r - g * z
        save (b, g) for a, s, l
        x = y + r
    else
        b, g = maps[a, s, l]
        x = y + b + g * z
write KV(x) at i
keep x for the next pass
```

Use the existing normalizer epsilon and no extra affine weights in `rms_norm`. Initialize the two new d-vectors
per block to zero. They are shared across passes. The child starts by reusing the parent residual. It can learn
a correction with bounded slope proportional to the difference between its normalized input and the parent's.
At equal inputs the map reproduces r in real arithmetic. It is a learned approximation for a different input.
There is no derivative target or teacher. Learn everything from the final next-token CE.

Each child still performs full-width query, self key and value, and output projections in every block.
It skips both large feed-forward matrices. Its updated state changes the next block's query and the table.
The parent supplies no direct residual to the coda. The coda reads only the final x. The model might still
learn to ignore the maps. A trained control below tests that risk.

### Cost and the competing use of the budget

Count leading matrix multiply-accumulates in units of d squared per input chunk. The block has four attention
projections and two feed-forward projections of width 4d. The memory key and value weights are shared, but
the self projections execute in each block. For N passes the loop block cost is `6 N (4 + 8/P)`.
One injection and one table write add about `3 N`. Eight flat blocks add 96 before compiler simplifications.

| Arm | N | P | Loop blocks | Including injection, writes and flat blocks |
|---|---:|---:|---:|---:|
| Dense six passes | 6 | 1 | 432 | 546 |
| Shared pairs | 6 | 2 | 288 | 402 |
| Dense four passes | 4 | 1 | 288 | 396 |
| Shared fours | 6 | 4 | 216 | 330 |
| Dense three passes | 3 | 1 | 216 | 321 |

These are long-row estimates. Divide by four for each output token. Count padding and the last partial span
in the implementation. Attention scores and value sums, the input encoder, initial table, map arithmetic,
memory traffic, mouth and vocabulary head are outside the table. Six passes pay more attention work than four.
Report the timed comparison as well. Even infinite P leaves one third of the loop block projections.
At d=1024, storing two bf16 vectors per block per pass for the active parent costs 144 KiB per sequence.
This is a hierarchy for sharing feed-forward work. A speed claim at one to four billion parameters needs
a profile at that size.

### Implementation order

1. In a new Parcae worktree off `dbcc2b8`, add a Hydra arm derived from
   `lxtul/configs/pcalm_arm/mouth_feedback_carry_blind.yaml`. Give the sharing mode its own stride.
   Require the blind cyclic carry path, zero start, RMS carry, fixed four-token mouth and no router, old
   parent, ACT, pointer or auxiliary targets. Register the new one-dimensional parameters with AdamW
   and check the optimizer groups. Record stride, role, actual projection counts and cache bytes.
   Keep old state dicts and random draws intact with sharing off. At P=1 execute the original dense math.
2. In `pcalm/feedback.py`, factor the block read out of `_group_step`. Compile two static steps, producer
   and consumer. Reuse `_cyclic`, its weight casts, group masks, rotary positions and undo log. For P dividing
   16, group q has one role across the batch and all strided positions. Pass maps directly to the following
   P-1 groups of that pass. Pad short rows to the group width or process their actual groups in order.
   Never compute a dense child MLP and then mask it. Never detach the map between gradient groups.
   Keep the existing four no-gradient passes and two gradient passes for N=6. Run the coda once.
3. Write an independent, functional reference in `lxtul/tests/` with explicit table versions. Check outputs,
   per-block states, writes and parameter gradients at the same truncation. Include a loss on a child alone.
   Isolate its direct map gradient by holding table entries fixed. Check the reverse case with only a later
   parent loss and a changed earlier child. Check that the backward undo order still holds with the new
   graph edge. Use `pcalm/compile_check.py` with the real bf16 shapes and fusion cap 2 at both stage starts.
4. Build incremental decoding beside `pcalm/generate.py`. The existing generator replays the prefix.
   For each earlier j and current i at pass s, read version s if `j % 16 < i % 16`, else s-1. Version zero
   is the prelude entry. Append each completed version once. A single final-state cache changes this model.
   Keep maps only until their span ends. With six passes a straightforward cache holds seven key/value
   pairs per chunk, 28 KiB at d=1024 in bf16. Time both dense and shared decoding with this same cache.
5. Add phase, fact-order and local-depth evaluations to `pcalm/hops.py`. Use a dedicated feedback evaluator.
   The current `eval.question_only` rejects this backbone. Log token losses by offset in `pcalm/eval_lm.py`.
   Compare cached logits with whole-prefix logits before timing generation.

### Count and silence

The fixed build emits eight tokens per parent. It does not choose a count. After the sharing test, expose
one action at the parent before any output. Start with counts in {0, 4, 8, 16}. A positive count commits to
one, two or four four-token outputs. A child consumes the next observed chunk only after the mouth emits it.
A count of four refreshes on the next input. A count of zero emits nothing and runs one more full six-block
pass at the same input with the current carry. Freeze the earlier table at the versions that the last pass
read. Replace the tentative final state, final map slice and final key/value entry. Keep the earlier slices.
Ask again before publishing the entry. A zero never advances the rotary position or the token cursor.
Cap consecutive zeros at two for the first policy and charge each pass. Log forced exits.

Use a serial cached reference for variable decisions. It can fetch the active parent's map for each pass even
across a group wrap. The fixed training schedule assumes aligned spans. Do not extend that batching assumption
to arbitrary counts. The feedback path in `pcalm/lm.py:367-371` refuses the older silent and random count modes.
This policy needs its own decoder state and a replay of the same actions under teacher forcing.

Before RL, compare extra local passes with spending those passes on earlier facts. If only the latter helps,
a late zero cannot recover missing history. Give the policy credit for earlier refreshes over the whole row.
If neither helps, do not claim useful silence. Freeze the backbone. Train a categorical policy by REINFORCE with a
per-prompt baseline. Score each sampled schedule on the same teacher-forced continuation. Use the sum of
token log probabilities minus a price times measured decode work. Keep every scored token.
Mask positive counts that would exceed a fixed generation budget. Use budgets divisible by four.
Use disjoint policy training and test rows. Fix the price on development data. The policy sees
only the current state and remaining budget. Compare to fixed counts and permuted schedules
at matched realized work. Report silent actions separately against replacing each zero with immediate emission.
No ACT head or price term enters pretraining.

## Alternatives considered

- **Repeat both loops.** A dense six-pass chunk loop plus a parent stack adds cost before it saves any.
  The November 30 hierarchy-off twin retained the hop curve. Give the parent a job that replaces work.
- **Loop only on questions.** The November allocation test and the December freeze result both warn against
  retiring facts early. Keep the write at every chunk on every pass.
- **Random-start nested model.** It can test initialization. It cannot repair the fixed parent delay or
  make forced routing equivalent to the blind loop. I would spend the next training budget on shared pairs.
- **Only share a constant residual.** This is the initial behavior of the proposed map. The slope gives a
  child a way to respond to its own lookup without another dense projection. Compare against a constant
  broadcast before paying for more complex maps.
- **Longer chunks or a latent target.** The former lost both instruments. The latter helped web CE but
  did not establish added depth. Keep the main loss clean. Leave variable cell count as a separate question.

## Acceptance criteria

These are proposed decisions for separate preregistrations. There is no run authorization in this note.

### Correctness before scoring

- At stride one, load the archived normed blind weights with the historical mouth. Match its logits, K/V
  versions and shared gradients. Exercise the new producer code too, with no consumers. A dispatch shortcut
  alone cannot establish parity. Compare P=2 and P=4 against the functional reference, including ragged
  tails, a group wrap, a prefix shorter than 16 and a second backward. Corrupt a future chunk and require all
  earlier predictions to stay fixed. Deliberately read a future map to show the check catches it.
- Trace actual matrix calls and positions, including padding. Require every chunk to update its table every
  pass and children to execute zero wide loop feed-forward projections. Check both roles receive gradients.
  Validate the incremental path on generated prefixes, then compare emitted tokens under greedy sampling.
  Reset state between rows. Keep prior token inputs fixed when ablating the coda state.
- For the policy, replay actions including two zeros followed by eight tokens across a group boundary.
  Check indices, cache versions, output lengths, logits and charged work against the serial reference.

### Experiments in order

1. **Where does depth help?** On the archived blind loops, vary prior chunk passes and question passes
   independently at three and six. Fork a prefix before each question. First replay the original sequence
   of table versions. Require exact recovery of the ordinary six-pass reading. Then hold the table fixed
   for the question. Use the snapshot the question would see on prefix pass three or six, with group
   staleness preserved. Start its own carry at zero and run three or six times against that snapshot.
   This gives four counterfactuals. Simply truncating the ordinary question at three would hide all prefix
   work after pass three. Report the gap between the fixed six/six snapshot and ordinary replay. If the
   snapshot itself destroys the walk, the probe cannot localize it. Keep one group per position as a
   separate grid. I predict shortening the prefix costs more at 12 and 16 hops than shortening the question.
   If supported, prioritize placement of early refreshes. If reversed, prioritize local silent steps. This
   diagnosis can run alongside the build. It does not decide whether the shared model works.
2. **Does sharing buy useful depth?** Train shared pairs, dense four passes and dense six passes from matched
   initial weights on the same stream. I predict shared pairs beat dense four passes on pooled
   12 and 16 hop accuracy when the question is a child. Score the dense model on those exact questions.
   I also expect shared pairs to beat a separately trained three-pass version and to lose accuracy when
   forced to three passes at evaluation. Report the gap to dense six on both phases. If the dense six
   control loses the historical walk, first isolate the context change with a matched dense context-four
   run. Do not attribute a shared failure to the hierarchy.
   If the first comparison fails, do not increase P. If only producer questions work, reject sharing the
   feed-forward update in this form. If four passes saturate, use a harder order-controlled test before
   claiming equivalence.
3. **Does the parent help?** Train a twin with identical producer computation and table writes. Replace
   each child's map with learned per-block constant b and g independent of the parent. Match the extra
   vector count. I predict real maps lower held-out child web CE against that twin. Also swap maps
   between rows at matching positions with the incoming table and child inputs fixed. Measure child CE
   and hop answers. If the trained twin matches or wins, remove the map path. Credit any savings to skipping
   feed-forward work. A drop under a swap alone only shows dependence.
4. **Does it pay?** Compare warmed cached decode milliseconds per generated token against dense six and
   dense four on identical prefixes, batches and continuation lengths. I predict shared pairs are faster
   than dense six. Record prefill, attention, feed-forward, cache bytes, mouth and output head costs.
   Compare web CE at equal training tokens and elapsed time. If dense four is faster and as good on both
   tasks, keep dense four. Advance to shared fours versus dense three only if sharing adds value and saves
   time against the dense loop at comparable quality. A small early CE loss calls for a longer paired
   curve before a decision. Equality requires measured seed spread.

Use the December 7,000-step web stage at 16 rows, then 20,000 mixed steps at eight rows from each arm's own
web checkpoint. Keep two gradient passes, 16 groups and matched evaluation positions. Use the full pass
grid 1, 2, 3, 4, 6, 8, 12. Report both stages' web CE, all hop buckets, samples, training tokens/s and peak GiB.
Keep the historical mode of 16 draws and add answer-token log loss. Resample paired packed rows within
family and hop bucket for 95% intervals. The 672 answers at 6 and 8 hops share 48 rows. A row interval says
nothing about seed spread. Request a second seed before claiming replication or a tie.

Use one main contrast per filing. Call a directional prediction supported when the paired interval lies
on the predicted side of zero. An opposite interval means not supported. An interval crossing zero
without enough power means can't tell. Add independent held-out rows for low precision within a seed.
Use authorized replicate runs for uncertainty between seeds.

Keep head-first for continuity. Report each question's position modulo P and first versus second question.
For a paired phase check, prepend the same number of whole neutral chunks to each arm for each shift from
zero to P-1. Reserve space up front and score only common complete documents. This changes positions too.
Also change the queried name on fixed facts and swap the outgoing edges of two chains at equal depth,
preserving terminal values. Recompute the correct answers. Test value-first and shuffled orders separately.
A head-first win alone supports that task. To claim an order-independent walk, train matched shuffled-order
twins and test all three orders. To test a longer unit, split each relation across two four-token chunks,
balance both alignments, and pair the dense control on identical documents and lengths.

File and commit each plan in the Parcae experiment tree before its run. Use Hydra and log the full resolved
config to W&B. Follow the [handoff's run rules](../../../../docs/tul-handoff-2026-12-13.md#8-rules-of-the-shop).
Get Wolfe's approval before starting the queue.

## Risks

The map can copy the wrong update across a topic change. It can also become a constant while the attention
path carries every gain. Use the phase and trained-twin comparisons to look for those failures. The group schedule
can reward propagation in text order. A change in group count can look like reasoning. The extra attention,
cache reads and mouth can erase the matrix savings. None of the filed runs measures this architecture.

The [design history](../../../../docs/tul-design-history.md) and
[loop contribution history](../../../../docs/tul-loop-contribution-history.md#9-lessons-that-carried-forward)
document why a state ablation, a depth curve and a trained alternative answer different questions.
