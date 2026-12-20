# Agent Note: Can state breadth teach TUL temporal abstraction?

Status: proposed

## Problem

Wolfe, December 13. "What if breadth is also the mechanism for learning temporal abstraction?"

[Variable cell count](2026-10-12-fan-variable-cell-count-design.md) originally varied how many candidates
the model explored. A different use of breadth is to retain several states across decisions. A sentence
can commit to A before B, retain B, and start refining C. The model should learn when to revise each
part without clocks for phrases, sentences or paragraphs.

## Proposal

Make the number of retained states a candidate scaling variable. Separate it from active work.

| Quantity | What varies |
|---|---|
| M | Number of states the model can keep |
| A | Number selected for expensive revision at one pass |
| N | Number of cyclic passes |
| T | Tokens emitted, including zero on a silent step |

For a six-block shared core, count actual active positions summed across passes and decisions. Multiply
by six and divide by total emitted tokens. Charge silent decisions in the numerator. Separately count
the cost of addressing M states, routing, table reads and writes, coda, mouth and output. Equal A
alone cannot imply equal latency.

Keep the causal chunk table and its cyclic update order. At each step the model can read the current
versions of earlier states and revise its own active states before emission. Preserve prior versions
needed to replay earlier predictions. Share weights across cells and let content determine which ones
remain useful. Do not give them lifetime labels. The end of a thought can already condition the next
one. The [count and silence definition](2026-11-25-tul-variable-length-decode-from-a-thought.md)
still applies. Leave the choice of when to think again to RL.

### December 20, preserve the initial cyclic route before adapting the policy

The [matched controls](../../../../docs/tul-window-2026-12-20.md)
separate the routing question from the choice inside a thought.
Keep Fixed Pair as the readout reference. Sampling either kind
of boundary changed reasoning before the first optimizer update.
The comparison cannot distinguish loss of phase alignment, a
change in which history is visible, or different reset times.
A future learned-route test should begin on the pretrained
schedule so we can measure the cost of leaving it. Preserve the
registered mixed-training curves.

### December 20, use longer context on the same GPU

The [capacity study](../../../../docs/experiments/successes/2026-12-18-tul-4k-context.md)
qualifies two 4K rows per update on the 5090. Preserve the 1K
comparisons on eight rows. The long-prompt decode times warrant a
matched crossover test. The quality gap precludes promoting this
architecture on speed alone.

### December 20, separate representation drift from boundary learning

The [table and encoder comparison](../../../../docs/experiments/successes/2026-12-20-tul-what-to-freeze.md)
uses one correction architecture in all four settings. Changing the
tied table changes both the logits and the input that the encoders
read. A frozen encoder can therefore produce moving decisions.
Keep the tied table frozen for this continuation. Let the encoders
learn so that the policy can still move. The effect of changing the
table holds under both encoder settings. Reset experiments retain
the original frozen boundaries to preserve their matched masks.
Keep the reset comparison on fully fixed routes so its effect is
attributable to what reaches the next thought.

### December 19, separate the choice within a thought from its reset

The [paper review](../../../../docs/tul-feedback-and-commitment-2026-12-19.md)
separates the decision to revise, the signal used in a cheap correction
and the information that survives a reset. Test forecast access at the
gate first. Change the credit estimator separately. Combining them at
the outset would make the cause of any improvement unclear. Retain
the fixed-revision controls and the planned reader within a thought.
The [smoke results](../../../../docs/experiments/successes/2026-12-19-tul-forecast-smoke.md)
establish the causal paths. The [training order](../../../../docs/experiments/planned/2026-12-19-tul-forecast-training.md)
keeps the original continuation independent of these comparisons.

For [batched replay](../../../../lab/tul_forecast/README.md#bounded-bf16-and-local-corrections),
keep the source of each forecast detached. Recompute the route on the
same random draws because earlier decisions can change the forecast a
later gate sees. Keep live decoding as the reference. Use exact fp32
replay for evaluation. The [bf16 comparison](../../../../docs/experiments/successes/2026-12-19-tul-bf16-replay.md)
supports a bounded teacher during training. Count the extra work and
reject a batch above the residual limit. Keep local correction inputs
separate from timing decisions by excluding the shared routing weights
from the optimizer. Keep [paired credit](../../../../docs/experiments/failures/2026-12-19-tul-paired-credit.md)
separate. Its control uses other rows. Adjacent rows can share a
document, so it tests route credit at the row level.

The [trained gate pair](../../../../docs/experiments/failures/2026-12-19-tul-bounded-gates.md)
does not justify a forecast-dependent revision gate for web loss.
The [matched correction arms](../../../../docs/experiments/failures/2026-12-19-tul-local-corrections.md)
do not justify a vocabulary-wide correction either. Keep the encoder
correction as a reference. Separate the shared gain of those three
models from the effect of their input signals. Isolate movement of
the embedding and boundary encoders before crediting the change
to which weights were frozen.

### December 18, train both levels of grouping together

The [two-stage plan](../../../../docs/experiments/planned/2026-12-18-tul-two-learned-stages.md)
crosses two choices. When should the cheap decoder use a correction?
When should the model pay to publish a six-pass cyclic revision? Keep
the evidence from every local group in the summary for the next full
write. Preserve the original tokens for the detail reader. The cheap
correction can change the thought before it decodes the next token.

Waiting for one learned stage to beat fixed grouping would assume
that a second learned stage needs at least as much training to become
useful. The original H-Net curves give a concrete counterexample.
Compare both levels at the same budgets. Their training data and
costs still need to match within TUL. Cutting the number of local
groups alone does not establish a saving.

The [first window implementation](../../../../lab/tul_stages/README.md)
uses an input-dependent recurrence at each close. A local correction
modulates the current condition by a bounded gain. It cannot supply an
independent embedding when the thought is zero. A full close collects
the contextual words and the upper encoder's residual in four ordered
bins. That projection preserves the mixed parent's input width without
requiring four-token events. Only a full close clears the decoder state.
This distinguishes learning how long a condition lasts from learning
how long to retain an extra copy of past thoughts.

### December 18, measure adaptation at more than one budget

The [matched extension](../../../../docs/experiments/successes/2026-12-18-tul-longer-grouping.md)
supports keeping the contextual encoder in the comparison. Track the
split distribution separately on each held-out task. The training
average hid opposite trends on web text and edited questions. Compare
both models at each budget. The original fixed model also improves.

### December 17, compare alternative stores under the same loop

[The storage lab](../../../../lab/tul_stores/README.md) keeps the
six-pass cyclic history and separates input grouping from persistent
retrieval. Cross learned grouping with bounded sparse storage and a
two-stream table. Test a single recurrent state and a reduced record
rate in the same wave. Only a reduction in active records can directly
save loop passes here. Charge the new reader and the encoder.

Keep usage-based eviction separate from Raven's learned writes. Hold
the event order fixed across shared and axial rotary positions. A
comparison that also changes the information visible at each event
cannot tell us whether its position encoding helped.

### December 17, distinguish a useful ranking from a stopping rule

The [learned readout](../../../../docs/tul-readout-policy-2026-12-17.md)
ranks opportunities after calibration on web text. Test transfer of the
price before letting it control state lifetime. A forced refresh can
help the decoder process an opening word even when the same word occurs
in every question. Preserve the full history control for later readers.

### December 17, distinguish what the decoder and later queries need

The [revision tests](../../../../docs/tul-revision-value-2026-12-17.md)
show that a local disagreement signal helps allocate revisions on text
and misses useful updates on edited chains. Keep the current decoder
condition separate from the version later queries read. Estimate the
gain of revising over a horizon that includes the consequential word.
Hold work and timing fixed when testing what an earlier write is worth.
Neither the most recent prediction nor convergence of the prefix cache
alone certifies that the thought has lost its value.

### December 17, keep the all-active reasoning control

The [matched mixed run](../../../../docs/tul-running-budget-2026-12-17.md#does-an-eight-token-decoder-lose-long-hop-reasoning)
retains the eight-token decoder and the full cyclic sequence. Keep this
path as the reference. To isolate the value of a written state, hold the
immediate decoder condition fixed when changing what later reads see.
Compare edited answers before accepting a saving in web decoding.

### December 17, separate grouping from promotion

Keep record formation and promotion independently switchable. The
[running scheduler](../../../../docs/tul-running-budget-2026-12-17.md)
improved loss while the grouping head saturated. Variable promotion
remained. Use trained fixed grouping with learned promotion as the next
control before attributing the gain to variable grouping. This does
not settle the separate question of how many records to retain.

### December 17, when the decoder can forget

Preserve the recent words in the mouth across cheap corrections.
Reset it when a full cyclic revision supplies a replacement state.
The [trained comparison](../../../../docs/tul-hierarchy-2026-12-17.md#when-should-the-decoder-reset)
changes the ranking of learned and random selection under this rule.
Keep the fixed midpoint as the reference. The variable model still
loses to it. Neither controller chooses how many states to retain.

The [mixed comparison](../../../../docs/tul-hierarchy-2026-12-17.md#can-extra-midpoint-work-preserve-long-hop-reasoning)
also puts a limit on temporary queries. Before dropping active history,
train the same mixed stream with every record active. Switching the
schedule on adapted weights did not recover ordered reasoning.

### December 17, what changes at a boundary

Make the first decision select the evidence that later revisions can
read. The second selects the subsequence that receives full cyclic work.
The [boundary experiment](../../../../docs/tul-hierarchy-2026-12-17.md)
explains the two decisions and the cost of unfamiliar segment lengths.
Check exact recovery of the old path at fixed four and eight before
comparing trained policies. This prototype holds total state count fixed.
A benefit would motivate varying retained breadth at fixed active work.
It cannot by itself demonstrate that breadth learns a temporal hierarchy.

### December 16, how long a condition remains useful

Start with [a single working condition](../../../../docs/tul-policy-2026-12-16.md).
Changing it after a commitment can leave the recurrent mouth and stored
history intact. If timing helps at equal work, test whether choosing which
retained state to revise helps further. The current timing experiment
keeps the number of retained states fixed. It cannot answer the breadth
question or show that named levels of a hierarchy emerged.

### First evidence and next discriminator

See the Parcae filing at `pcalm/base` commit `0796e57`,
`docs/experiments/successes/2026-12-13-cyclic-value-lifetimes.md`. It tests relative influence across
future horizons in the frozen web checkpoint. Its heads are partitions of a value write. They are
not independent persistent cells. The next two interventions separate the routes a write can take.

### Decision after the December 14 evaluations

Keep direct reads and revised writes in the next design. In particular, let a retained state
contribute to the next write. Preserving only old entries for the final question risks losing
the early binding. Retaining only a summary risks losing access to the terminal value.

Parcae `pcalm/base` commit `6c2d453` records the plans. The first two results are in
`docs/experiments/successes/` in that checkout.

1. `2026-12-13-direct-and-propagated-reads.md`, commit `68baa39`. Direct reads dominated
   the distant mean response to a web value change. A small fraction of pairs accounted for
   most of the effect. Check addressing and copy behavior before inferring retention.
2. `2026-12-13-how-a-changed-binding-reaches-the-answer.md`, commit `3caa40d`.
   On head-first chains, changing an early link reached the answer mainly through other
   revised entries. Changing the terminal value used the direct route. The same facts in
   shuffled order defeated this model. This evidence concerns a learned relay in text order.

The two tests used different checkpoints and interventions. To isolate a task effect, first
measure the web intervention again on the mixed checkpoint. The evidence for both routes
within a single model comes from the paired link and terminal edits.

### December 14 overnight decision

Preserve the cyclic table and separate these two choices.

1. Which revision of each earlier chunk may the next thought read?
2. Which earlier chunks deserve retention when access to history is limited?

The first choice changed long binding behavior on the same weights. See the
[decode decision](../testing/2026-12-13-tul-cost-per-emitted-token.md).
The second remains open. The four-slot experiment retained the full table alongside
the store. The learned policy read farther back and depended slightly on its choices.
Its held-out loss did not beat the recency control. Keep the random and single-state
controls. Do not increase M on the strength of a long age histogram.

The relevant Parcae filings are in the local `pcalm/base` checkout at
`/home/wolfe/clones/parcae/parcae-wt-pcalm/docs/experiments/`.

| Question | Record | Code |
| --- | --- | --- |
| Replacement at fixed active work | `failures/2026-12-13-persistent-states-at-fixed-active-work.md`, 15afbc6 | `codex/tul-dec14-store` eb7e5d8 |
| Training on shuffled facts | `successes/2026-12-14-shuffled-training-on-the-cyclic-loop.md`, 7df2719 | dbcc2b8 |
| Train both orders | `successes/2026-12-14-can-both-fact-orders-share-one-loop.md`, 56ad345 | `codex/tul-dec14-ordermix` 64ad51c |

Reordering the training facts preserved short answers across all three test orders.
On long shuffled chains, finding a terminal word accounted for the gain. Selection
among those words was close to a uniform guess. Always report both rates and ask
all four questions independently. A model that names the same terminal for
every head can pass a test of terminal retrieval.

The [overnight handoff](../../../../docs/tul-overnight-2026-12-14.md) gives the separate
version-history experiment. A prompt position can supply its final revised state to
all four new passes. It still needs the six cyclic prompt passes to produce that state.
Changing which version a query reads is different from learning which facts to evict.
Keep both questions open. Changing storage on the old prompt must not erase the
different pass histories that subsequent generated chunks read.

The proposed seed replication is in `planned/2026-12-14-replicate-learned-and-oldest-replacement.md`.
It needs a separate compute decision. The more informative design experiment would
compare the pending-request intervention below with and without unrestricted direct
access to the original facts. Hold the number of reads and full core positions fixed.
A state must be useful after an intervening decision for its survival to count as evidence
of learned temporal abstraction.

### December 15 decision

Keep training capacity separate from the number of states available
at inference. The [transfer tests](../../../../docs/tul-wave-2026-12-15.md#what-did-breadth-teach)
justify a language experiment with a broad initial store. Match the final
capacity, active work, optimizer reset and second training stream. Include
a narrow start that widens later. Keep random replacement as a control.
It also transferred, so a gain cannot establish learned lifetime.

In the language test, let a revised state select earlier detail. The
selection can change each time the model asks. Keep the ordinary
cyclic writes as the reference. Measure changes in downstream answers
when a selected read enters the next write. Do not assign a slot to a
fixed sentence length or give the mouth a direct history path.

### What would convince us the store learned when to let go?

A learned rule could beat oldest replacement by preserving a few generally useful features forever.
After the four-state test, give two independent requests. Mark one complete without showing its answer.
Swap only which request the marker closes on the paired row. Keep the original facts, their positions,
the delay and the final instruction to finish the outstanding request fixed. Counterbalance values
and identities across rows.

Track the writes that held each request before the marker. Test whether the same write survives longer
when its request is still pending. Then force eviction of the pending or completed entry at the same
decision, preserving the number of writes. Compare loss on the same outstanding answer within each row.
Define how to track a binding across rewrites on separate discovery examples. Keep missing bindings
visible in coverage statistics. Require both a change in retention and a cost for removing useful
content. Test unseen delays and interleaved requests. This would distinguish selective retention from
an age rule. It remains a future design test.

Only then expand retained count to 2 and 8. Separate training at each size from increasing capacity
at inference on fixed weights. Check the cyclic predecessor path's actual reach before interpreting
the lifetime curve. No sentence or paragraph clocks are assigned.

## Alternatives considered

- Replacing cyclic history immediately could save more work. It also
  confounds storage quality with the loss of revised facts. Preserve
  the existing history during the first comparison.
- A single merged tokenizer and state table forces segment boundaries
  to decide how long evidence survives. Keep these choices independent
  until their interaction has been measured.

- Hand-set levels make update rates easy to budget but impose the temporal structure under investigation.
- A frozen table keeps facts addressable but loses the revised writes that subsequent groups consume.
- [Sharing feed-forward maps](2026-12-13-tul-shared-feed-forward-maps.md) addresses dense matrix cost.
  It does not determine how many unresolved predictions can remain useful.

## Acceptance criteria

1. Show that retaining more states improves held-out token loss or checkable multi-step behavior with
   fixed active work. Repeat the comparison at matched measured cost with the
   [decode controls](../testing/2026-12-13-tul-cost-per-emitted-token.md).
2. Show a benefit over matched revision controls. Measure which content changes a state's retention
   time and intervene on its later use. A range of update frequencies alone is insufficient.
3. Test transfer to unseen durations, reordered facts and multiple required outputs. Fit any proposed
   scaling relation on a subset of sizes and predict a withheld size. Report saturation and seed variation.

## Risks

Additional cells may buy retrieval capacity alone. A fixed head may always attend locally. Random
partitions mix heads with different read weights. None of those effects establishes learned temporal
abstraction. An inactive entry can also be required by a later cyclic read. Skipping its update may
change the algorithm, as the December freeze result warns. No new training is authorized by this note.
