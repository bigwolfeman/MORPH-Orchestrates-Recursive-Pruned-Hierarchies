# Store designs for the thought map: decision table (2026-11-23)

Formal pass by a Fable subagent on Wolfe's word. Lean: `lab/theory/tul_exploration/TulExploration/Energy/StoreDesigns.lean`
(no `sorry`; 24 axiom prints, none with `sorryAx`). Scripts and logs: this folder. Z3 was not installed; finite
questions were done by exact enumeration.

Evidence tags: **L** Lean. **E** exact enumeration. **N** float64 numerics. **H** hand argument, not machine checked.
"old" = a theorem of `ThoughtAlgebra.lean`, `Hierarchy.lean` or `Anchors.lean`.

A store is (state, start state, write of one token). The store of a span is the fold from the start state, built
in isolation. "Joinable" means one rule `j` with `store(u ++ v) = j(store u, store v)` on the same state type.

## Three results that matter most

- **Only a store that keeps its own transition can join.** `joinable_iff_transition` (L): a join exists iff two
  spans with the same isolated store act the same way on every earlier store. For every design the joinable
  object is the span's transition map, not the state it leaves behind.
- **The key-to-key delta map is exact with orthonormal keys and can GROW when keys overlap.** It is also a Titans
  step on a linear memory trained on its own read (`selfTarget_step_eq_keyWrite`, L).
- **A scan with per-slot depths can skip a span in the middle**, not only shorten the product (E).

## Table

| # | Design | Join at fixed size | Late-call | Blur | Causal | Order |
|---|---|---|---|---|---|---|
| 1 | Slot link table | PROVED (size grows with the slot list) | PROVED | PROVED, errors add | PROVED | PROVED |
| 2 | Key-to-key delta map (built) | PROVED | PROVED if written keys <= k, REFUTED above | "errors add" REFUTED for overlapping keys | PROVED | PROVED |
| 3a | Key-to-value, Hebbian | PROVED (join is a sum) | REFUTED (writes commute) | PROVED (old) | PROVED | REFUTED |
| 3b | Key-to-value delta rule, memory alone | REFUTED | REFUTED (last-writer table) | n/a | PROVED | half |
| 3c | Delta rule as the pair (A, B) | PROVED (old) | REFUTED | PROVED (old), n^2 | PROVED | half |
| 4 | Gated delta | as 3b / 3c | REFUTED at full erase, OPEN at partial | OPEN | PROVED | as 3b |
| 5a | Linear SSM, diagonal | state REFUTED, pair PROVED | REFUTED at bounded precision | n/a | PROVED | REFUTED |
| 5b | Linear SSM, full matrix | state REFUTED, pair PROVED | reduces to row 2 | as row 2 | PROVED | as row 2 |
| 6a | Titans, linear memory | weights REFUTED, pair PROVED | raw target REFUTED; self target = row 2 | as 3c or 2 | PROVED | as 3b or 2 |
| 6b | Titans, nonlinear memory | weights REFUTED; bounded-degree class REFUTED; general OPEN | OPEN | OPEN | PROVED | OPEN |
| 7a | Simplex-key map (new) | PROVED | PROVED if items <= m | PROVED, errors add, no growth | PROVED | PROVED |
| 7b | Low-rank form of row 2 | REFUTED at fixed rank (it is an item list) | as row 2 | as row 2 | PROVED | PROVED |

Key statements behind the cells:
- Hebbian and the raw-value delta rule fail the task on one witness: `Z takes X, X takes Y` against
  `X takes Y, Z takes X` (`commuting_store_fails_late_call`, `lastWriter_fails`, L). A store whose written value is
  a raw value loses read-before-write.
- `gatedDelta_not_joinable` (L): a write of the value the empty memory already predicts leaves it empty and still
  erases earlier content, so the memory alone cannot join.
- `titansStep_affine` (L): the Titans step on a linear memory with decay is `W -> W A + B`, the gated delta rule.
  For the smallest memory that is nonlinear in its weights, n gradient steps compose to degree 3^n
  (`compAll_natDegree`, `no_bounded_degree_class`, L): no bounded-degree class holds the transitions. Nothing is
  proved for a real hidden layer.
- `spanMap_read` (L): with orthonormal keys and gate 1, `G e_z = e_(source of z)` for every copy program (also
  66,430 exhaustive programs, E). `two_way_read_needs_dim` (L): items that a linear read must tell apart are
  linearly independent, so they number at most k.
- Diagonal SSM: `diag_ssm_fails_rotation` (L). The rotation `T takes A, A takes B, B takes C, C takes T` has a
  different map after three runs; a diagonal store with finitely many values per channel cannot tell.
- Simplex-key map: softmax keys over m codes, write `(1 - b alpha_i) e_i + b alpha_i sigma`. Row-stochastic for
  every address, source and gate (`simplexWrite_rowStochastic`, L); errors add for every bracketing
  (`simplex_error_adds`, L).

## Blur numbers for the key-to-key delta map (N)

- Growth witness: three unit keys with pairwise inner product -c, block `0 takes 1, 1 takes 2, 2 takes 0`, has an
  eigenvalue -(1 + 3c). At c = 0.05 the read error is 1.8 after 10 blocks and 54 after 32. A random search at
  k = 64 found an 8-clause block with spectral radius 1.86. Positive equal overlaps showed no growth.
- Random unit keys, random programs: error about (0.7 to 1.2) sqrt(n / k), nearly free of the item count.
  Accuracy at n = 32 rules: k = 64: 0.94 to 0.97; k = 128: 0.98 to 1.00; k = 256: 1.00. Rule of thumb for
  unlearned keys: k about 4n for 98 %, 8n for 100 %. Learned orthonormal keys need only k >= distinct written keys.
- Hand-set oracle with RANDOM keys at k = 64: 0.998 at 8 clauses, 0.937 at 32. Several documents in one product
  (32 clauses each): 0.95 / 0.95 / 0.90 / 0.74 for 1 / 2 / 4 / 6 documents. A trained arm above these lines has
  learned near-orthogonal keys.

## Cost

| Design | State | Write | Join |
|---|---|---|---|
| 1 | S^2 | S | S^3 dense, S^2 hard |
| 2, 7a | k^2 (m^2) | k^2 | k^3 |
| 3c, 4 | d_k^2 + d_v d_k | same | d_k^3 + d_v d_k^2 |
| 5a pair | 2d | d | d |
| 6a with momentum | 4 d_k^2 + 2 d_v d_k | same | 8 d_k^3 |
| 6b | weights | forward + backward | none known, n serial steps |

ceil(log2 n) joins on the critical path for every joinable row. At k = 64 a join is 262k multiply-adds; at
k = 256 it is 16.8M.

## Errors found in the built design (row 2)

1. **The scan with per-slot depths can skip a span.** Depths [1,1,1,1,4] give slot 4 the spans [0, 2, 3, 4]. With
   independent clamped Poisson(6) depths in [1, 8] and 9 slots, 6.7 % of last-slot maps skip a span. A fixed eval
   depth is exact. Fix: join at pass t only if the neighbour ran pass t - 1, or draw one depth per row.
2. **The write is not stochastic when keys overlap**, so a block can grow. Cyclic programs show it; random ones
   do not.
3. **Exactness needs a_x = s_x = q_x as vectors.** The code makes the write key, the source key and the question
   key with three separate projections. If a_x . s_x = c < 1, a residue sqrt(1 - c^2) stays on the old key at each
   hop (H). A load on learning; the orthonormal tests hide it.
4. **Capacity counts rules in the product, not registers.** The product holds every span of the window, earlier
   documents included.
5. Checked and correct: product order, join order, the read `G q`, the product tree, a read of a key never
   written, `X takes X`.

Corrections to the orchestrator's guesses: "the output type is not the input type" is NOT why value stores fail
(Hebbian joins; the failure is that the isolated store loses the transition). "Nonlinear Titans leaves the
fixed-size class" holds in the bounded-degree sense only.

## Ranking for a GPU run

1. Key-to-key delta map (built). Add arms at k = 8 (exact possible, no slack) and k = 4 (exactness impossible).
2. Simplex-key map: same join, same cost, cannot grow. The safe form where keys must overlap (web text).
3. Slot link table: the item-list ceiling that already works.

Not worth GPU as thought maps: Hebbian, raw-value delta, gated delta, raw-target Titans (refuted on the task);
diagonal SSM (refuted at bounded precision); full SSM and self-target Titans (row 2 under other names);
nonlinear Titans (no join known).

## Not verified

The scan is checked by enumeration (S <= 64, T <= 8), not in Lean. Hand arguments only: the (1 + 2 eps)^n bound,
the momentum pair, the residue claim, the rank claim, the unbounded-precision SSM remark. Growth numbers are
float64. Nothing here says what training learns.
