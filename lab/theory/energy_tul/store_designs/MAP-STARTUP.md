# Map start-up: which gradients exist at the start

Lean file: `lab/theory/tul_exploration/TulExploration/Energy/MapStartup.lean`,
namespace `TulExploration.MapStartup`. 42 theorems. All depend only on
`[propext, Classical.choice, Quot.sound]`. No `sorry`.

Build (one core), 2026-11-24:

```sh
export PATH=$HOME/.elan/bin:$PATH
nice -n 19 taskset -c 14 env LEAN_NUM_THREADS=1 lake build TulExploration.Energy.MapStartup
# last line: Build completed successfully (8561 jobs).   (no warnings from MapStartup.lean)
```

## The model

One write is `C = I + b (s - a) aᵀ`. A block is an ordered product of writes (first write on
the left, as in `StoreDesigns.spanMap`). A read is `u = M q`. The map head gives
`p_map = softmax(β u·c_j)`. The output is `p = m p_map + (1 - m) p_plain`. The loss is
`L = -log p(y)`.

Two names are used everywhere:

- `w = m p_map(y) / p(y)`, the map's responsibility for `y` (`resp` in Lean).
- `cbar = c_y - Σ_j p_map(j) c_j`, the centred answer key (`cbar` in Lean).

Every gradient below is an exact `HasDerivAt` statement. A vector gradient `g` is stated as
"the derivative along direction `v` is `g · v`". This is the ambient gradient, before any key
normalisation. Unit keys are NOT needed for items 1a, 1b and 1d. Only `selection_lower` uses
unit norms.

## Item 1: theorems

### 1a. The mix share and the common weight

- `hasDerivAt_loss`: along any path `u(t)`, `dL/dt = -w β (u' · cbar)`. Every map-side
  gradient is this formula with a different `u'`, so every one carries the factor `w`.
- `resp_bounds`: `0 ≤ w ≤ m / ((1 - m) p_plain(y))` for `0 ≤ m < 1`, `p_plain(y) > 0`.
- `resp_tendsto_zero`: `w → 0` as `m → 0`.
- `grad_mix`: `∂L/∂m = -(p_map(y) - p_plain(y)) / p(y)`. Gradient descent raises `m` only if
  the map head already beats the plain head on `y`.

A point the algebra adds. At `b = 0` the read is `u = q`, so `p_map` is a "read-key head":
softmax of `β q·c_j`. At the start, `m` grows only if the read key ALONE predicts `y` better
than the plain head. No write takes part in that test.

### 1b. The write gate

- `grad_gate_one`: one write, `∂L/∂b = -w β (a·q) ((s - a)·cbar)`. Confirmed as stated.
- `grad_gate_one_orth`: if `a·q = 0`, the gate's gradient is exactly 0, for every `b`, `s`,
  `m`, `β`.

The other one-write gradients:

| parameter | exact gradient | Lean |
|---|---|---|
| write key `a` | `-w β b [((s-a)·cbar) q - (a·q) cbar]` | `grad_writeKey_one` |
| source key `s` | `-w β b (a·q) cbar` | `grad_sourceKey_one` |
| read key `q` | `-w β [cbar + b ((s-a)·cbar) a]` | `grad_readKey_one` |

The block versions (`grad_gate`, `grad_writeKey`, `grad_sourceKey`, `grad_readKey`) hold
for one write at ANY position, with the writes before it as `Lm` and after it as `Rm`.

The read key's gradient has a part with no gate in it: `-w β cbar`. At the start this part
pushes `q` straight at the answer key. That is a bypass: it trains the read key to name the
answer by itself. The part that turns `q` toward the write key `a` carries `b`.

### 1c. The common part

Setting: a unit direction `e`, and every key is `α e + (own part ⟂ e)`.

- `pmap_add_common`, `cbar_add_common`, `resp_add_common`, `loss_add_common`: adding one
  vector to every candidate key changes nothing on the candidate side. Softmax ignores the
  common logit shift, and the common part cancels in `c_y - Σ p_j c_j` because `Σ p_j = 1`.
- `dot_common`: `a·q = α² + a'·q'`. Also `s - a = s' - a'` (the common part cancels).
- `read_logit_common`: `u·c'_j = q'·c'_j + b (α² + a'·q') ((s' - a')·c'_j)`.
- `grad_gate_common`: `∂L/∂b = -w β (α² + a'·q') ((s' - a')·cbar')`, with `w` and `cbar'`
  computed from the own parts of the candidates.
- `selection_nonmatch`: if `a' ⟂ q'`, `a·q = α²` exactly. A matching write (`a' = q'`, unit
  keys) gives `a·q = 1`. So the selection ratio of an orthogonal-part writer to the right
  writer is exactly `α²`.
- `selection_lower`: for unit keys, EVERY writer has `a·q ≥ 2α² - 1`.

What the algebra supports, exactly:

1. The common part enters the forward pass and the gate gradient through ONE number, the
   selection scalar `a·q = α² + a'·q'`. It never enters the candidate side.
2. With `α² → 1` every writer's selection scalar is near 1. The contrast between the right
   writer and an orthogonal-part writer is `1 - α²`. Wrong writers also WRITE with strength
   about `α²` in the forward pass, so they corrupt the read.
3. Removing `e` (whitening, or a spread term that kills the shared mean) sets the contrast to
   1 and does not change the candidate side. This is the algebraic reason a spread term on the
   keys the map uses repairs the read.

What it does NOT support: "the wrong writer's gate gradient has the same sign". Its sign is set
by its own `(s' - a')·cbar'`, which can have either sign. Only the size of the selection factor
is shared.

### 1d. Several writes

- `grad_gate_block`: for write `t` in a block of any length,
  `∂L/∂b_t = -w β (a_t · P_{>t} q) ((P_{<t} (s_t - a_t))·cbar)`. This is exact at every gate
  value, so the first-order form at gates `ε` is this with `P = I + O(ε)`.
- `grad_gate_at_zero`: with all gates 0, `∂L/∂b_t = -w β (a_t·q) ((s_t - a_t)·cbar)` at
  `u = q`. Yes, at `ε → 0` the gradient still depends on `a_t·q`. That factor picks the writer.

Two hops: `u = C₂ C₁ q`, the answer needs `a₂` to match `s₁`, and `a₂ ⟂ q`.

- `two_hop_gate`: `∂L/∂b₂ = -w β b₁ (a₁·q) (a₂·(s₁ - a₁)) ((s₂ - a₂)·cbar)`, exact.
- `two_hop_gate_zero`: at `b₁ = 0` it is exactly 0, for every `b₂`. Confirmed.
- `two_hop_first_gate`: `∂L/∂b₁ = -w β (a₁·q) [((s₁ - a₁)·cbar) + b₂ (a₂·(s₁ - a₁))
  ((s₂ - a₂)·cbar)]`. The `ε⁰` term only sees the intermediate key `s₁`, not the chain.
- `two_hop_source2`: the gradient on `s₂` carries `b₂ b₁`.
- `two_hop_writeKey2`: the gradient on `a₂` has a part toward `q` that carries only `b₂`
  (a one-hop shortcut), and a part toward `s₁` (the chain) that carries `b₂ b₁`.
- `two_hop_first_source`: the gradient on `s₁` has a part toward the answer key that carries
  only `b₁` (a shortcut), and a part toward `a₂` (the chain) that carries `b₁ b₂`.

So "each part is useless until the others work" is exact for every CHAIN direction. It is
false for the SHORTCUT directions: those are one order lower and get gradient first.

### 1e. Read designs

The read designs differ only in how `q` is made, so they inherit `grad_readKey`.

- (i) own-state read: `q` is the state's own key. The gradient into `q` is
  `grad_readKey_one`. Bypass `O(m)`, toward-the-name part `O(m ε)`.
- (ii) softmax fetch, `q = Σ_i softmax(r)_i k_i`. `hasDerivAt_fetch`: `∂q/∂r_i = w_i (k_i - q)`.
  `grad_fetch_score_one`: `∂L/∂r_i = -w β w_i [cbar·(k_i - q) + b ((s - a)·cbar) (a·(k_i - q))]`.
  The term that teaches "fetch the token whose key matches the write key" is the second one.
  It carries `b`. At uniform scores `w_i = 1/T`.
- (iii) running key, `r_t = d (1 - g_t) r_{t-1} + g_t k_t`, `r_0 = 0`, `q = r_T / |r_T|`.
  NOT MACHINE CHECKED. Paper derivation: `∂r_T/∂g_t = Π_{s>t} d(1 - g_s) (k_t - d r_{t-1})`.
  With all `g = γ` small, `r_T ≈ γ ρ`, `ρ = Σ_s d^{T-s} k_s`, and
  `∂q/∂g_t ≈ (1/γ) d^{T-t} (I - q qᵀ) k_t / |ρ|`. The normalisation adds a `1/γ`, so use log
  gates: `∂L/∂log g_t ≈ d^{T-t} / |ρ| · g_q·(I - q qᵀ) k_t`, with `g_q` from
  `grad_readKey_one`. Bypass part `O(m)`, name part `O(m ε)`, both independent of `γ`, and the
  name part decays with `d^{T-t}`. A finite-difference check (numpy, `k = 16`, `T = 6`) gave
  name-part / `(m b)` constant across `m, b ∈ {1e-2, 1e-3}` and `γ ∈ {1e-2, 1e-3}`.

Two-hop with design (ii): from `grad_fetch_score` with `M = C₂ C₁` and `vecMul_keyWrite` twice,
the coefficient of `a₁·(k_i - q)` is `b₁ [((s₁ - a₁)·cbar) + b₂ ((s₂ - a₂)·cbar) (a₂·(s₁ - a₁))]`.
The chain part carries `b₁ b₂`. This expansion is algebra on proved theorems, not a separate
Lean statement.

## The start-up table

Start point: `m` small (so `w = O(m)` by `resp_bounds`), all gates `ε` small, keys generic.

One-hop question (the right writer has `a = name key`, `s = answer key`):

| parameter | (i) own-state read | (ii) softmax fetch | (iii) running key | Lean |
|---|---|---|---|---|
| write gate `b_t` | `O(m ε⁰)` times `a_t·q` (at init `q` is not the name's key, so this factor is a random overlap) | `O(m ε⁰)` times `a_t·q̄` (about `1/T` plus the common part) | `O(m ε⁰)` times `a_t·q̂` (name weight about `d^{T-t}`) | `grad_gate_one`, `grad_gate_at_zero`, `grad_gate_one_orth` |
| write key `a_t` | `O(m ε)` | `O(m ε)` | `O(m ε)` | `grad_writeKey_one` |
| source key `s_t` | `O(m ε)` | `O(m ε)` | `O(m ε)` | `grad_sourceKey_one` |
| read / selector: bypass toward answer key | `O(m)` | `O(m)·w_i` | `O(m)` per `log g_t` | `grad_readKey_one`, `grad_fetch_score_one`, (iii) paper |
| read / selector: toward the name (write key) | `O(m ε)` | `O(m ε)·w_i` | `O(m ε)` per `log g_t` | same |
| mix share `m` | `O(1)`, sign of `p_map(y) - p_plain(y)` | same | same | `grad_mix` |

Two-hop question (`a₂ ⟂ q`):

| parameter | entry at the start | Lean |
|---|---|---|
| second-hop gate `b₂` | zero at `b₁ = 0`; `O(m ε)` at `b₁ = ε` | `two_hop_gate`, `two_hop_gate_zero` |
| first-hop gate `b₁` | `O(m ε⁰)` term blind to the chain, plus chain term `O(m ε)` | `two_hop_first_gate` |
| second-hop write key `a₂` | shortcut toward `q`: `O(m ε)`; chain toward `s₁`: `O(m ε²)` | `two_hop_writeKey2` |
| second-hop source key `s₂` | `O(m ε²)` | `two_hop_source2` |
| first-hop source key `s₁` | shortcut toward answer: `O(m ε)`; chain toward `a₂`: `O(m ε²)` | `two_hop_first_source` |
| first-hop write key `a₁` | `O(m ε)`; chain part `O(m ε²)` | follows from `grad_writeKey` with `Lm = C₂`; no separate theorem |
| read selector toward the name, design (ii) | `O(m ε)` term set by the intermediate key, chain part `O(m ε²)` | algebra on `grad_fetch_score` |
| mix share `m` | `O(1)` | `grad_mix` |

The reading: at the start the cheapest moves are the bypasses (read key or selector straight at
the answer, `O(m)`) and the mix share (`O(1)`). Every move that builds the map itself is at
least `O(m ε)`, and every chain move for two hops is `O(m ε²)`.

## Item 2: what a slot must receive

Model: a block is a pointer map `f : Fin R → Fin R`, matrix `ptrMat f` (from
`ThoughtAlgebra.lean`). A read with query `q` is `qᵀ G`.

- `read_basis`: a basis-key read returns one register's pointer, `e_zᵀ G = e_{f z}`.
- `read_blind`: a read is blind to every register outside its query's support.
- `support_collision`: if the query misses one register and `R ≥ 2`, two different maps give
  the same read. `single_key_collision`: so does any single key.
- `equal_weight_collision`, `two_key_superposition_collision`: a query that weighs registers
  `i` and `j` equally cannot tell the identity from the swap of `i` and `j`. The read is the sum
  of sources and loses which register got which.
- `weighted_read_injective`: REFUTES the general superposition claim. With UNEQUAL weights
  `q_i = R^i`, one read is injective on all `R^R` maps, in exact arithmetic.
- `all_reads_determine`: the `R` basis reads determine the map.
- `codeProj_injective`: over the reals, counting gives NO bound. One linear number,
  `P(G) = Σ_{ij} j R^i G_ij`, is injective on block maps.
- `linear_decoder_dim`: if a linear `P` to `ℝ^d` has a LINEAR decoder that returns every
  block map, then `d ≥ R(R-1) + 1`.
- `linear_decoder_tight`: `d = R(R-1) + 1` is reached (the entries off column 0, plus one
  row sum).

Why the injective low-dimensional codes do not help: their decoders are not linear, and they
need about `R log₂ R` bits of precision in one number (the codes are integers in `[0, R^R)`).
This precision remark is not a theorem.

Answer to the practical question. The algebra supports (2), `R` reads with learned queries.
It gives `R²` numbers, `R - 1` over the linear-decodable minimum, and it decodes row by row.
Option (3) is the same thing only if `d ≥ R(R-1) + 1` and the decoder is linear. Option (1)
fails as soon as the next span depends on two registers, unless the query weights them
unequally, and that needs the fragile precision above.

## Changed or refuted statements

1. Item 2a, superposition: true for EQUAL weights, false for unequal weights
   (`weighted_read_injective`).
2. Item 2c: the bound is `R(R-1) + 1` for a linear decoder, not `R(R-1)`. The `+1` is the row
   sum that a linear (not affine) decoder needs to rebuild column 0. With an affine decoder
   `R(R-1)` would be the count (paper, not checked).
3. Item 1c: "nearly the same sign" is not implied. Only the selection factor is shared.
4. Item 1d: "zero at first order" holds for the second hop's gate and every chain direction.
   The second hop's write key and the first hop's source key get `O(m ε)` gradients toward
   SHORTCUTS, and the read key gets an `O(m)` bypass at `b = 0`.
5. All gradient theorems assume `p(y) > 0`. This always holds for `m ∈ (0, 1)` and
   `p_plain(y) > 0`.

## Not proved

- Design (iii) of item 1e (running key): paper only.
- Expansions marked "algebra on proved theorems" (the first-hop write key in two hops, the
  two-hop fetch selector).
- The affine-decoder count and the precision remark in item 2.
- Anything about what gradient descent does over many steps.
