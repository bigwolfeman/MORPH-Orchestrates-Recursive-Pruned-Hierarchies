"""CPU tests, small sizes. Run one file at a time: pytest -q test_toy.py"""
import json
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

import toy_data as D
from toy_model import ThoughtMapToy
from toy_model import SharedMap, ThoughtMap, simplex_maps
from toy_train import evaluate, flat_eval, make_eval_sets, make_free_eval_sets, run

CONF = Path(__file__).parent / "conf" / "config.yaml"


def cfg_for(arm: str, **over):
    c = OmegaConf.load(CONF)
    del c["hydra"], c["defaults"]
    base = dict(arm=arm, device="cpu", amp=False, batch_size=16, steps=20, log_every=10, warmup_steps=2,
                **{"model.d_model": 32, "model.n_heads": 2, "model.open_layers": 2, "model.head_dim": 16,
                   "model.tmap_dim": 16, "data.n_names": 16, "data.n_values": 16, "eval.rows": 64, "eval.batch": 32,
                   "eval.every": 10})
    base.update(over)
    return OmegaConf.merge(c, OmegaConf.from_dotlist([f"{k}={v}" for k, v in base.items()]))


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


V = D.Vocab(16, 16)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_generator_vs_simulator(n):
    b = D.make_batch(V, 200, n, gen(1), "cpu")
    assert b.tokens.shape == (200, n + 3, D.BLOCK)
    for i in range(200):
        ref = D.parse_row(b.tokens[i], V)
        assert ref["answer"] == b.answer[i].item()
        assert ref["walk"] == b.walk[i].item() and ref["walk"] >= 1
        assert ref["asked"] in ref["written"]
        assert ref["default"] == sorted(b.default_pair[i].tolist())
        prog = [tuple(x) for x in b.prog[i].tolist()]
        src, walk = D.simulate(prog, b.asked[i].item())
        assert src == b.source[i].item() and walk == b.walk[i].item()
        assert len(set(ref["entry_values"])) == 8


def test_block_layout():
    b = D.make_batch(V, 50, 2, gen(2), "cpu")
    t = b.tokens
    assert (t[:, :, 3::4][:, :-1][..., :-1] == V.COMMA).all() and (t[:, :-1, 31] == V.PERIOD).all()
    assert (t[:, 0, 1::4] == V.WAS).all() and (t[:, 1:3, 1::4] == V.TAKES).all() and (t[:, 3, 1::4] == V.HAD).all()
    assert (t[:, -1, :30] == V.PAD).all() and (t[:, -1, 30] == V.ASK).all()
    assert (t[:, -1, 31] == b.names.gather(1, b.asked[:, None])[:, 0]).all()
    d = t[:, 0, 2::4]                                                      # default values: 2 distinct, 4 each
    assert all(len(set(r)) == 2 and r.count(r[0]) == 4 for r in d.tolist())
    assert t.max() < V.size


def test_block_local_prelude():
    m = ThoughtMapToy(cfg_for("thought_map")).eval()
    b = D.make_batch(V, 8, 2, gen(3), "cpu")
    x0 = m.encode(b.tokens)
    t2 = b.tokens.clone()
    t2[:, 1, 5] = (t2[:, 1, 5] + 1) % V.n_names                           # change a token in program block 1
    x1 = m.encode(t2)
    assert not torch.allclose(x0[:, 1], x1[:, 1])
    for blk in (0, 2, 3, 4):
        assert torch.allclose(x0[:, blk], x1[:, blk], atol=1e-6)
    # earlier tokens of the changed block are causal-unaffected
    assert torch.allclose(x0[:, 1, :5], x1[:, 1, :5], atol=1e-6)
    # the open view DOES leak across blocks
    mo = ThoughtMapToy(cfg_for("open_view")).eval()
    assert not torch.allclose(mo.encode(b.tokens)[:, 3], mo.encode(t2)[:, 3])


def test_product_tree_matches_loop():
    from toy_model import ThoughtMap, _l2
    torch.manual_seed(0)
    a, s = _l2(torch.randn(3, 32, 8)), _l2(torch.randn(3, 32, 8))
    b = torch.rand(3, 32)
    u, v = ThoughtMap.factors(a, s, b)
    ref = torch.eye(8).expand(3, 8, 8)
    for t in range(32):
        ref = ref @ (torch.eye(8) + u[:, t, :, None] * v[:, t, None, :])
    assert torch.allclose(ThoughtMap.product_tree(u, v), ref, atol=1e-4)


def oracle_acc(arm, n, passes, rows=300, seed=7):
    m = ThoughtMapToy(cfg_for(arm))
    b = D.make_batch(V, rows, n, gen(seed), "cpu")
    out = m(b.tokens, passes)
    for p in out.values():
        assert torch.allclose(p.sum(-1), torch.ones(rows), atol=1e-4)
    return {p: (out[p].argmax(-1) == b.answer).float().mean().item() for p in passes}


def test_oracle_staircase():
    first = {1: 2, 2: 3, 4: 4}                                             # entry + program blocks back: 2 / 3 / 5
    for n, p_ok in first.items():
        acc = oracle_acc("oracle_keys", n, [1, 2, 3, 4, 5])
        assert acc[5] == 1.0
        for p in range(1, 6):
            if p >= p_ok:
                assert acc[p] == 1.0, (n, p, acc)
            else:
                assert acc[p] < 0.95, (n, p, acc)


def test_oracle_join_off_is_not_perfect():
    for n in (1, 2, 4):
        acc = oracle_acc("oracle_keys_join_off", n, [5])
        assert acc[5] < 0.5, (n, acc)


@pytest.mark.parametrize("arm", ["thought_map", "join_off", "no_map", "open_view", "shared_fixed",
                                 "shared_fixed_join_off", "shared_learned", "simplex_fixed",
                                 "shared_learned_clause", "shared_fixed_all", "shared_learned_bias"])
def test_distribution_sums_to_one(arm):
    m = ThoughtMapToy(cfg_for(arm)).eval()
    b = D.make_batch(V, 8, 2, gen(4), "cpu")
    out = m(b.tokens, [1, 3])
    for p in out.values():
        assert torch.allclose(p.sum(-1), torch.ones(8), atol=1e-5)
        assert (p >= 0).all()


ROUND3 = ["shared_learned_clause", "shared_fixed_all", "shared_learned_bias"]
NEW_ARMS = ["shared_fixed", "shared_fixed_join_off", "shared_learned", "simplex_fixed"] + ROUND3


@pytest.mark.parametrize("arm", ["thought_map", "join_off", "no_map", "open_view"] + NEW_ARMS)
def test_short_training_run(arm, tmp_path):
    cfg = cfg_for(arm)
    res = run(cfg, out_dir=tmp_path)
    assert (tmp_path / "results.json").exists()
    for n, d in res["final"]["loss"].items():
        assert all(torch.isfinite(torch.tensor(x)) for x in d.values())
    for n in (1, 2, 4):                                                    # the free-question eval keys exist
        assert res["final"]["n_free"][n] == 64 and all(torch.isfinite(torch.tensor(x))
                                                       for x in res["final"]["loss_free"][n].values())
    if arm in ("thought_map", "join_off") + tuple(NEW_ARMS):
        d = res["final"]["diag"][1]
        assert 0 <= d["gate_clause"] <= 1 and 0 <= d["gate_other"] <= 1 and d["key_overlap"] >= 0
    if arm in ("shared_learned", "shared_learned_clause", "shared_learned_bias"):
        d = res["final"]["diag"][1]
        assert 0 <= d["fetch_a_mass"] <= 1 and 0 <= d["fetch_s_mass"] <= 1
        flat = flat_eval(res["final"], "final")
        assert all(isinstance(v, (int, float)) for v in flat.values())
        json.dumps(res)
    if arm == "shared_learned_bias":
        fb = res["final"]["diag"][1]["fetch_bias"]
        assert len(fb) == 2 and all(len(r) == D.CLAUSES for r in fb)
        assert "final/fetch_bias_h1_o7_b1" in flat


def test_gradient_reaches_keys():
    m = ThoughtMapToy(cfg_for("thought_map"))
    b = D.make_batch(V, 16, 2, gen(5), "cpu")
    ThoughtMapToy.nll(m(b.tokens, [4])[4], b.answer).backward()
    for name in ("tmap.key_a.weight", "tmap.key_s.weight", "tmap.gate_head.bias", "head.q.weight"):
        g = dict(m.named_parameters())[name].grad
        assert g is not None and g.abs().sum() > 0, name


# ---------------------------------------------------------------- round 2: free questions

def test_free_share_zero_is_the_old_batch():
    # fingerprints taken from the round 1 generator (before free_share existed), V(16,16), B=64, seed 3
    want = {1: (901815810, 1541, 95, 237, 233), 2: (1344102671, 1460, 159, 218, 234),
            4: (2486245698, 1534, 221, 198, 234)}
    for n, w in want.items():
        for kw in ({}, {"free_share": 0.0}):
            b = D.make_batch(V, 64, n, gen(3), "cpu", **kw)
            ids = torch.arange(b.tokens.numel()).reshape(b.tokens.shape)
            got = ((b.tokens * ids).sum().item(), b.answer.sum().item(), b.walk.sum().item(), b.asked.sum().item(),
                   b.source.sum().item())
            assert got == w, (n, got)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_free_questions_vs_reference(n):
    b0 = D.make_batch(V, 300, n, gen(6), "cpu")
    b = D.make_batch(V, 300, n, gen(6), "cpu", free_share=0.5)
    for f in ("names", "entry", "prog", "default_pair"):                  # the old draws are untouched
        assert torch.equal(getattr(b, f), getattr(b0, f))
    free = b.walk == 0
    assert free.any() and (~free).any()
    assert torch.equal(b.asked[~free], b0.asked[~free])
    for i in range(300):
        ref = D.parse_row(b.tokens[i], V)
        assert ref["answer"] == b.answer[i].item() and ref["walk"] == b.walk[i].item()
        if free[i]:
            assert ref["asked"] not in ref["written"]
            assert ref["answer"] == ref["entry"][ref["asked"]]
            assert b.source[i] == b.asked[i] and b.answer[i] == b.entry[i, b.asked[i]]
            assert b.asked[i].item() not in {x for x, _ in b.prog[i].tolist()}
        else:
            assert ref["asked"] in ref["written"] and ref["walk"] >= 1


def test_free_share_one_without_unwritten_registers_asks_written():
    b = D.make_batch(V, 200, 4, gen(8), "cpu", free_share=1.0)           # 32 clauses: most rows write all 8
    written = torch.zeros(200, 8).scatter_(1, b.prog[..., 0], 1.0)
    has_free = written.sum(1) < 8
    assert has_free.any() and (~has_free).any()
    assert ((b.walk == 0) == has_free).all()


def test_free_eval_sets():
    cfg = cfg_for("no_map")
    free = make_free_eval_sets(cfg, "cpu")
    for n, batches in free.items():
        assert sum(len(b.answer) for b in batches) == 64
        for b in batches:
            assert (b.walk == 0).all() and torch.equal(b.source, b.asked)
            assert not (b.prog[..., 0] == b.asked[:, None]).any()
    assert torch.equal(make_eval_sets(cfg, "cpu")[1][0].tokens, make_eval_sets(cfg, "cpu")[1][0].tokens)


# ---------------------------------------------------------------- round 2: simplex maps, oracle, shared key wiring

def test_oracle_simplex_reads():
    for n, p_ok in {1: 2, 2: 3, 4: 4}.items():
        acc = oracle_acc("oracle_simplex", n, [1, 2, 3, 4, 5])
        for p in range(1, 6):
            if p >= p_ok:
                assert acc[p] == 1.0, (n, p, acc)
            else:
                assert acc[p] < 0.95, (n, p, acc)
    m = ThoughtMapToy(cfg_for("oracle_simplex"))
    for n in (1, 2, 4):                                                   # free questions read 1.0 at pass 1
        b = D.make_batch(V, 300, n, gen(9), "cpu", free_share=1.0)
        free = b.walk == 0
        assert free.sum() > 30
        assert (m(b.tokens, [1])[1].argmax(-1) == b.answer)[free].all()


def test_simplex_maps_column_stochastic():
    torch.manual_seed(1)
    a = torch.softmax(torch.randn(3, 5, 8, 6) * 3, -1)
    s = torch.softmax(torch.randn(3, 5, 8, 6) * 3, -1)
    b = torch.rand(3, 5, 8)
    A = simplex_maps(a, s, b)
    assert A.shape == (3, 5, 6, 6)
    G = A
    for d in (1, 2, 4):
        assert (G >= 0).all() and torch.allclose(G.sum(-2), torch.ones(3, 5, 6), atol=1e-5)
        G = ThoughtMap.join(G, d)
    D1 = simplex_maps(a[:, :, :1], s[:, :, :1], b[:, :, :1])              # C = 1 equals the single write
    k = 6
    ref = torch.eye(k) - b[:, :, 0, None, None] * torch.diag_embed(a[:, :, 0]) + b[:, :, 0, None, None] * (
        s[:, :, 0, :, None] * a[:, :, 0, None, :])
    assert torch.allclose(D1, ref, atol=1e-6)


def test_simplex_order_with_one_hot_keys():
    e = torch.eye(3)                                                      # clause 0: X(0) takes Y(1); clause 1: Z(2) takes X(0)
    a, s = e[[0, 2]][None], e[[1, 0]][None]
    G = simplex_maps(a, s, torch.ones(1, 2))[0]
    assert torch.allclose(G @ e[2], e[1]) and torch.allclose(G @ e[0], e[1]) and torch.allclose(G @ e[1], e[1])
    G2 = simplex_maps(a.flip(1), s.flip(1), torch.ones(1, 2))[0]          # reversed text order: Z takes the old X
    assert torch.allclose(G2 @ e[2], e[0])


def _patched(arm: str, tau: float | None = None):
    """A shared-key model whose prelude is replaced by hand: state = one-hot token id plus a flag on program blocks;
    key(one-hot name i) = the oracle's table row i, gate ~1 on program blocks and 0 elsewhere."""
    over = {"model.d_model": 48, "model.tmap_dim": 16}
    if tau is not None:
        over["model.simplex_tau"] = tau
    m = ThoughtMapToy(cfg_for(arm, **over))
    o = ThoughtMapToy(cfg_for("oracle_simplex" if m.arm["simplex"] else "oracle_keys"))
    flag = V.size

    def encode(tok):
        x = torch.nn.functional.one_hot(tok, 48).float()
        x[..., flag] = (tok[:, :, 1:2] == V.TAKES).float().expand(-1, -1, tok.shape[2])
        return x
    m.encode = encode
    with torch.no_grad():
        w = torch.zeros(16, 48)
        w[:, :V.n_names] = o.table.T * (50.0 if m.arm["simplex"] else 1.0)
        m.tmap.key.weight.copy_(w)
        m.tmap.gate_head.weight.zero_()
        m.tmap.gate_head.weight[0, flag] = 40.0
        m.tmap.gate_head.bias.fill_(-20.0)
    return m, o


@pytest.mark.parametrize("arm", ["shared_fixed", "simplex_fixed"])
@pytest.mark.parametrize("n", [1, 2, 4])
def test_shared_fixed_wiring_matches_oracle(arm, n):
    m, o = _patched(arm)
    b = D.make_batch(V, 12, n, gen(10), "cpu", free_share=0.3)
    x = m.encode(b.tokens)
    a, s, g, q = m._writes(x, b.tokens, x[:, -1, -1])
    oa = o.block_maps(*o._oracle_factors(b.tokens))                       # oracle maps: names from t-3 / t-1, order
    A = m.block_maps(a, s, g)
    assert torch.allclose(A, oa, atol=1e-4), (A - oa).abs().max()
    assert torch.allclose(q, o.table[b.tokens[:, -1, -1]], atol=1e-4)
    G, Go = m._scan(A, [5])[5], o._scan(oa, [5])[5]
    assert torch.allclose(G, Go, atol=1e-4)
    # reading u = G q lands on the source register's entry clause, as the oracle does
    u = torch.einsum("bij,bj->bi", G[:, -1], q)
    got = (u @ o.table.T).argmax(-1)                                      # the name whose entry clause holds the answer
    assert (got == b.names.gather(1, b.source[:, None])[:, 0]).all()


def test_shared_fixed_gate_is_closed_on_default_and_entry():
    m, _ = _patched("shared_fixed")
    b = D.make_batch(V, 4, 2, gen(11), "cpu")
    x = m.encode(b.tokens)
    _, _, g, _ = m._writes(x, b.tokens, x[:, -1, -1])
    assert (g[:, 1:3] > 0.99).all() and (g[:, [0, 3]] < 0.01).all()


# ---------------------------------------------------------------- round 2: gradients and fetch locality

@pytest.mark.parametrize("arm", NEW_ARMS)
def test_new_arms_gradient_reaches_everything(arm):
    m = ThoughtMapToy(cfg_for(arm))
    b = D.make_batch(V, 16, 2, gen(5), "cpu", free_share=0.3)
    loss = ThoughtMapToy.nll(m(b.tokens, [4])[4], b.answer)
    assert torch.isfinite(loss)
    loss.backward()
    names = ["tmap.key.weight", "tmap.gate_head.weight", "tmap.gate_head.bias", "head.kproj.weight", "head.o"]
    if arm in ("shared_learned", "shared_learned_clause", "shared_learned_bias"):
        names += ["tmap.fq.weight", "tmap.fk.weight"]
    if arm == "shared_learned_bias":
        names += ["tmap.fetch_bias"]
    params = dict(m.named_parameters())
    assert "head.q.weight" not in params                                  # one read key: no per-head query layer
    for name in names:
        g = params[name].grad
        assert g is not None and g.abs().sum() > 0, name


def test_shared_learned_fetch_is_block_local_and_causal():
    torch.manual_seed(2)
    sm = SharedMap(8, 4, -2.0, learned=True, simplex=False, tau=1.0, fetch_dim=8)
    with torch.no_grad():
        for p in (sm.fq.weight, sm.fk.weight, sm.key.weight, sm.gate_head.weight):
            p.normal_(std=1.0)
    x = torch.randn(2, 3, D.BLOCK, 8)
    valid = torch.ones(2, 3, D.BLOCK, dtype=torch.bool)
    a0, s0, b0 = sm.writes(x, valid)
    x2 = x.clone()
    x2[:, 1, 20:] += torch.randn(2, 12, 8)                                # later tokens of block 1
    x2[:, 2] += 1.0                                                       # another block
    a1, s1, b1 = sm.writes(x2, valid)
    for u0, u1 in ((a0, a1), (s0, s1), (b0, b1)):
        assert torch.allclose(u0[:, 1, :20], u1[:, 1, :20], atol=1e-6)    # causal: tokens before the change
        assert torch.allclose(u0[:, 0], u1[:, 0], atol=1e-6)              # block-local: block 0 untouched
        assert not torch.allclose(u0[:, 1, 25], u1[:, 1, 25])             # positive control
        assert not torch.allclose(u0[:, 2], u1[:, 2])
    x3 = x.clone()
    x3[:, 1, 5] += 3.0                                                    # an earlier token DOES move a later a_t
    assert not torch.allclose(a0[:, 1, 10], sm.writes(x3, valid)[0][:, 1, 10])
    pad = valid.clone()
    pad[:, 1, 3] = False                                                  # a PAD token j gets no weight from t != j
    x4 = x.clone()
    x4[:, 1, 3] += 5.0
    assert torch.allclose(sm.writes(x, pad)[0][:, 1, 10], sm.writes(x4, pad)[0][:, 1, 10], atol=1e-6)


# ---------------------------------------------------------------- round 3: fetch split

class ForcedGate(torch.nn.Module):
    """Gate logit +1e4 at clause-final tokens, -1e4 elsewhere (8 slots = clause layout: all +1e4)."""

    def forward(self, x):
        n = x.shape[-2]
        on = torch.ones(n, dtype=torch.bool) if n == D.CLAUSES else (torch.arange(n) % D.CLAUSE_LEN == D.CLAUSE_LEN - 1)
        return (on.float() * 2e4 - 1e4)[:, None].expand(*x.shape[:-1], 1)


def _round3_pair(arm_a, arm_b, seed=0):
    """Two models of different arms with the same weights wherever they share a name; random fetch weights."""
    torch.manual_seed(seed)
    ma, mb = ThoughtMapToy(cfg_for(arm_a)), ThoughtMapToy(cfg_for(arm_b))
    pa = dict(ma.named_parameters())
    with torch.no_grad():
        for n, p in pa.items():
            if n.startswith("tmap.") and not n.endswith("fetch_bias"):
                p.normal_(std=0.5)
        for n, p in mb.named_parameters():
            if n in pa:
                p.copy_(pa[n])
    return ma.eval(), mb.eval()


def _states(model, n=2, seed=3):
    b = D.make_batch(V, 6, n, gen(seed), "cpu")
    x = model.encode(b.tokens)
    return b, x, (b.tokens[:, :-1] != V.PAD)


def test_shared_fixed_all_offsets_match_shared_fixed():
    fa, fx = _round3_pair("shared_fixed_all", "shared_fixed")
    fa.tmap.gate_head, fx.tmap.gate_head = ForcedGate(), ForcedGate()
    b, x, valid = _states(fx)
    a, s, g = fa.tmap.writes(x[:, :-1], valid)
    ac, sc_, gc = fx.tmap.writes(x[:, :-1], valid)
    assert a.shape[2] == D.BLOCK and ac.shape[2] == D.CLAUSES
    assert (g[:, :, :D.CLAUSE_LEN - 1] == 0).all()
    assert torch.allclose(fa.block_maps(a, s, g), fx.block_maps(ac, sc_, gc), atol=1e-5)
    fin = slice(D.CLAUSE_LEN - 1, None, D.CLAUSE_LEN)                     # operand keys equal at clause-final tokens
    assert torch.allclose(a[:, :, fin], ac, atol=1e-6) and torch.allclose(s[:, :, fin], sc_, atol=1e-6)
    assert (g[:, :, fin] == 1).all() and (g[:, :, [t for t in range(D.BLOCK) if t % D.CLAUSE_LEN != 3]] == 0).all()
    assert torch.isfinite(a).all() and torch.isfinite(s).all()


def test_shared_fixed_all_blocks_early_tokens_and_stays_in_block():
    m = ThoughtMapToy(cfg_for("shared_fixed_all")).eval()
    with torch.no_grad():
        m.tmap.gate_head.bias.fill_(5.0)
    b, x, valid = _states(m)
    _, _, g = m.tmap.writes(x[:, :-1], valid)
    assert (g[:, :, :D.CLAUSE_LEN - 1] == 0).all() and (g[:, :, D.CLAUSE_LEN - 1:] > 0.99).all()
    a0, s0, _ = m.tmap.writes(x[:, :-1], valid)
    x2 = x.clone()
    x2[:, 0] += torch.randn_like(x2[:, 0])                                # block 0 changes; block 1 keys must not
    a1, s1, _ = m.tmap.writes(x2[:, :-1], valid)
    assert torch.allclose(a0[:, 1:], a1[:, 1:]) and torch.allclose(s0[:, 1:], s1[:, 1:])


def test_shared_learned_clause_is_shared_learned_at_clause_ends():
    lc, ln = _round3_pair("shared_learned_clause", "shared_learned")
    b, x, valid = _states(ln)
    a, s, g = lc.tmap.writes(x[:, :-1], valid)
    an, sn, gn = ln.tmap.writes(x[:, :-1], valid)
    assert a.shape[2] == D.CLAUSES and g.shape[2] == D.CLAUSES
    for c in range(D.CLAUSES):
        t = D.CLAUSE_LEN * c + D.CLAUSE_LEN - 1
        assert torch.allclose(a[:, :, c], an[:, :, t], atol=1e-6) and torch.allclose(s[:, :, c], sn[:, :, t], atol=1e-6)
        assert torch.allclose(g[:, :, c], gn[:, :, t], atol=1e-6)


def test_shared_learned_bias_zero_equals_shared_learned_and_large_bias_picks_offsets():
    lb, ln = _round3_pair("shared_learned_bias", "shared_learned")
    assert lb.tmap.fetch_bias.shape == (2, D.BLOCK) and (lb.tmap.fetch_bias == 0).all()
    b, x, valid = _states(ln)
    for u, v in zip(lb.tmap.writes(x[:, :-1], valid), ln.tmap.writes(x[:, :-1], valid)):
        assert torch.allclose(u, v, atol=1e-6)
    fixed = ThoughtMapToy(cfg_for("shared_fixed")).eval()
    fixed.tmap.key.load_state_dict(lb.tmap.key.state_dict())
    with torch.no_grad():
        lb.tmap.fetch_bias[0, D.CLAUSE_LEN - 1] = 1e3        # beats the random-weight scores (std 0.5 weights)
        lb.tmap.fetch_bias[1, 1] = 1e3
    a, s, _ = lb.tmap.writes(x[:, :-1], valid)
    af, sf, _ = fixed.tmap.writes(x[:, :-1], valid)
    fin = slice(D.CLAUSE_LEN - 1, None, D.CLAUSE_LEN)
    assert torch.allclose(a[:, :, fin], af, atol=1e-4) and torch.allclose(s[:, :, fin], sf, atol=1e-4)


def test_fetch_bias_only_for_its_arm_and_diag_keys():
    for arm in ("shared_learned", "shared_learned_clause", "shared_fixed_all", "shared_fixed"):
        assert "tmap.fetch_bias" not in dict(ThoughtMapToy(cfg_for(arm)).named_parameters())
    assert "tmap.fixed_all" not in dict(ThoughtMapToy(cfg_for("shared_fixed_all")).named_parameters())
    assert not any(n.startswith(("tmap.fq", "tmap.fk")) for n, _ in ThoughtMapToy(cfg_for("shared_fixed_all")).named_parameters())
    b = D.make_batch(V, 8, 2, gen(4), "cpu")
    for arm, keys in (("shared_fixed_all", set()), ("shared_learned", {"fetch_a_mass", "fetch_s_mass"}),
                      ("shared_learned_bias", {"fetch_a_mass", "fetch_s_mass", "fetch_bias"})):
        d = ThoughtMapToy(cfg_for(arm)).eval().diagnostics(b.tokens, b.prog)
        assert {"gate_clause", "gate_other", "key_overlap"} <= set(d) and keys <= set(d)
        assert not ({"fetch_a_mass", "fetch_s_mass", "fetch_bias"} - keys) & set(d)


def test_existing_arm_parameter_names_unchanged():
    def names(arm):
        return sorted(n for n, _ in ThoughtMapToy(cfg_for(arm)).named_parameters())
    fixed = names("shared_fixed")
    assert [n for n in fixed if n.startswith("tmap.")] == ["tmap.gate_head.bias", "tmap.gate_head.weight", "tmap.key.weight"]
    learned = names("shared_learned")
    assert [n for n in learned if n.startswith("tmap.")] == ["tmap.fk.weight", "tmap.fq.weight", "tmap.gate_head.bias",
                                                           "tmap.gate_head.weight", "tmap.key.weight"]
    assert [n for n in learned if not n.startswith("tmap.")] == [n for n in fixed if not n.startswith("tmap.")]
    assert len(fixed) == len(learned) - 2


# ---------------------------------------------------------------- round 4: own key as source, one fetch head

OWN = ("shared_own", "shared_own_bias")


class WriterGate(torch.nn.Module):
    """Gate logit +1e4 at the Y token of a clause (clause position 2), -1e4 elsewhere."""

    def forward(self, x):
        on = torch.arange(x.shape[-2]) % D.CLAUSE_LEN == D.CLAUSE_LEN - 2
        return (on.float() * 2e4 - 1e4)[:, None].expand(*x.shape[:-1], 1)


@pytest.mark.parametrize("arm", OWN)
def test_own_arms_gradients_and_pad_are_finite(arm):
    m = ThoughtMapToy(cfg_for(arm))
    b = D.make_batch(V, 16, 2, gen(6), "cpu", free_share=0.3)
    tok = b.tokens.clone()
    tok[:, 1, 7:] = V.PAD                                                 # a partly padded block
    tok[:, 2, :] = V.PAD                                                  # a block with no valid token at all
    probs = m(tok, [4])[4]
    assert torch.isfinite(probs).all()
    loss = ThoughtMapToy.nll(probs, b.answer)
    assert torch.isfinite(loss)
    loss.backward()
    names = ["tmap.key.weight", "tmap.gate_head.weight", "tmap.gate_head.bias", "tmap.fq.weight", "tmap.fk.weight",
             "head.kproj.weight", "head.o"] + (["tmap.fetch_bias"] if arm == "shared_own_bias" else [])
    params = dict(m.named_parameters())
    for name in names:
        g = params[name].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params.values())
    d = m.eval().diagnostics(b.tokens, b.prog)
    assert all(torch.isfinite(torch.tensor(v)).all() for v in d.values())


def test_shared_own_source_is_own_key_and_fetch_is_strictly_causal():
    m = ThoughtMapToy(cfg_for("shared_own")).eval()
    with torch.no_grad():
        for p in (m.tmap.fq.weight, m.tmap.fk.weight, m.tmap.key.weight):
            p.normal_(std=0.5)
        m.tmap.gate_head.bias.fill_(5.0)
    b, x, valid = _states(m)
    a, s, g = m.tmap.writes(x[:, :-1], valid)
    assert a.shape[2] == D.BLOCK and s.shape[2] == D.BLOCK and g.shape[2] == D.BLOCK
    own = x[:, :-1]
    assert torch.allclose(s, own @ m.tmap.key.weight.T / (own @ m.tmap.key.weight.T).norm(dim=-1, keepdim=True), atol=1e-5)
    w = m.tmap.fetch_weights(x[:, :-1], valid)                            # [B, M, 1, t, j]
    assert w.shape[2] == 1
    for t in range(1, D.BLOCK):
        assert (w[..., t, t:] == 0).all() and torch.allclose(w[..., t, :].sum(-1), torch.ones(1), atol=1e-5)
    assert (g[:, :, 0] == 0).all() and (g[:, :, 1:] > 0.99).all()
    assert torch.isfinite(a).all() and torch.allclose(a.norm(dim=-1), torch.ones(1), atol=1e-4)
    x2 = x.clone()
    x2[:, 1, 12] += 3.0                                                   # token 12 moves a_t only for t >= 12 (its own query)
    a2, s2, _ = m.tmap.writes(x2[:, :-1], valid)
    assert torch.allclose(a[:, 1, :12], a2[:, 1, :12], atol=1e-6) and not torch.allclose(a[:, 1, 12:], a2[:, 1, 12:])
    assert torch.allclose(s[:, 1, :12], s2[:, 1, :12], atol=1e-6)


def test_shared_own_bias_zero_equals_shared_own_and_large_bias_equals_shared_fixed():
    ob, on = _round3_pair("shared_own_bias", "shared_own")
    assert ob.tmap.fetch_bias.shape == (1, D.BLOCK) and (ob.tmap.fetch_bias == 0).all()
    b, x, valid = _states(on)
    for u, v in zip(ob.tmap.writes(x[:, :-1], valid), on.tmap.writes(x[:, :-1], valid)):
        assert torch.allclose(u, v, atol=1e-6)
    fixed = ThoughtMapToy(cfg_for("shared_fixed")).eval()
    fixed.tmap.key.load_state_dict(ob.tmap.key.state_dict())
    with torch.no_grad():
        ob.tmap.fetch_bias[0, D.CLAUSE_LEN - 2] = 1e3                     # the X token two back from the Y token
    ob.tmap.gate_head, fixed.tmap.gate_head = WriterGate(), ForcedGate()  # own: gate 1 at Y tokens; fixed: gate 1 on every clause slot
    a, s, g = ob.tmap.writes(x[:, :-1], valid)
    af, sf, gf = fixed.tmap.writes(x[:, :-1], valid)
    assert (g[:, :, D.CLAUSE_LEN - 2::D.CLAUSE_LEN] == 1).all() and g.sum() == g[:, :, D.CLAUSE_LEN - 2::D.CLAUSE_LEN].sum()
    Ao, Af = ob.block_maps(a, s, g), fixed.block_maps(af, sf, gf)
    assert torch.allclose(Ao, Af, atol=1e-4), (Ao - Af).abs().max()
    ys = slice(D.CLAUSE_LEN - 2, None, D.CLAUSE_LEN)
    assert torch.allclose(a[:, :, ys], af, atol=1e-4) and torch.allclose(s[:, :, ys], sf, atol=1e-4)


def test_own_arms_parameter_regression_and_diag_keys():
    def tm(arm):
        return {n: p.shape for n, p in ThoughtMapToy(cfg_for(arm)).named_parameters() if n.startswith("tmap.")}
    fd = int(OmegaConf.load(CONF).model.fetch_dim)
    own, learned = tm("shared_own"), tm("shared_learned")
    assert "tmap.fetch_bias" not in own
    assert own["tmap.fq.weight"][0] == fd and own["tmap.fk.weight"][0] == fd and learned["tmap.fq.weight"][0] == 2 * fd
    assert tm("shared_own_bias")["tmap.fetch_bias"] == (1, D.BLOCK) and tm("shared_learned_bias")["tmap.fetch_bias"] == (2, D.BLOCK)
    assert sorted(tm("shared_learned")) == ["tmap.fk.weight", "tmap.fq.weight", "tmap.gate_head.bias", "tmap.gate_head.weight", "tmap.key.weight"]
    assert sorted(tm("shared_learned_bias")) == sorted(list(tm("shared_learned")) + ["tmap.fetch_bias"])
    assert sorted(tm("shared_fixed")) == ["tmap.gate_head.bias", "tmap.gate_head.weight", "tmap.key.weight"]
    b = D.make_batch(V, 8, 2, gen(4), "cpu")
    d = ThoughtMapToy(cfg_for("shared_own_bias")).eval().diagnostics(b.tokens, b.prog)
    assert {"gate_clause", "gate_other", "key_overlap", "fetch_a_mass", "fetch_bias"} <= set(d) and "fetch_s_mass" not in d
    assert len(d["fetch_bias"]) == 1 and len(d["fetch_bias"][0]) == D.CLAUSES
    d = ThoughtMapToy(cfg_for("shared_own")).eval().diagnostics(b.tokens, b.prog)
    assert "fetch_bias" not in d and "fetch_s_mass" not in d and "fetch_a_mass" in d


def test_own_bias_has_no_decay_group_only_for_its_arm():
    cfg = cfg_for("shared_own_bias", steps=2, **{"eval.blocks": "[1]"})
    res = run(cfg)                                                        # trains 2 steps through the grouped optimizer
    assert res["n_params"] > 0
