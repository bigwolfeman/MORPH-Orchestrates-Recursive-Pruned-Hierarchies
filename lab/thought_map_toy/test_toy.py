"""CPU tests, small sizes. Run one file at a time: pytest -q test_toy.py"""
import math
import json
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

import toy_data as D
from toy_model import ThoughtMapToy
from toy_model import SharedMap, ThoughtMap, _l2, contribution_weights, excitation, gate_hinge, simplex_maps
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


# ---------------------------------------------------------------- round 5: ask_tail, read fetch, running key

RUN = ("shared_run", "shared_run_spread", "shared_run_size")
ROUND5 = ("shared_own_bias_readfetch",) + RUN
STEP0_SHARED_OWN_BIAS = 5.829118728637695                              # captured from the code before round 5 (seed 0, gen 5, n 2, pass 4)


def test_ask_tail_zero_is_the_old_batch_and_tail_layout():
    for n in (1, 2, 4):
        b0, b1 = D.make_batch(V, 64, n, gen(3), "cpu"), D.make_batch(V, 64, n, gen(3), "cpu", ask_tail=0)
        for f in b0.__dict__:
            if torch.is_tensor(getattr(b0, f)):
                assert torch.equal(getattr(b0, f), getattr(b1, f)), f
    with pytest.raises(ValueError):
        D.make_batch(V, 4, 1, gen(3), "cpu", ask_tail=4)
    for at in (1, 2, 3):                                               # old draws untouched, only the question block moves
        b0, b = D.make_batch(V, 50, 2, gen(3), "cpu"), D.make_batch(V, 50, 2, gen(3), "cpu", ask_tail=at)
        assert torch.equal(b0.tokens[:, :-1], b.tokens[:, :-1]) and torch.equal(b0.answer, b.answer)
    b = D.make_batch(V, 50, 2, gen(2), "cpu", ask_tail=3)
    q = b.tokens[:, -1]
    assert (q[:, :27] == V.PAD).all() and (q[:, 27] == V.ASK).all()
    assert (q[:, 28] == b.names.gather(1, b.asked[:, None])[:, 0]).all()
    assert (q[:, 29] == V.HAD).all() and (q[:, 30] == V.WAS).all() and (q[:, 31] == V.PERIOD).all()
    b2 = D.make_batch(V, 50, 2, gen(2), "cpu", ask_tail=2)
    assert (b2.tokens[:, -1, 30:] == torch.tensor([V.HAD, V.WAS])).all() and (b2.tokens[:, -1, :28] == V.PAD).all()
    assert (b2.tokens[:, -1, 28] == V.ASK).all()
    for i in range(50):
        ref = D.parse_row(b.tokens[i], V)
        assert ref["answer"] == b.answer[i].item() and ref["walk"] == b.walk[i].item() and ref["asked"] == q[i, 28].item()
        D.parse_row(b2.tokens[i], V)
    bad = b.tokens[0].clone()
    bad[-1, 31] = V.COMMA
    with pytest.raises(AssertionError):
        D.parse_row(bad, V)


def test_oracle_with_ask_tail_still_reads_one():
    m = ThoughtMapToy(cfg_for("oracle_keys", **{"data.ask_tail": 3}))
    for n, p_ok in {1: 2, 2: 3, 4: 4}.items():
        b = D.make_batch(V, 300, n, gen(7), "cpu", ask_tail=3)
        out = m(b.tokens, [p_ok, 5])
        for p in (p_ok, 5):
            assert (out[p].argmax(-1) == b.answer).float().mean().item() == 1.0, (n, p)


def test_step0_loss_of_an_old_arm_is_unchanged():
    torch.manual_seed(0)
    m = ThoughtMapToy(cfg_for("shared_own_bias"))
    b = D.make_batch(V, 16, 2, gen(5), "cpu")
    with torch.no_grad():
        assert abs(ThoughtMapToy.nll(m(b.tokens, [4])[4], b.answer).item() - STEP0_SHARED_OWN_BIAS) < 1e-4


def _run_map(spread=False, size=False, d=32, k=8, seed=0, half_life=8.0):
    torch.manual_seed(seed)
    hl = [1.0 * 16.0 ** (i / (k - 1)) for i in range(k)] if spread else [half_life] * k
    sm = SharedMap(d, k, -2.0, learned=False, simplex=False, tau=1.0, fetch_dim=8, half_lives=hl, run_gate_bias=-2.0, size_write=size)
    with torch.no_grad():
        sm.key.weight.normal_(std=1.0)
        sm.state_gate.weight.normal_(std=1.0)
        sm.gate_head.weight.normal_(std=1.0)
    return sm


def test_running_decays():
    one, spr = _run_map(), _run_map(spread=True)
    assert torch.allclose(one.decay, torch.full((8,), 2 ** (-1 / 8)))
    assert abs(spr.decay[0].item() - 0.5) < 1e-6 and abs(spr.decay[-1].item() - 2 ** (-1 / 16)) < 1e-6
    assert (spr.decay[1:] > spr.decay[:-1]).all() and not any(p is one.decay for p in one.parameters())
    from toy_model import run_half_lives
    cfg = cfg_for("shared_run_spread")
    assert torch.allclose(torch.tensor(run_half_lives(cfg.model, 16, True)), torch.tensor([2 ** (4 * i / 15) for i in range(16)]), atol=1e-5)


@pytest.mark.parametrize("spread", [False, True])
def test_running_state_matches_per_token_reference_pad_and_blocks(spread):
    sm = _run_map(spread=spread)
    torch.manual_seed(1)
    x = torch.randn(2, 3, D.BLOCK, 32)
    valid = torch.ones(2, 3, D.BLOCK, dtype=torch.bool)
    valid[:, 1, :5] = False                                                # a left-padded block
    valid[:, 2, 10:13] = False                                             # a PAD run in the middle
    r, g = sm.running_state(x, valid)
    assert r.shape == (2, 3, D.BLOCK, 8) and g.shape == (2, 3, D.BLOCK)
    for bi in range(2):
        for m in range(3):
            st = torch.zeros(8)
            for t in range(D.BLOCK):
                gt = torch.sigmoid(sm.state_gate(x[bi, m, t]))[0] if valid[bi, m, t] else torch.tensor(0.0)
                st = (sm.decay * (1 - gt) if valid[bi, m, t] else torch.ones(8)) * st + gt * sm.key(x[bi, m, t])
                assert torch.allclose(r[bi, m, t], st, atol=1e-5), (bi, m, t)
    assert (r[:, 1, :5] == 0).all() and (g[:, 1, :5] == 0).all()           # the state starts at the first valid token
    assert torch.equal(r[:, 2, 12], r[:, 2, 9]) and torch.equal(r[:, 2, 10], r[:, 2, 9])    # PAD leaves the state unchanged
    x2 = x.clone()
    x2[:, 1] += torch.randn_like(x2[:, 1])                                 # the state is block-local
    r2, _ = sm.running_state(x2, valid)
    assert torch.equal(r[:, 0], r2[:, 0]) and torch.equal(r[:, 2], r2[:, 2]) and not torch.allclose(r[:, 1, 8], r2[:, 1, 8])


def test_contribution_weights_match_the_recurrence_for_one_decay():
    sm = _run_map()
    torch.manual_seed(2)
    x = torch.randn(4, D.BLOCK, 32)
    valid = torch.ones(4, D.BLOCK, dtype=torch.bool)
    valid[:, :3] = False
    r, g = sm.running_state(x, valid)
    f = torch.where(valid, sm.decay.mean() * (1 - g), torch.ones_like(g))
    kx = sm.key(x)
    for t in (0, 1, 7, 31):
        w = contribution_weights(g, f, t)
        assert torch.allclose((w[..., None] * kx[:, :t + 1]).sum(1), r[:, t], atol=1e-5), t


class OneGate(torch.nn.Module):
    """State gate logit +1e4 at the positions in `on`, -1e4 elsewhere."""

    def __init__(self, on):
        super().__init__()
        self.on = on

    def forward(self, x):
        pos = torch.arange(x.shape[-2])
        return (torch.isin(pos, torch.tensor(self.on)).float() * 2e4 - 1e4)[:, None].expand(*x.shape[:-1], 1)


def test_one_token_state_keeps_direction_only_for_one_decay():
    torch.manual_seed(3)
    x = torch.randn(3, D.BLOCK, 32)
    valid = torch.ones(3, D.BLOCK, dtype=torch.bool)
    for spread in (False, True):
        sm = _run_map(spread=spread)
        sm.state_gate = OneGate([5])
        r, _ = sm.running_state(x, valid)
        assert (r[:, :5] == 0).all()
        want = _l2(sm.key(x[:, 5]))
        for t in (5, 6, 15, 30):
            got = _l2(r[:, t])
            if spread and t >= 15:
                assert (got - want).abs().max() > 1e-2, t
            elif not spread:
                assert torch.allclose(got, want, atol=1e-4), t
        if spread:
            assert (_l2(r[:, 15]) - want).abs().max() > 1e-2


class AtGate(torch.nn.Module):
    """Gate logit +1e4 where position % CLAUSE_LEN == `at`, -1e4 elsewhere."""

    def __init__(self, at):
        super().__init__()
        self.at = at

    def forward(self, x):
        on = torch.arange(x.shape[-2]) % D.CLAUSE_LEN == self.at
        return (on.float() * 2e4 - 1e4)[:, None].expand(*x.shape[:-1], 1)


def test_running_key_block_map_equals_the_fixed_position_reference():
    m = ThoughtMapToy(cfg_for("shared_run")).eval()
    fixed = ThoughtMapToy(cfg_for("shared_fixed")).eval()
    with torch.no_grad():
        m.tmap.key.weight.normal_(std=0.5)
    fixed.tmap.key.load_state_dict(m.tmap.key.state_dict())
    m.tmap.state_gate, m.tmap.gate_head = AtGate(0), AtGate(D.CLAUSE_LEN - 2)    # state = X's key at every Y; write only at Y
    fixed.tmap.gate_head = ForcedGate()
    b, x, valid = _states(m)
    a, s, g = m.tmap.writes(x[:, :-1], valid)
    af, sf, gf = fixed.tmap.writes(x[:, :-1], valid)
    ys = slice(D.CLAUSE_LEN - 2, None, D.CLAUSE_LEN)
    assert torch.allclose(a[:, :, ys], af, atol=1e-5) and torch.allclose(s[:, :, ys], sf, atol=1e-5)
    assert (g[:, :, ys] == 1).all() and g.sum() == g[:, :, ys].sum()
    Am, Af = m.block_maps(a, s, g), fixed.block_maps(af, sf, gf)
    assert torch.allclose(Am, Af, atol=1e-5), (Am - Af).abs().max()


@pytest.mark.parametrize("arm", ROUND5)
def test_round5_arms_gradients_causality_and_diagnostics(arm):
    m = ThoughtMapToy(cfg_for(arm, **{"data.ask_tail": 3}))
    b = D.make_batch(V, 16, 2, gen(6), "cpu", free_share=0.3, ask_tail=3)
    probs = m(b.tokens, [4])[4]
    assert torch.isfinite(probs).all() and torch.allclose(probs.sum(-1), torch.ones(16), atol=1e-5)
    loss = ThoughtMapToy.nll(probs, b.answer)
    assert torch.isfinite(loss)
    loss.backward()
    params = dict(m.named_parameters())
    names = ["tmap.key.weight", "tmap.gate_head.bias", "head.kproj.weight", "head.o"]
    names += ["tmap.rq.weight", "tmap.rk.weight", "tmap.read_bias"] if arm == "shared_own_bias_readfetch" else ["tmap.state_gate.weight"]
    for name in names:
        g = params[name].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name
    if arm in RUN:
        assert not any(n.startswith(("tmap.fq", "tmap.fk", "tmap.fetch_bias", "tmap.decay")) for n in params)   # no fetch heads, decay is a buffer
        assert "tmap.decay" in dict(m.named_buffers())
    else:
        assert params["tmap.read_bias"].shape == (1, D.BLOCK) and params["tmap.rq.weight"].shape[0] == 32
    # causality: a later token of a map block cannot move an earlier token's write factors
    m.eval()
    with torch.no_grad():
        for n, p in m.tmap.named_parameters():
            if n.endswith("weight") and n != "state_gate.weight" or n == "state_gate.weight":
                p.normal_(std=0.5)
        bb, x, valid = _states(m)
        a0, s0, b0 = m.tmap.writes(x[:, :-1], valid)
        x2 = x.clone()
        x2[:, 1, 20:] += torch.randn_like(x2[:, 1, 20:])
        x2[:, 2] += 1.0
        a1, s1, b1 = m.tmap.writes(x2[:, :-1], valid)
        for u0, u1 in ((a0, a1), (s0, s1), (b0, b1)):
            assert torch.allclose(u0[:, 1, :20], u1[:, 1, :20], atol=1e-6) and torch.allclose(u0[:, 0], u1[:, 0], atol=1e-6)
            assert not torch.allclose(u0[:, 1, 25:], u1[:, 1, 25:])
    d = m.diagnostics(b.tokens, b.prog)
    want = {"gate_clause", "gate_other", "key_overlap"}
    want |= {"read_fetch_mass", "fetch_a_mass"} if arm == "shared_own_bias_readfetch" else {"state_gate_name", "state_gate_other", "state_x_share", "read_name_share"}
    assert want <= set(d)
    assert all(isinstance(v, float) or isinstance(v, list) for v in d.values()) and all(0 <= v <= 1 for k, v in d.items() if k != "fetch_bias")


def test_running_state_shares_are_exact_when_the_gate_is_forced():
    m = ThoughtMapToy(cfg_for("shared_run", **{"data.ask_tail": 3})).eval()
    with torch.no_grad():
        m.tmap.key.weight.normal_(std=0.5)
    m.tmap.state_gate = AtGate(0)                                          # g = 1 on X tokens only (clause position 0)
    b = D.make_batch(V, 8, 2, gen(4), "cpu", ask_tail=3)
    d = m.diagnostics(b.tokens, b.prog)
    assert d["state_gate_name"] == 0.5 and d["state_gate_other"] == pytest.approx(0.0, abs=1e-6)   # positions 0 and 2 of 0, 1, 2, 3
    assert d["state_x_share"] > 0.999                                      # at Y the state is X's key alone
    assert d["read_name_share"] > 0.999                                    # position 28 (the asked name) is on the gate: the reset leaves it alone


def test_read_fetch_reads_the_named_token_with_a_large_offset_score():
    m = ThoughtMapToy(cfg_for("shared_own_bias_readfetch", **{"data.ask_tail": 3})).eval()
    b = D.make_batch(V, 8, 2, gen(4), "cpu", ask_tail=3)
    x = m.encode(b.tokens)
    xq, vq = x[:, -1], b.tokens[:, -1] != V.PAD
    w = m.tmap.read_weights(xq, vq)
    assert (w[:, 31] == 0).all() and torch.allclose(w.sum(-1), torch.ones(8)) and (w[:, :27] == 0).all()    # strictly earlier, valid only
    with torch.no_grad():
        m.tmap.read_bias[0, 3] = 1e3                                       # offset 3 back from the answer token: the asked name (28)
    w = m.tmap.read_weights(xq, vq)
    assert (w[:, 28] > 0.999).all()
    assert torch.allclose(m.tmap.read_fetch(xq, vq), _l2(m.tmap.key(xq[:, 28])), atol=1e-4)
    assert m.diagnostics(b.tokens, b.prog)["read_fetch_mass"] > 0.999


def test_round5_arms_train_two_steps_through_the_trainer(tmp_path):
    for arm in ROUND5:
        res = run(cfg_for(arm, steps=2, **{"data.ask_tail": 3, "eval.blocks": "[1,2]", "eval.every": 100}), out_dir=tmp_path)
        flat = flat_eval(res["final"], "final")
        assert all(isinstance(v, (int, float)) for v in flat.values())
        json.dumps(res)
        assert all(torch.isfinite(torch.tensor(x)) for d in res["final"]["loss"].values() for x in d.values())
    assert res["final"]["diag"][1]["state_x_share"] >= 0 and "final/read_name_share_b1" in flat


# ---------------------------------------------------------------- round 6: key spread term, gate hinges, centered keys

R6 = ("shared_own_bias", "shared_own_bias_readfetch", "shared_run")
STEP0_ASK3 = {"shared_run": 7.605785369873047, "shared_own_bias_readfetch": 9.274214744567871}   # captured before round 6 (ask_tail 3)
TREAT = {"spread": {"model.spread_lambda": 1.0}, "gate": {"model.spread_lambda": 1.0, "model.spread_gate": True},
         "center": {"model.key_center": True}}


@pytest.mark.parametrize("arm", list(STEP0_ASK3))
def test_step0_loss_pins_with_the_round6_switches_off(arm):
    torch.manual_seed(0)
    m = ThoughtMapToy(cfg_for(arm, **{"data.ask_tail": 3}))
    b = D.make_batch(V, 16, 2, gen(5), "cpu", ask_tail=3)
    with torch.no_grad():
        assert abs(ThoughtMapToy.nll(m(b.tokens, [4])[4], b.answer).item() - STEP0_ASK3[arm]) < 1e-4
    assert not any(n.startswith("tmap.center") for n, _ in m.named_buffers())


def test_excitation_score():
    g = gen(0)
    iso = torch.randn(4000, 16, generator=g)
    ok = torch.ones(4000, dtype=torch.bool)
    f_plain = excitation(iso, ok, 9.0).item()
    assert f_plain > 0.9
    assert excitation(torch.ones(4000, 16), ok, 9.0).item() < 0.05
    f_shift = excitation(iso + 10 * torch.ones(16) / 4, ok, 9.0).item()
    assert f_shift < 0.5 * f_plain
    half = torch.cat([iso[:2000], 100 * torch.ones(2000, 16)])                     # masked rows must not count
    assert abs(excitation(half, torch.arange(4000) < 2000, 9.0).item() - excitation(iso[:2000], ok[:2000], 9.0).item()) < 1e-4


def test_gate_hinge():
    ok = torch.ones(1000, dtype=torch.bool)
    z = torch.randn(1000, generator=gen(1)) * 2 + 1
    assert gate_hinge(z, ok, -2.0)[0].item() == 0.0
    assert gate_hinge(torch.full((1000,), -2.0), ok, -2.0)[0].item() > 0.9          # constant logits: std hinge ~ 1
    assert gate_hinge(torch.randn(1000, generator=gen(1)) * 2 - 5, ok, -2.0)[0].item() > 2.0   # mean below b0


@pytest.mark.parametrize("arm", R6)
def test_spread_loss_gradients_only_reach_the_map(arm):
    m = ThoughtMapToy(cfg_for(arm, **{"data.ask_tail": 3, **TREAT["gate"]}))
    with torch.no_grad():
        m.tmap.gate_head.weight.normal_(std=0.3)
        if arm == "shared_run":
            m.tmap.state_gate.weight.normal_(std=0.3)
    b = D.make_batch(V, 32, 2, gen(6), "cpu", ask_tail=3)
    term, st = m.spread_loss(b.tokens)
    assert torch.isfinite(term) and {"spread_F_write", "spread_F_source", "spread_F_read", "spread_key_term", "spread_gate_term",
                                     "gate_logit_std", "gate_logit_mean"} <= set(st)
    term.backward()
    p = dict(m.named_parameters())
    need = ["tmap.key.weight"] + {"shared_run": ["tmap.state_gate.weight"], "shared_own_bias": ["tmap.fq.weight"],
                                  "shared_own_bias_readfetch": ["tmap.fq.weight", "tmap.rq.weight"]}[arm]
    for n in need:
        assert p[n].grad is not None and p[n].grad.abs().sum() > 0, n
    for n, q in p.items():
        if n.startswith(("emb", "pos", "layers", "norm", "plain", "head", "mix")):
            assert q.grad is None or q.grad.abs().sum() == 0, n
    m.zero_grad()
    x = m.encode(b.tokens)                                                         # passing the forward's states gives the same term
    t2, _ = m.spread_loss(b.tokens, x)
    assert torch.allclose(t2, term)
    t2.backward()
    assert all(q.grad is None for n, q in m.named_parameters() if n.startswith(("emb", "layers", "norm")))


def test_switches_are_refused_for_other_arms():
    for over in ({"model.spread_lambda": 1.0}, {"model.spread_gate": True}, {"model.key_center": True}):
        for arm in ("shared_own", "thought_map", "shared_fixed", "oracle_keys", "shared_run_spread"):
            with pytest.raises(ValueError):
                ThoughtMapToy(cfg_for(arm, **over))


@pytest.mark.parametrize("arm", R6)
def test_centered_keys_train_eval_and_buffer(arm):
    m = ThoughtMapToy(cfg_for(arm, **{"data.ask_tail": 3, "model.key_center": True, "model.key_center_momentum": 0.5}))
    tm = m.tmap
    assert torch.equal(tm.center_seen, torch.zeros(3)) and "center_mean" in dict(tm.named_buffers())
    assert "tmap.center_mean" in m.state_dict() and "tmap.center_seen" in m.state_dict()
    raw = torch.randn(4, 3, 32, 16, generator=gen(1)) + 5.0
    mask = torch.rand(4, 3, 32, generator=gen(2)) > 0.3
    c = tm.center(0, raw, mask)                                                    # train mode: first batch sets the buffer directly
    mean = (raw * mask[..., None]).sum((0, 1, 2)) / mask.sum()
    assert torch.allclose(tm.center_mean[0], mean, atol=1e-5) and tm.center_seen[0] == 1 and tm.center_seen[1] == 0
    assert torch.allclose(c, _l2(raw - mean), atol=1e-5)
    pre = raw - mean                                                               # the masked mean of the centered keys before L2 is ~0
    assert ((pre * mask[..., None]).sum((0, 1, 2)) / mask.sum()).abs().max() < 1e-5
    assert torch.allclose(tm.center(0, raw + 7.0, mask), c, atol=1e-5)             # a shared vector added to every key leaves it unchanged
    raw2 = torch.randn(4, 3, 32, 16, generator=gen(3)) - 2.0
    tm.center(0, raw2, mask)                                                       # second batch blends with momentum 0.5
    mean2 = (raw2 * mask[..., None]).sum((0, 1, 2)) / mask.sum()
    assert torch.allclose(tm.center_mean[0], 0.5 * (0.5 * mean + 0.5 * (mean + 7.0)) + 0.5 * mean2, atol=1e-5)   # two blends so far
    tm.eval()
    buf = tm.center_mean.clone()
    e1, e2 = tm.center(0, raw, mask), tm.center(0, raw2, mask)
    assert torch.allclose(e1, _l2(raw - buf[0]), atol=1e-6) and torch.allclose(e2, _l2(raw2 - buf[0]), atol=1e-6)
    assert torch.equal(tm.center_mean, buf)                                        # eval never moves the buffer
    assert torch.allclose(tm.center(0, raw, mask), e1)                             # and a batch does not depend on the one before it


def test_centered_buffer_blend_value():
    m = ThoughtMapToy(cfg_for("shared_run", **{"model.key_center": True, "model.key_center_momentum": 0.9}))
    r1, r2 = torch.randn(8, 16, generator=gen(1)), torch.randn(8, 16, generator=gen(2))
    m.tmap.center(2, r1)
    m.tmap.center(2, r2)
    assert torch.allclose(m.tmap.center_mean[2], 0.9 * r1.mean(0) + 0.1 * r2.mean(0), atol=1e-6)


@pytest.mark.parametrize("arm", R6)
@pytest.mark.parametrize("treat", list(TREAT))
def test_every_arm_and_treatment_trains_two_steps_through_the_trainer(arm, treat, tmp_path):
    res = run(cfg_for(arm, steps=2, **{"data.ask_tail": 3, "eval.blocks": "[1,2]", "eval.every": 100, **TREAT[treat]}), out_dir=tmp_path)
    flat = flat_eval(res["final"], "final")
    assert all(isinstance(v, (int, float)) for v in flat.values())
    assert all(torch.isfinite(torch.tensor(v)) for v in flat.values())
    for k in ("spread_F_write", "spread_F_source", "spread_F_read"):
        assert isinstance(res["final"]["diag"][1][k], float) and 0 <= res["final"]["diag"][1][k] <= 1
    json.dumps(res)


def test_untreated_runs_report_spread_diagnostics_and_old_arms_do_not():
    for arm in R6:
        m = ThoughtMapToy(cfg_for(arm, **{"data.ask_tail": 3})).eval()
        b = D.make_batch(V, 16, 2, gen(6), "cpu", ask_tail=3)
        assert {"spread_F_write", "spread_F_source", "spread_F_read", "gate_clause"} <= set(m.diagnostics(b.tokens, b.prog))
    m = ThoughtMapToy(cfg_for("shared_own", **{"data.ask_tail": 3})).eval()
    assert "spread_F_write" not in m.diagnostics(b.tokens, b.prog)


# ================================================================ round 7: 8 questions per document, a loss on every token

import inspect

import toy_train

ARMS7 = ("shared_own_bias", "shared_own_bias_readfetch", "shared_run")
VOC, DENSE = {"loss.vocab_head": True}, {"loss.vocab_head": True, "loss.dense": True}
MODES7 = {"q8": {}, "q8_dense": DENSE}


def c7(arm, nq=8, **over):
    return cfg_for(arm, **{"data.ask_tail": 3, "data.n_questions": nq, **over})


def jitter(m, seed=0, std=0.3):
    """Random weights everywhere (the zero-started gates and biases too), so an equivalence test exercises every path."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(std * torch.randn(p.shape, generator=g))
    return m


def hsum(t):
    t = t.long()
    return int((t * (torch.arange(t.numel()).view_as(t) % 97 + 1)).sum())


def test_n_questions_one_batches_are_bit_identical_to_round_6():
    pinned = {                                                                    # captured from the round 6 generator (V 16/16, B 32, seed 7)
        ("n1", 1): [5358012, 12987, 744, 1884, 1941, 84669, 268332, 50321],
        ("ft", 2): [6388606, 11567, 662, 2080, 1984, 168384, 268332, 50321],
        ("t1", 4): [8486078, 12705, 2001, 1711, 1611, 345057, 268332, 50321]}
    kws = {"n1": {}, "ft": dict(free_share=0.25, ask_tail=3), "t1": dict(ask_tail=1)}
    for (name, n), ref in pinned.items():
        b = D.make_batch(V, 32, n, gen(7), "cpu", **kws[name])
        got = [hsum(getattr(b, f)) for f in ("tokens", "answer", "walk", "asked", "source", "prog", "entry", "default_pair")]
        assert got == ref, (name, n)
        assert b.n_questions == 1 and torch.equal(b.answers[:, 0], b.answer) and torch.equal(b.walk_q[:, 0], b.walk)
        assert torch.equal(b.asked_q[:, 0], b.asked) and torch.equal(b.source_q[:, 0], b.source)


def test_eight_question_layout_and_shared_document():
    one = D.make_batch(V, 40, 2, gen(3), "cpu")
    b = D.make_batch(V, 40, 2, gen(3), "cpu", free_share=0.5, ask_tail=2, n_questions=8)        # both ignored
    assert b.tokens.shape == (40, 5, D.BLOCK) and b.n_questions == 8
    assert torch.equal(b.tokens[:, :-1], one.tokens[:, :-1])                      # same RNG up to the last draw: the same documents
    q = b.tokens[:, -1]
    assert (q[:, 1::4] == V.ASK).all() and (q[:, 2::4] == V.HAD).all()
    assert (q[:, 3:-1:4] == V.COMMA).all() and (q[:, -1] == V.PERIOD).all()
    assert not (q == V.PAD).any()
    nm = q[:, 0::4]
    assert all(sorted(r) == sorted(b.names[i].tolist()) for i, r in enumerate(nm.tolist()))          # every register once
    assert (nm == b.names.gather(1, b.asked_q)).all()
    assert (b.asked_q[:, 0] == b.asked).all() and (b.answers[:, 0] == b.answer).all() and (b.walk_q[:, 0] == b.walk).all()
    assert (b.answers.gather(1, torch.zeros(40, 1, dtype=torch.long)) == b.answer[:, None]).all()
    assert (b.walk_q == 0).any() and (b.walk_q >= 1).any()                        # unwritten registers are walk-0 questions
    assert not ((q >= V.value0) & (q < V.TAKES)).any()                            # no value token in the question: the answer is only a label
    for bad in (2, 3, 16):
        with pytest.raises(ValueError):
            D.make_batch(V, 4, 1, gen(0), "cpu", n_questions=bad)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_eight_question_labels_vs_reference(n):
    b = D.make_batch(V, 50, n, gen(11), "cpu", n_questions=8)
    for i in range(50):
        ref = D.parse_row(b.tokens[i], V)
        assert ref["answers"] == b.answers[i].tolist() and ref["walks"] == b.walk_q[i].tolist()
        assert ref["askeds"] == b.names[i].gather(0, b.asked_q[i]).tolist()
        assert ref["answer"] == b.answer[i].item() and ref["walk"] == b.walk[i].item()
        prog = [tuple(x) for x in b.prog[i].tolist()]
        for c in range(8):
            src, walk = D.simulate(prog, b.asked_q[i, c].item())
            assert src == b.source_q[i, c].item() and walk == b.walk_q[i, c].item()
            assert (walk == 0) == (b.asked_q[i, c].item() not in {x for x, _ in prog})
            assert b.answers[i, c].item() == b.entry[i, src].item()
    assert b.select(torch.arange(50) < 7).answers.shape == (7, 8)


def randomized(arm, nq, over=None, seed=0):
    return jitter(ThoughtMapToy(c7(arm, nq, **(over or {}))), seed).eval()


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("arm", ARMS7)
def test_forward_all_equals_forward_at_the_answer_position(arm, center):
    m = randomized(arm, 1, {"model.key_center": center})
    if center:
        with torch.no_grad():
            m.tmap.center_mean.copy_(torch.randn(3, m.k, generator=gen(4)))        # eval centers with the buffer
    for n in (1, 2, 4):
        b = D.make_batch(V, 12, n, gen(5 + n), "cpu", ask_tail=3)
        with torch.no_grad():
            ref = m(b.tokens, [1, 3, 5])
            out, x = m.forward_all(b.tokens, [1, 3, 5])
        assert x.shape == (12, n + 3, D.BLOCK, 32)
        for p in (1, 3, 5):
            assert out[p].shape == (12, n + 3, D.BLOCK, V.size)
            assert (out[p][:, -1, -1] - ref[p]).abs().max() < 1e-5, (arm, n, p)
            assert ref[p].max() > 0.2                                              # a real distribution, not a flat one


def test_forward_all_is_causal_and_block_local():
    for arm in ARMS7:
        m = randomized(arm, 8, DENSE, seed=2)
        b = D.make_batch(V, 6, 2, gen(9), "cpu", n_questions=8)
        with torch.no_grad():
            base = m.forward_all(b.tokens, [3])[0][3]
            for blk, t in ((2, 13), (2, 0), (4, 20), (1, 31)):
                t2 = b.tokens.clone()
                t2[:, blk, t] = (t2[:, blk, t] + 5) % V.n_names                    # a name for a name: still a valid token
                out = m.forward_all(t2, [3])[0][3]
                assert torch.equal(out[:, :blk], base[:, :blk]), (arm, blk, t)     # earlier blocks
                assert torch.equal(out[:, blk, :t], base[:, blk, :t]), (arm, blk, t)   # earlier positions of the block
                assert (out[:, blk, t:] - base[:, blk, t:]).abs().max() > 1e-6
                if blk < 4:
                    assert (out[:, blk + 1:] - base[:, blk + 1:]).abs().max() > 1e-6   # later blocks read it


def test_the_answers_are_not_an_input_of_the_forward():
    assert list(inspect.signature(ThoughtMapToy.forward_all).parameters) == ["self", "tok", "passes"]
    m = randomized("shared_own_bias_readfetch", 8, DENSE)
    b = D.make_batch(V, 8, 2, gen(1), "cpu", n_questions=8)
    with torch.no_grad():
        o1 = m.forward_all(b.tokens, [4])[0][4]
        b2 = D.make_batch(V, 8, 2, gen(1), "cpu", n_questions=8)
        b2.answers = b.answers.roll(1, 1) + 1                                      # only the labels differ
        o2 = m.forward_all(b2.tokens, [4])[0][4]
    assert torch.equal(o1, o2)
    assert not torch.equal(m.labels(b.tokens, b.answers, True), m.labels(b2.tokens, b2.answers, True))


@pytest.mark.parametrize("vocab", [False, True])
@pytest.mark.parametrize("arm", ARMS7)
def test_block_zero_is_a_valid_distribution_without_pointers(arm, vocab):
    m = randomized(arm, 8, VOC if vocab else {}, seed=3)
    b = D.make_batch(V, 6, 2, gen(2), "cpu", n_questions=8)
    with torch.no_grad():
        out, x = m.forward_all(b.tokens, [2, 4])
    for p in (2, 4):
        assert torch.isfinite(out[p]).all() and torch.allclose(out[p].sum(-1), torch.ones(6, 5, D.BLOCK), atol=1e-5)
        assert (out[p] >= 0).all()
    p0 = out[2][:, 0]
    if vocab:
        assert torch.allclose(p0, torch.softmax(m.vocab_out(x[:, 0]), -1), atol=1e-6)       # the vocabulary head alone
        assert torch.equal(p0, out[4][:, 0])
    else:
        assert torch.allclose(p0, torch.full_like(p0, 1.0 / V.size))                         # uniform: no pointer candidates, no head
    t2 = b.tokens.clone()
    t2[:, 2, 3] = (t2[:, 2, 3] + 1) % V.n_names
    with torch.no_grad():
        assert torch.equal(m.forward_all(t2, [2])[0][2][:, 0], out[2][:, 0])                # blocks >= 1 never reach block 0


@pytest.mark.parametrize("arm", ARMS7)
def test_vocab_head_adds_parameters_last_and_moves_nothing(arm):
    torch.manual_seed(0)
    a = ThoughtMapToy(c7(arm, 1))
    torch.manual_seed(0)
    b = ThoughtMapToy(c7(arm, 1, **VOC))
    na, nb_ = list(dict(a.named_parameters())), list(dict(b.named_parameters()))
    assert nb_[:len(na)] == na and set(nb_[len(na):]) == {"vocab_out.weight", "vocab_out.bias", "mix_vocab.weight", "mix_vocab.bias"}
    for n, p in a.named_parameters():
        assert torch.equal(p, dict(b.named_parameters())[n]), n
    assert not any(n.startswith(("vocab_out", "mix_vocab")) for n in a.state_dict())


def test_dense_labels():
    m = ThoughtMapToy(c7("shared_own_bias", 8, **DENSE))
    b = D.make_batch(V, 10, 2, gen(4), "cpu", n_questions=8)
    lab = m.labels(b.tokens, b.answers, True)
    t = b.tokens
    assert (lab[:, 0] == -100).all()                                              # block 0 carries no loss
    assert (lab[:, -1, 3::4] == b.answers).all()                                  # answer positions carry the answer
    assert (lab[:, 1:3, :-1] == t[:, 1:3, 1:]).all()                              # next token inside the block
    assert (lab[:, 1:-1, -1] == t[:, 2:, 0]).all()                                # block boundary: first token of the next block
    q = lab[:, -1].clone()
    q[:, 3::4] = -100
    assert (q[:, 0::4] == t[:, -1, 1::4]).all() and (q[:, 1::4] == t[:, -1, 2::4]).all() and (q[:, 2::4] == t[:, -1, 3::4]).all()
    assert (m.labels(t, b.answers, False)[:, :-1] == -100).all()                  # not dense: answer positions only
    assert (m.labels(t, b.answers, False)[:, -1] != -100).sum() == 10 * 8
    m1 = ThoughtMapToy(c7("shared_own_bias", 1, **DENSE))
    b1 = D.make_batch(V, 10, 2, gen(4), "cpu", ask_tail=3)
    l1 = m1.labels(b1.tokens, b1.answers, True)
    assert (l1[:, -1, -1] == b1.answer).all()                                     # the last token of the old question block
    assert (l1[:, -2, -1] == -100).all()                                          # entry block -> first question token is PAD: ignored
    pad = b1.tokens == V.PAD
    assert (l1[pad] == -100).all()                                                # PAD positions carry no loss
    assert ((l1[:, -1, :-1] != -100) == ~pad[:, -1, :-1]).all()                   # ASK, name and tail tokens are labelled, PAD is not
    p = torch.rand(10, 5, D.BLOCK, V.size).softmax(-1)
    got = ThoughtMapToy.pos_nll(p, lab)
    ref = -torch.stack([p[i, j, k, lab[i, j, k]].log() for i, j, k in (lab >= 0).nonzero().tolist()]).mean()
    assert torch.allclose(got, ref, atol=1e-5)
    assert ThoughtMapToy.pos_nll(p, torch.full_like(lab, -100)) == 0


def test_unsupported_arms_and_switches_raise():
    for arm in ("shared_own", "thought_map", "shared_fixed", "oracle_keys", "shared_run_spread", "no_map"):
        for over in ({"data.n_questions": 8}, {"loss.vocab_head": True}, DENSE):
            with pytest.raises(ValueError):
                ThoughtMapToy(cfg_for(arm, **over))
        with pytest.raises(ValueError):
            ThoughtMapToy(cfg_for(arm)).forward_all(D.make_batch(V, 2, 1, gen(0), "cpu").tokens, [1])
    with pytest.raises(ValueError):
        ThoughtMapToy(c7("shared_run", 1, **{"loss.dense": True}))               # dense without the vocabulary head
    with pytest.raises(ValueError):
        ThoughtMapToy(c7("shared_run", 3))


@pytest.mark.parametrize("treat", ["plain", "spread", "all"])
@pytest.mark.parametrize("mode", list(MODES7))
@pytest.mark.parametrize("arm", ARMS7)
def test_round7_trains_two_steps_through_the_trainer(arm, mode, treat, monkeypatch, tmp_path):
    over = {"data.n_questions": 8, **MODES7[mode], "eval.blocks": "[1,2]", "eval.every": 100, "log_every": 1}
    over.update({"plain": {}, "spread": {"model.spread_lambda": 1.0},
                 "all": {"model.spread_lambda": 1.0, "model.spread_gate": True, "model.key_center": True}}[treat])
    made, logs = [], []

    class Spy(ThoughtMapToy):
        def __init__(self, cfg):
            super().__init__(cfg)
            made.append(self)

    monkeypatch.setattr(toy_train, "ThoughtMapToy", Spy)
    res = run(cfg_for(arm, steps=2, **{"data.ask_tail": 3, **over}), log=lambda d, s: logs.append(d), out_dir=tmp_path)
    assert len(logs) >= 2 and all(torch.isfinite(torch.tensor(d["loss"])) and torch.isfinite(torch.tensor(d["ce_answer"])) for d in logs[:2])
    assert ("ce_dense" in logs[0]) == (mode == "q8_dense") and ("ce" in logs[0]) == (treat != "plain")
    g = made[0].tmap.key.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    assert made[0].vocab_head == (mode == "q8_dense")
    flat = flat_eval(res["final"], "final")
    assert all(isinstance(v, (int, float)) and torch.isfinite(torch.tensor(float(v))) for v in flat.values())
    d = res["final"]["diag"][1]
    keys = {"mix_plain_share", "mix_map_share", "spread_F_read", "spread_F_write", "read_name_share" if arm == "shared_run" else "gate_clause"}
    assert keys <= set(d) and all(isinstance(d[k], float) for k in keys)
    assert ("mix_vocab_share" in d) == (mode == "q8_dense")
    assert 0 <= d["mix_plain_share"] + d["mix_map_share"] <= 1 + 1e-6 and 0 <= d["spread_F_read"] <= 1
    if arm == "shared_own_bias_readfetch":
        assert 0 <= d["read_fetch_mass"] <= 1
    json.dumps(res)


@pytest.mark.parametrize("arm", ARMS7)
def test_old_trainer_path_is_untouched_by_the_switches_at_their_defaults(arm, tmp_path):
    cfg = cfg_for(arm, steps=2, **{"data.ask_tail": 3, "eval.blocks": "[1,2]", "eval.every": 100, "log_every": 1})
    logs = []
    res = run(cfg, log=lambda d, s: logs.append(d), out_dir=tmp_path)
    assert not ModelFlag(arm) and "ce_answer" not in logs[0] and "n" not in res["final"] and "n_free" in res["final"]


def ModelFlag(arm):
    return ThoughtMapToy(cfg_for(arm, **{"data.ask_tail": 3})).all_mode


@pytest.mark.parametrize("arm", ARMS7)
def test_eval_over_pairs_matches_a_hand_count(arm):
    m = randomized(arm, 8, DENSE, seed=5)
    cfg = c7(arm, 8, **DENSE, **{"eval.blocks": "[1,2]", "eval.rows": 40, "eval.batch": 20, "eval.passes": "[2,4]"})
    sets = make_eval_sets(cfg, "cpu")
    ev = toy_train.evaluate_all(m, cfg, sets, final=True, free_sets=None)
    for n, batches in sets.items():
        hit_w, hit_f, nll_w = [], [], 0.0
        for b in batches:
            with torch.no_grad():
                pr = m.answer_probs(m.forward_all(b.tokens, [2, 4])[0][4])
            ok = pr.argmax(-1) == b.answers
            hit_w.append(ok[b.walk_q >= 1])
            hit_f.append(ok[b.walk_q == 0])
            nll_w += -pr.gather(-1, b.answers[..., None])[..., 0].clamp_min(1e-9).log()[b.walk_q >= 1].sum().item()
        hw, hf = torch.cat(hit_w), torch.cat(hit_f)
        assert ev["n"][n] == len(hw) and ev["n_free"][n] == len(hf) and len(hw) + len(hf) == 40 * 8
        assert abs(ev["acc"][n][4] - hw.float().mean().item()) < 1e-6 and abs(ev["acc_free"][n][4] - hf.float().mean().item()) < 1e-6
        assert abs(ev["loss"][n][4] - nll_w / len(hw)) < 1e-4
        assert sum(v["n"] for v in ev["acc_by_walk"][n].values()) == 40 * 8
    assert set(ev["acc"]) == {1, 2} and set(ev["acc"][1]) == {2, 4}
    flat = flat_eval(ev, "x")
    assert "x/n_b1" in flat and "x/acc_free_b1_p4" in flat and "x/n_free_b1" in flat


@pytest.mark.parametrize("arm", ARMS7)
def test_one_question_dense_readings_equal_the_old_readings(arm):
    """loss.dense with one question: the answer-position diagnostics must read what the old path reads (same weights)."""
    base = randomized(arm, 1, seed=6)
    dense = ThoughtMapToy(c7(arm, 1, **DENSE)).eval()
    dense.load_state_dict(base.state_dict(), strict=False)
    b = D.make_batch(V, 12, 2, gen(7), "cpu", ask_tail=3)
    d0, d1 = base.diagnostics(b.tokens, b.prog), dense.diagnostics(b.tokens, b.prog)
    assert set(d1) - set(d0) == {"mix_plain_share", "mix_map_share", "mix_vocab_share"}
    for k in d0:
        assert abs(d0[k] - d1[k]) < 1e-5 if not isinstance(d0[k], list) else d0[k] == d1[k], k


# ---------------------------------------------------------------- round 8: the answers as a fixed share of the dense loss
_R8 = {"data.n_questions": 8, "loss.vocab_head": True, "loss.dense": True, "eval.blocks": "[1,2]", "eval.every": 100}


def test_answer_share_labels_partition_the_dense_labels():
    cfg = cfg_for("shared_run", **_R8)
    torch.manual_seed(0)
    m = ThoughtMapToy(cfg)
    b = D.make_batch(m.v, 8, 2, gen(3), "cpu", n_questions=8)
    la, ld, lo = m.labels(b.tokens, b.answers, False), m.labels(b.tokens, b.answers, True), m.labels_other(b.tokens, b.answers)
    assert ((la >= 0) | (lo >= 0)).equal(ld >= 0) and not ((la >= 0) & (lo >= 0)).any()   # answers + others = all, disjoint
    assert lo[lo >= 0].equal(ld[lo >= 0]) and int((la >= 0).sum()) == 8 * 8


@pytest.mark.parametrize("arm", ["shared_run", "shared_own_bias_readfetch"])
def test_answer_share_trains_and_default_is_unchanged(arm, tmp_path):
    logs = []
    res = run(cfg_for(arm, steps=2, **_R8, **{"loss.answer_share": 0.5, "model.spread_lambda": 1.0}),
              log=lambda d, s: logs.append(d), out_dir=tmp_path)
    assert all(math.isfinite(d["loss"]) for d in logs if "loss" in d) and "final" in res
    a = run(cfg_for(arm, steps=2, **_R8))                                   # no share key given: the plain dense mean, as round 7
    b = run(cfg_for(arm, steps=2, **_R8, **{"loss.answer_share": "null"}))
    assert a["final"]["acc"] == b["final"]["acc"]


def test_answer_share_needs_dense_and_a_proper_share():
    for over in ({"data.n_questions": 8, "loss.answer_share": 0.5}, {**_R8, "loss.answer_share": 1.0}, {**_R8, "loss.answer_share": 0.0}):
        with pytest.raises(ValueError):
            run(cfg_for("shared_run", steps=1, **{"eval.blocks": "[1]", "eval.every": 100, **over}))


# ------------------------------------------------------------------ round 9: model.combine (mix | sum), model.read (run | cells)
R9_COMBOS = {"sum_run": {"model.combine": "sum"}, "mix_cells": {"model.read": "cells"},
             "sum_cells": {"model.combine": "sum", "model.read": "cells"}}
R9_DENSE = {"data.n_questions": 8, "loss.vocab_head": True, "loss.dense": True, "eval.blocks": "[1,2]", "eval.every": 100}


def r9(combo, vocab=True, nq=8, **over):
    base = {"data.ask_tail": 3, "data.n_questions": nq, **R9_COMBOS.get(combo, {}), **over}
    if vocab:
        base["loss.vocab_head"] = True
    return cfg_for("shared_run", **base)


def r9_batch(m, n=2, B=6, seed=3):
    return D.make_batch(m.v, B, n, gen(seed), "cpu", n_questions=8)


def test_round9_defaults_leave_every_parameter_and_value_alone():
    torch.manual_seed(0)
    a = ThoughtMapToy(c7("shared_run", 8, **{"loss.vocab_head": True}))
    torch.manual_seed(0)
    b = ThoughtMapToy(r9("none"))
    assert a.combine == "mix" and a.read == "run" and not a.tmap.cells
    assert list(a.state_dict()) == list(b.state_dict()) and all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    torch.manual_seed(0)
    c = ThoughtMapToy(r9("mix_cells"))                                                         # cells are created LAST: nothing else moves
    new = {"tmap.cell_q", "tmap.cell_sel.weight", "tmap.cell_log_scale"}
    assert set(c.state_dict()) - set(a.state_dict()) == new and set(a.state_dict()) <= set(c.state_dict())
    assert all(torch.equal(v, c.state_dict()[k]) for k, v in a.state_dict().items())
    nc = set(ThoughtMapToy(r9("sum_cells")).state_dict())
    assert not any(n.startswith(("mix.", "mix_vocab.")) for n in nc) and new <= nc            # sum creates no mixture gate


@pytest.mark.parametrize("arm", list(STEP0_ASK3))
def test_round9_defaults_give_the_pinned_step0_loss(arm):
    torch.manual_seed(0)
    cfg = cfg_for(arm, **{"data.ask_tail": 3, "model.combine": "mix", "model.read": "run"}) if arm == "shared_run" else cfg_for(arm, **{"data.ask_tail": 3})
    m = ThoughtMapToy(cfg).eval()
    b = D.make_batch(m.v, 16, 2, gen(5), "cpu", ask_tail=3)
    with torch.no_grad():
        assert abs(ThoughtMapToy.nll(m(b.tokens, [4])[4], b.answer).item() - STEP0_ASK3[arm]) < 1e-4


@pytest.mark.parametrize("read", ["run", "cells"])
@pytest.mark.parametrize("vocab", [False, True])
def test_sum_probabilities_are_a_distribution_at_every_labelled_position(vocab, read):
    m = jitter(ThoughtMapToy(r9("sum_cells" if read == "cells" else "sum_run", vocab=vocab)), 1).eval()
    b = r9_batch(m)
    with torch.no_grad():
        out, _ = m.forward_all(b.tokens, [1, 3])
    for p in (1, 3):
        pr = out[p]
        assert (pr >= 0).all() and torch.isfinite(pr).all()
        assert (pr.sum(-1) - 1).abs().max() < 1e-4                                          # every position, block 0 included
        lab = m.labels(b.tokens, b.answers, True)
        assert (pr.sum(-1)[lab >= 0] - 1).abs().max() < 1e-4


def test_sum_without_vocab_head_is_the_softmax_of_plain_plus_map_logits_scattered():
    m = jitter(ThoughtMapToy(r9("sum_run", vocab=False)), 2).eval()
    b = r9_batch(m, n=1, B=4)
    tok = b.tokens
    with torch.no_grad():
        out, x = m.forward_all(tok, [3])
        B, nb, L = tok.shape
        M, N = nb - 1, nb * L
        valid = tok != m.v.PAD
        xr, xk, tf = x[:, 1:], x.reshape(B, N, -1), tok.reshape(B, N)
        a, s, g = m.tmap.writes(x[:, :-1], valid[:, :-1])
        G = m._scan(m.block_maps(a, s, g), [3])[3]
        q = m.tmap.center(2, m.tmap.raw_read_all(xr, valid[:, 1:]), valid[:, 1:])
        zp, lg = m.plain.logits_all(xr, xk), m.head.logits_all(G, q, xk)                        # [B,M,L,N], [B,M,L,Hm,N]
        ref = torch.zeros(B, M, L, m.v.size)
        for bi in range(B):
            for mi in range(M):
                for t in range(L):
                    cand = [j for j in range(N) if j < (mi + 1) * L and tf[bi, j] != m.v.PAD]
                    c = torch.stack([zp[bi, mi, t, j] + lg[bi, mi, t, :, j].sum() for j in cand])
                    for j, pj in zip(cand, torch.softmax(c, 0)):
                        ref[bi, mi, t, tf[bi, (j + 1) % N]] += pj
    assert (out[3][:, 1:] - ref).abs().max() < 1e-5
    assert (out[3][:, 0] - 1.0 / m.v.size).abs().max() < 1e-6                                  # block 0 keeps uniform 1/V


def test_sum_with_vocab_head_matches_a_joint_softmax_by_hand():
    m = jitter(ThoughtMapToy(r9("sum_run", vocab=True)), 3).eval()
    zp = torch.randn(2, 3, 4, 7)
    lg = torch.randn(2, 3, 4, 2, 7)
    zv = torch.randn(2, 3, 4, 5)
    allow = torch.ones(2, 3, 1, 7, dtype=torch.bool)
    allow[..., 5:] = False
    pc, pv = m._sum_probs(zp, lg, allow, zv)
    c = (zp + lg.sum(-2))[..., :5]
    ref = torch.softmax(torch.cat([zv, c], -1), -1)
    assert (pv - ref[..., :5]).abs().max() < 1e-6 and (pc[..., :5] - ref[..., 5:]).abs().max() < 1e-6 and (pc[..., 5:] == 0).all()
    assert (pc.sum(-1) + pv.sum(-1) - 1).abs().max() < 1e-5


def test_sum_diagnostic_reports_candidate_mass_and_no_mix_shares():
    for vocab in (False, True):
        m = jitter(ThoughtMapToy(r9("sum_run", vocab=vocab)), 4).eval()
        b = r9_batch(m)
        d = m.diagnostics(b.tokens, b.prog)
        assert "sum_ptr_mass" in d and not any(k.startswith("mix_") for k in d)
        assert (abs(d["sum_ptr_mass"] - 1) < 1e-5) == (not vocab) and 0 < d["sum_ptr_mass"] <= 1 + 1e-6


@pytest.mark.parametrize("combo", ["mix_cells", "sum_cells"])
def test_cells_forward_backward_reaches_cells_selector_gate_and_key(combo):
    torch.manual_seed(0)
    m = ThoughtMapToy(r9(combo, **{"model.spread_lambda": 1.0}))
    jitter(m, 5, 0.1)
    b = r9_batch(m)
    out, x = m.forward_all(b.tokens, [3])
    lab = m.labels(b.tokens, b.answers, True)
    ce = ThoughtMapToy.pos_nll(out[3], lab)
    term, st = m.spread_loss(b.tokens, x)
    (ce + term).backward()
    assert torch.isfinite(ce) and torch.isfinite(term)
    for n, p in [("cell_q", m.tmap.cell_q), ("cell_sel", m.tmap.cell_sel.weight), ("cell_log_scale", m.tmap.cell_log_scale),
                 ("gate_head", m.tmap.gate_head.weight), ("state_gate", m.tmap.state_gate.weight), ("key", m.tmap.key.weight)]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, n


def test_cells_read_is_G_times_the_blend_of_cell_keys():
    m = jitter(ThoughtMapToy(r9("mix_cells", vocab=False)), 6).eval()
    b = r9_batch(m, n=2, B=3)
    tok = b.tokens
    with torch.no_grad():
        x = m.encode(tok)
        valid = tok != m.v.PAD
        a, s, g = m.tmap.writes(x[:, :-1], valid[:, :-1])
        G = m._scan(m.block_maps(a, s, g), [3])[3]
        raw = m.tmap.raw_read_all(x[:, 1:], valid[:, 1:])
        bi, mi, t = 1, 2, 13
        xt = x[bi, mi + 1, t]
        Qn = _l2(m.tmap.cell_q)
        al = torch.softmax(m.tmap.cell_log_scale.exp() * (_l2(m.tmap.cell_sel(xt)) @ Qn.T), -1)
        qt = (al[:, None] * Qn).sum(0)
        assert (raw[bi, mi, t] - qt).abs().max() < 1e-5
        u = G[bi, mi] @ qt
        u_cells = (al[:, None] * (G[bi, mi] @ Qn.T).T).sum(0)                                # select among G Qn_r
        lg = m.head.logits_all(G, raw, x.reshape(3, -1, 32))
        ref = m.head.logits_all(G[bi:bi + 1, mi:mi + 1], qt[None, None, None], x[bi:bi + 1].reshape(1, -1, 32))
        assert (u - u_cells).abs().max() < 1e-5
        assert (lg[bi, mi, t] - ref[0, 0, 0]).abs().max() < 1e-5
    assert (raw.norm(dim=-1) <= 1 + 1e-5).all()                                                # a convex blend of unit keys


def test_cells_diagnostics_and_n_cells():
    m = jitter(ThoughtMapToy(r9("sum_cells", **{"model.n_cells": 5})), 7).eval()
    assert m.tmap.cell_q.shape == (5, m.k)
    assert ThoughtMapToy(r9("mix_cells")).tmap.cell_q.shape == (16, 16)                         # default: data.n_names
    b = r9_batch(m)
    d = m.diagnostics(b.tokens, b.prog)
    assert 1 / 5 - 1e-6 <= d["cell_sel_max"] <= 1 and -1 <= d["cell_name_match"] <= 1 and "read_name_share" not in d
    d0 = ThoughtMapToy(r9("none")).eval().diagnostics(b.tokens, b.prog)
    assert "cell_sel_max" not in d0 and "read_name_share" in d0 and "mix_plain_share" in d0


def test_round9_switches_are_refused_outside_shared_run_and_all_mode():
    for over in ({"model.combine": "sum"}, {"model.read": "cells"}):
        for arm in ("shared_own_bias", "shared_own_bias_readfetch", "shared_own", "no_map", "thought_map"):
            with pytest.raises(ValueError):
                ThoughtMapToy(cfg_for(arm, **{"data.ask_tail": 3, "data.n_questions": 8, "loss.vocab_head": True, **over}))
        with pytest.raises(ValueError):
            ThoughtMapToy(cfg_for("shared_run", **{"data.ask_tail": 3, **over}))                    # not all_mode
        with pytest.raises(ValueError):
            ThoughtMapToy(cfg_for("shared_run_spread", **{"data.ask_tail": 3, "data.n_questions": 8, **over}))
    for over in ({"model.combine": "avg"}, {"model.read": "own"}, {"model.read": "cells", "model.key_center": True}):
        with pytest.raises(ValueError):
            ThoughtMapToy(c7("shared_run", 8, **over))


@pytest.mark.parametrize("spread", [False, True])
@pytest.mark.parametrize("combo", list(R9_COMBOS))
def test_round9_combinations_train_three_steps_with_dense_loss(combo, spread, tmp_path):
    logs = []
    over = {**R9_DENSE, **R9_COMBOS[combo], "data.ask_tail": 3, "log_every": 1, "model.spread_lambda": 1.0 if spread else 0.0}
    res = run(cfg_for("shared_run", steps=3, **over), log=lambda d, s: logs.append(d), out_dir=tmp_path)
    assert len(logs) >= 3 and all(math.isfinite(d["loss"]) for d in logs if "loss" in d)
    d = res["final"]["diag"][1]
    assert ("sum_ptr_mass" in d) == (combo != "mix_cells") and ("cell_sel_max" in d) == (combo != "sum_run")
    assert ("mix_plain_share" in d) == (combo == "mix_cells")
    assert all(math.isfinite(v) for v in flat_eval(res["final"], "final").values())
    json.dumps(res)
