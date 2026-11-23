"""CPU tests, small sizes. Run one file at a time: pytest -q test_toy.py"""
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

import toy_data as D
from toy_model import ThoughtMapToy
from toy_train import evaluate, make_eval_sets, run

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


@pytest.mark.parametrize("arm", ["thought_map", "join_off", "no_map", "open_view"])
def test_distribution_sums_to_one(arm):
    m = ThoughtMapToy(cfg_for(arm)).eval()
    b = D.make_batch(V, 8, 2, gen(4), "cpu")
    out = m(b.tokens, [1, 3])
    for p in out.values():
        assert torch.allclose(p.sum(-1), torch.ones(8), atol=1e-5)
        assert (p >= 0).all()


@pytest.mark.parametrize("arm", ["thought_map", "join_off", "no_map", "open_view"])
def test_short_training_run(arm, tmp_path):
    cfg = cfg_for(arm)
    res = run(cfg, out_dir=tmp_path)
    assert (tmp_path / "results.json").exists()
    for n, d in res["final"]["loss"].items():
        assert all(torch.isfinite(torch.tensor(x)) for x in d.values())
    if arm in ("thought_map", "join_off"):
        d = res["final"]["diag"][1]
        assert 0 <= d["gate_clause"] <= 1 and 0 <= d["gate_other"] <= 1 and d["key_overlap"] >= 0


def test_gradient_reaches_keys():
    m = ThoughtMapToy(cfg_for("thought_map"))
    b = D.make_batch(V, 16, 2, gen(5), "cpu")
    ThoughtMapToy.nll(m(b.tokens, [4])[4], b.answer).backward()
    for name in ("tmap.key_a.weight", "tmap.key_s.weight", "tmap.gate_head.bias", "head.q.weight"):
        g = dict(m.named_parameters())[name].grad
        assert g is not None and g.abs().sum() > 0, name
