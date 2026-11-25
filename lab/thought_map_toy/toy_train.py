"""Train / evaluate the thought-map register toy. `python toy_train.py arm=thought_map steps=3000` (Hydra)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from toy_data import Vocab, make_batch
from toy_model import ThoughtMapToy


def make_eval_sets(cfg: DictConfig, device) -> dict[int, list]:
    v = Vocab(int(cfg.data.n_names), int(cfg.data.n_values))
    sets = {}
    for n in cfg.eval.blocks:
        g = torch.Generator(device=device).manual_seed(int(cfg.eval.seed) + int(n))
        sets[int(n)] = [make_batch(v, min(int(cfg.eval.batch), int(cfg.eval.rows) - i), int(n), g, device,
                                           ask_tail=int(cfg.data.ask_tail))
                        for i in range(0, int(cfg.eval.rows), int(cfg.eval.batch))]
    return sets


@torch.no_grad()
def make_free_eval_sets(cfg: DictConfig, device) -> dict[int, list]:
    """Free-question sets: every row asks an unwritten register. Rows with none are dropped, so generate until
    `eval.rows` rows are kept or `eval.free_gen_cap` rows were generated (long programs write nearly everything)."""
    v = Vocab(int(cfg.data.n_names), int(cfg.data.n_values))
    sets = {}
    for n in cfg.eval.blocks:
        g = torch.Generator(device=device).manual_seed(int(cfg.eval.seed) + int(cfg.eval.free_seed_offset) + int(n))
        kept, have, made = [], 0, 0
        while have < int(cfg.eval.rows) and made < int(cfg.eval.free_gen_cap):
            b = make_batch(v, int(cfg.eval.batch), int(n), g, device, free_share=1.0,
                           ask_tail=int(cfg.data.ask_tail))
            made += int(cfg.eval.batch)
            b = b.select(b.walk == 0)                                       # free rows are the walk-0 rows
            if len(b.answer):
                b = b.select(torch.arange(len(b.answer), device=device) < int(cfg.eval.rows) - have)
                kept.append(b)
                have += len(b.answer)
        sets[int(n)] = kept
    return sets


def _score(model: ThoughtMapToy, batches: list, passes: list[int], amp) -> tuple[dict, dict, int]:
    """-> accuracy and mean nll by pass over `batches`, and the row count."""
    hit = {p: [] for p in passes}
    loss = {p: 0.0 for p in passes}
    for b in batches:
        with amp:
            probs = model(b.tokens, passes)
        for p in passes:
            hit[p].append(probs[p].argmax(-1) == b.answer)
            loss[p] += ThoughtMapToy.nll(probs[p], b.answer).item() * len(b.answer)
    rows = sum(len(x) for x in hit[passes[0]])
    return ({p: torch.cat(hit[p]).float().mean().item() if rows else float("nan") for p in passes},
            {p: loss[p] / rows if rows else float("nan") for p in passes}, rows)


@torch.no_grad()
def evaluate(model: ThoughtMapToy, cfg: DictConfig, sets: dict, final: bool = False,
             free_sets: dict | None = None) -> dict:
    """Accuracy by (program blocks, pass); at `final` also by walk length, default-value share of wrong answers,
    write-gate means and key overlap. `free_sets` (free questions) adds acc_free / loss_free / n_free."""
    model.eval()
    passes = [int(p) for p in cfg.eval.passes]
    amp = torch.autocast(device_type=torch.device(cfg.device).type, dtype=torch.bfloat16, enabled=bool(cfg.amp))
    res: dict = {"acc": {}, "loss": {}}
    wmax = int(cfg.eval.walk_max)
    for n, batches in sets.items():
        hit = {p: [] for p in passes}
        loss = {p: 0.0 for p in passes}
        walks, wrong_def, wrong_n, diag = [], 0, 0, []
        for b in batches:
            with amp:
                probs = model(b.tokens, passes)
            for p in passes:
                pred = probs[p].argmax(-1)
                hit[p].append(pred == b.answer)
                loss[p] += ThoughtMapToy.nll(probs[p], b.answer).item() * len(b.answer)
            if final:
                pl = probs[passes[-1]].argmax(-1)
                bad = pl != b.answer
                wrong_n += int(bad.sum())
                wrong_def += int((bad & ((pl == b.default_pair[:, 0]) | (pl == b.default_pair[:, 1]))).sum())
                walks.append(b.walk)
                with amp:
                    d = model.diagnostics(b.tokens, b.prog)
                if d:
                    diag.append(d)
        H = {p: torch.cat(hit[p]) for p in passes}
        res["acc"][n] = {p: H[p].float().mean().item() for p in passes}
        rows = sum(len(x) for x in hit[passes[0]])
        res["loss"][n] = {p: loss[p] / rows for p in passes}
        if final:
            w = torch.cat(walks)
            res.setdefault("acc_by_walk", {})[n] = {
                int(k): {"n": int((w == k).sum()), "acc": {p: H[p][w == k].float().mean().item() for p in passes}}
                for k in w.unique().tolist() if k <= wmax}
            res.setdefault("wrong_default_share", {})[n] = wrong_def / wrong_n if wrong_n else None
            if diag:
                res.setdefault("diag", {})[n] = {                           # list readings (fetch_bias) are batch-independent
                    k: diag[0][k] if isinstance(diag[0][k], list) else sum(d[k] for d in diag) / len(diag) for k in diag[0]}
    for n, batches in (free_sets or {}).items():
        a, l, rows = _score(model, batches, passes, amp)
        res.setdefault("acc_free", {})[n], res.setdefault("loss_free", {})[n] = a, l
        res.setdefault("n_free", {})[n] = rows
    model.train()
    return res


def lr_at(step: int, cfg: DictConfig) -> float:
    if step < int(cfg.warmup_steps):
        return float(cfg.lr) * (step + 1) / int(cfg.warmup_steps)
    t = (step - int(cfg.warmup_steps)) / max(1, int(cfg.steps) - int(cfg.warmup_steps))
    lo = float(cfg.min_lr_ratio)
    return float(cfg.lr) * (lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def run(cfg: DictConfig, log=None, out_dir: Path | None = None) -> dict:
    """Train `cfg.steps` steps (0 steps = evaluate only, for the oracle arms). -> results dict."""
    device = torch.device(cfg.device)
    torch.manual_seed(int(cfg.seed))
    v = Vocab(int(cfg.data.n_names), int(cfg.data.n_values))
    model = ThoughtMapToy(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    fwd = torch.compile(model) if cfg.compile else model
    trainable = [p for p in model.parameters() if p.requires_grad]
    groups = trainable                                                      # one group, as always; own-bias arms: fetch_bias / read_bias have no decay
    if model.arm.get("own") and model.arm.get("fetch_bias"):
        nd = [p for n, p in model.named_parameters() if p.requires_grad and n.endswith(("fetch_bias", "read_bias"))]
        groups = [dict(params=[p for p in trainable if all(p is not q for q in nd)]), dict(params=nd, weight_decay=0.0)]
    opt = torch.optim.AdamW(groups, lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)) if trainable else None
    gen = torch.Generator(device=device).manual_seed(int(cfg.seed))
    pick = torch.Generator().manual_seed(int(cfg.seed) + 1)                 # host RNG: program blocks and passes per batch
    sets, free_sets = make_eval_sets(cfg, device), make_free_eval_sets(cfg, device)
    amp = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bool(cfg.amp))
    curve, t0, last = [], time.time(), None
    steps = int(cfg.steps) if opt is not None else 0
    spread_on = model.spread_lambda > 0                                     # model.train() is the default; evaluate() restores it
    for step in range(1, steps + 1):
        n = int(cfg.train_blocks[int(torch.randint(len(cfg.train_blocks), (1,), generator=pick))])
        T = int(torch.randint(1, int(cfg.max_passes) + 1, (1,), generator=pick))
        b = make_batch(v, int(cfg.batch_size), n, gen, device, float(cfg.data.free_share),
                       int(cfg.data.ask_tail))
        for g_ in opt.param_groups:
            g_["lr"] = lr_at(step - 1, cfg)
        with amp:
            if spread_on:
                out, x = model.forward_states(b.tokens, [T])                    # raw model: the spread term reuses the prelude states
                probs = out[T]
            else:
                probs = fwd(b.tokens, [T])[T]
        ce = ThoughtMapToy.nll(probs, b.answer)
        loss = ce
        if spread_on:
            term, st = model.spread_loss(b.tokens, x)
            loss = ce + model.spread_lambda * term
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(trainable, float(cfg.grad_clip))
        opt.step()
        if step % int(cfg.log_every) == 0:
            last = dict(step=step, loss=loss.item(), grad_norm=float(gn), n_blocks=n, passes=T,
                        steps_per_s=step / (time.time() - t0))
            if spread_on:
                last.update(ce=ce.item(), **{k: v.item() for k, v in st.items()})
            if log:
                log(last, step)
        if step % int(cfg.eval.every) == 0 and step != steps:
            ev = evaluate(model, cfg, sets, free_sets=free_sets)
            curve.append(dict(step=step, **ev))
            if log:
                log(flat_eval(ev, "eval"), step)
    final = evaluate(model, cfg, sets, final=True, free_sets=free_sets)
    elapsed = time.time() - t0
    res = dict(config=OmegaConf.to_container(cfg, resolve=True), n_params=n_params, curve=curve, final=final,
               train_seconds=elapsed, steps_per_s=(steps / elapsed if steps else None),
               peak_mem_mb=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None)
    if log:
        log(flat_eval(final, "final"), steps)
    if out_dir is not None:
        (out_dir / "results.json").write_text(json.dumps(res, indent=1))
    return res


def flat_eval(ev: dict, prefix: str) -> dict:
    out = {}
    for n, accs in ev["acc"].items():
        for p, a in accs.items():
            out[f"{prefix}/acc_b{n}_p{p}"] = a
        for p, l in ev["loss"][n].items():
            out[f"{prefix}/loss_b{n}_p{p}"] = l
    for key in ("acc_free", "loss_free"):
        for n, d in ev.get(key, {}).items():
            for p, x in d.items():
                out[f"{prefix}/{key}_b{n}_p{p}"] = x
    for n, x in ev.get("n_free", {}).items():
        out[f"{prefix}/n_free_b{n}"] = x
    for n, d in ev.get("diag", {}).items():
        for k, x in d.items():
            if isinstance(x, list):                                            # wandb gets scalars: fetch_bias -> _h{head}_o{offset}
                out.update({f"{prefix}/{k}_h{i}_o{o}_b{n}": v for i, r in enumerate(x) for o, v in enumerate(r)})
            else:
                out[f"{prefix}/{k}_b{n}"] = x
    for n, x in ev.get("wrong_default_share", {}).items():
        if x is not None:
            out[f"{prefix}/wrong_default_b{n}"] = x
    return out


def main():
    import hydra
    from hydra.core.hydra_config import HydraConfig

    @hydra.main(config_path="conf", config_name="config", version_base=None)
    def _main(cfg: DictConfig):
        import wandb
        out = Path(HydraConfig.get().runtime.output_dir)
        container = OmegaConf.to_container(cfg, resolve=True)
        wandb.init(project=cfg.wandb.project, mode=cfg.wandb.mode, name=cfg.wandb.name or f"{cfg.arm}-s{cfg.seed}",
                   config=container, dir=str(out))
        res = run(cfg, log=lambda d, s: wandb.log(d, step=s), out_dir=out)
        wandb.summary["n_params"] = res["n_params"]
        wandb.finish()
        print(json.dumps({n: res["final"]["acc"][n] for n in res["final"]["acc"]}))

    _main()


if __name__ == "__main__":
    main()
