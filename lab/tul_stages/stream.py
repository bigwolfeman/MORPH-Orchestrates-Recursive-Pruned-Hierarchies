"""One CPU-only stream and held-out panel for every two-stage TUL and Flat14 arm."""
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[key] = "1"

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
import wandb

from lab.tul_long.stream import PromptCheck, digest_arrays, reference
from edits import original
from lxtul.pcalm.hops import build_calm_hops
from lxtul.pcalm.train_ae import build_source
from unpack import check, read, save, sha


def schedule(cfg):
    """Shuffle the two synthetic positions independently from source identity."""
    t, m = cfg.training, cfg.mix
    check((t.steps, t.batch_rows, t.length, t.prefix) == (48000, 8, 1024, 8), "wrong exposure")
    check(list(m.counts) == [4, 4, 2, 4] and m.block == 7 and m.synthetic == 2,
          "wrong synthetic mixture")
    rng = np.random.default_rng(m.schedule_seed)
    pattern = np.repeat(np.arange(len(m.names), dtype="i1"), m.counts)
    groups = (t.steps + m.block - 1) // m.block
    shuffled = np.stack([rng.permutation(pattern) for _ in range(groups)])
    slots = shuffled.reshape(-1, m.synthetic)[:t.steps]
    order = np.random.default_rng(m.position_seed).random((t.steps, t.batch_rows)).argsort(1)
    src = np.full(order.shape, -1, dtype="i1")
    np.put_along_axis(src, order[:, :m.synthetic], slots, axis=1)
    check(np.all((src == -1).sum(1) == 6), "missing web row")
    for i, count in enumerate(m.counts):
        check(np.all((src[:-1] == i).reshape(-1, m.block * t.batch_rows).sum(1) == count),
              "wrong source count in block")
    np.testing.assert_array_equal(src[-1, order[-1, :2]], shuffled[-1, :2])
    return src


def shard(cfg, index):
    return Path(cfg.source.shards) / f"shard_{index:05d}.bin"


def lineage(cfg):
    """Each parent streams Arrow documents in order, dropping eval docs in file zero."""
    s = cfg.source
    reserved = [*s.training, s.eval]
    check(len(set(reserved)) == len(reserved) and 1 < min(reserved)
          and max(reserved) < s.exclude_from, "overlapping shard assignments")
    # Count only files 1..first-1, so even excluding all of file zero is safe.
    before = sum(shard(cfg, i).stat().st_size // 2 for i in range(1, min(reserved)))
    rows = []
    for path in (s.parent, s.flat):
        current = Path(path)
        while current is not None:
            c = read(current / "config.json")
            check(c["data"]["source"] == "stream" and c["data"]["stream"]["exclude_eval_docs"],
                  "unexpected parent source " + str(current))
            t = c["training"]
            rows.append(dict(directory=str(current), batches=t["steps"], batch=t["batch_rows"],
                             sha=sha(current / "config.json")))
            current = Path(t["init_from"]).parent if t.get("init_from") else None
    prior = read(Path(s.extension) / "summary.json")
    check(prior["complete"] and prior["cursor"] == 15000, "missing preceding mixed continuation")
    largest = max([prior["cursor"] * cfg.training.batch_rows] +
                  [r["batches"] * r["batch"] for r in rows])
    check(before > largest * (cfg.training.length + 1) and cfg.mix.row_start > largest,
          "overlapping parent data range")
    return dict(parents=rows, earlier_mixed_cursor=prior["cursor"],
                prior_max_rows=largest, intervening_token_lower_bound=before)


def web_panel(cfg, eos):
    e = cfg.eval
    path = shard(cfg, cfg.source.eval)
    arr = np.memmap(path, mode="r", dtype="<u2")
    boundaries = np.flatnonzero(arr == eos)
    check(boundaries[-1] == len(arr) - 1, "incomplete held-out shard")
    starts = np.r_[0, boundaries[:-1] + 1]
    width = e.prefix + e.targets
    rng = np.random.default_rng(e.seed)
    # One contiguous window per distinct eligible document. Randomize the
    # document order before pairing adjacent records for the exchange.
    eligible = np.flatnonzero(boundaries - starts >= width)
    docs = rng.choice(eligible, size=e.windows, replace=False)
    offsets = rng.integers(starts[docs], boundaries[docs] - width + 1)
    panel = np.stack([arr[i:i+width] for i in offsets])
    check(len({row[:e.prefix].tobytes() for row in panel}) == e.windows and
          not (panel == eos).any(), "repeated or crossing web prompt")
    pairs = np.arange(e.windows, dtype="<i8").reshape(-1, 2)
    info = dict(shard=str(path), sha=sha(path), docs=docs.tolist(), eos=eos,
                offsets=offsets.tolist(), eligible=len(eligible), width=width)
    return panel, pairs, info


def questions(cfg, hops, out):
    """Reuse the original second-link swap generator, including both reference solvers."""
    e = cfg.eval
    maker = original(Path(cfg.source.bindings))
    panels, prompts = [], {}
    for i, family in enumerate(e.families):
        name = f"{family}_{e.order}_{e.length}.npz"
        data = maker.dataset(hops.task.sources[i], i, e.length, e.order, e)
        tokens, pos, _ = reference.depth.cases(data)
        prompts[family] = [x[:n] for x, n in zip(tokens, pos, strict=True)]
        check(len({p.tobytes() for p in prompts[family]}) == len(tokens),
              "repeated binding question")
        with np.load(Path(cfg.source.prior_bindings) / name, allow_pickle=False) as old:
            prior = {p.tobytes() for p in old["prefix"][:, 0]}
            check(all(p.tobytes() not in prior for p in data["prefix"][:, 0]),
                  "reused binding document")
        np.testing.assert_array_equal(np.bincount(pos % 8)[[2, 6]], [512, 512])
        with (out / name).open("xb") as f:
            np.savez_compressed(f, **data)
        panels.append(name)
    return panels, prompts


def web_rows(cfg, x, web):
    """Use whole rows, discard incomplete shard tails and retain source offsets."""
    count = int(web.sum())
    t = cfg.training
    dest = x.reshape(-1, t.length)
    positions = np.flatnonzero(web)
    info = []
    cursor = 0
    for number in cfg.source.training:
        path = shard(cfg, number)
        values = np.memmap(path, mode="r", dtype="<u2")
        n = min(count - cursor, values.size // t.length)
        check(n > 0, "empty training shard")
        block = values[:n*t.length].reshape(n, t.length)
        check(int(block.max()) < cfg.source.vocab, "non-vocabulary web token")
        dest[positions[cursor:cursor+n]] = block
        info.append(dict(shard=str(path), sha=sha(path), offset=0, stop=n*t.length,
                         first_web_row=cursor, rows=n, stride=t.length))
        cursor += n
    check(cursor == count, "insufficient web rows")
    return info


def synthesize(cfg, src, hops, x, lengths, wb):
    # Match CalmHops.train_row's original seed tuple with a fresh absolute
    # row range. Save the derivation for reconstruction after any checkpoint.
    for i, (step, col) in enumerate(zip(*np.nonzero(src >= 0), strict=True), 1):
        absolute = cfg.mix.row_start + int(step) * cfg.training.batch_rows + int(col)
        row = hops.train_row(int(src[step, col]), absolute)
        check(cfg.training.prefix < row.n <= cfg.training.length,
              "invalid synthetic length")
        valid = row.tokens[:row.n]
        check(valid.min() >= 0 and valid.max() < cfg.source.vocab, "invalid synthetic token")
        x[step, col, :row.n] = valid
        lengths[step, col] = row.n
        if i % 2000 == 0:
            wb.log({"synthetic_rows": i})
            print("synthetic rows", i, flush=True)


@hydra.main(config_path=".", config_name="stream", version_base=None)
def main(cfg):
    check(cfg.threads == 1 and cfg.device == "cpu", "CPU-only preparation")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(cfg.seed)
    out, t, s = Path(cfg.out), cfg.training, cfg.source
    out.mkdir(parents=True, exist_ok=True)
    parents = lineage(cfg)
    parent = OmegaConf.load(Path(s.parent) / "config.json")
    rows, _, _, vocab, manifest, _ = build_source(parent)
    check(rows.__self__.mcfg.data.tokenizer == s.tokenizer and vocab == s.vocab
          and manifest["seq_len"] == t.length, "different data or tokenizer")
    hops = build_calm_hops(OmegaConf.to_container(parent.task, resolve=True), rows, 4)
    check([src.name for src in hops.task.sources] == list(cfg.mix.names), "source order drift")
    config = dict(settings=OmegaConf.to_container(cfg, resolve=True), parent=OmegaConf.to_container(parent),
                  lineage=parents, source=manifest, script=sha(Path(__file__)),
                  binding_generator=sha(Path(s.bindings)/"bindings.py"),
                  torch=str(torch.__version__), numpy=np.__version__)
    save(out / "config.json", config)
    with wandb.init(project=cfg.project, mode="offline", name=out.name, dir=str(out), config=config) as wb:
        src = schedule(cfg)
        web = src == -1
        panel, pairs, meta = web_panel(cfg, int(hops.task.sources[0].v.eos))
        panels, prompts = questions(cfg, hops, out)
        prompts["web"] = list(panel[:, :cfg.eval.prefix])
        meta.update(binding_seed=cfg.eval.base_seed, order_seed=cfg.eval.order_seed,
                    panels=panels, pairing="adjacent", synthetic_start=cfg.mix.row_start)
        x = np.zeros((*src.shape, t.length), dtype="<u2")
        n = np.full(src.shape, t.length, dtype="<u2")
        meta["train"] = web_rows(cfg, x, web)
        save(out / "eval.json", meta)
        print("reference panels and web ranges ready", flush=True)
        synthesize(cfg, src, hops, x, n, wb)
        check(sha(s.panel) == s.panel_sha, "changed earlier evaluation")
        with np.load(s.panel, allow_pickle=False) as old:
            prompts["prior_web"] = list(old["tokens"][:, :cfg.eval.prefix])
        prior = read(Path(s.extension) / "config.json")
        old_web = reference.depth.panel(OmegaConf.create({**prior["settings"], "device": "cpu"}))
        prompts["prior_71"] = list(old_web[:, :cfg.eval.prefix].numpy())
        screen = PromptCheck(prompts)
        hits = screen.scan(x, n)
        check(not any(hits.values()), f"known held-out prompt overlap: {hits}")
        fresh = PromptCheck({"web": prompts["web"]})
        for key in ("previous", "extension"):
            directory = Path(s[key])
            previous = np.load(directory / "tokens.npy", mmap_mode="r", allow_pickle=False)
            lengths = np.load(directory / "lengths.npy", mmap_mode="r", allow_pickle=False)
            hits[key] = fresh.scan(previous, lengths)["web"]
            check(hits[key] == 0, "new panel repeats " + key)
        scored = n.astype(np.int64) - t.prefix
        web_scored = int(scored[web].sum())
        check(web_scored == 292608000 and int(scored[:12000][web[:12000]].sum()) == 73152000,
              "wrong web exposure")
        arrays = dict(tokens=x, lengths=n, source_ids=src, web_mask=web, web=panel, pairs=pairs)
        files = {name: sha(out / name) for name in [*panels, "config.json", "eval.json"]}
        for label, arr in arrays.items():
            path = out / (label + ".npy")
            with path.open("xb") as handle:
                np.save(handle, arr, allow_pickle=False)
            np.testing.assert_array_equal(np.load(path, mmap_mode="r", allow_pickle=False), arr)
            files[path.name] = sha(path)
        result = dict(complete=True, wandb=wb.id, scored=int(scored.sum()), data_sha=digest_arrays(x, n),
                      positions=x.size, rows=src.size, web_scored=web_scored,
                      synthetic_scored=int(scored[~web].sum()), files=files, prompt_matches=hits,
                      source_counts={name: int((src == i).sum()) for i, name in enumerate(cfg.mix.names)})
        wb.log({k: result[k] for k in ("scored", "web_scored", "synthetic_scored", "positions")})
    save(out / "summary.json", result)
    print(result, flush=True)
    print("__DONE__", flush=True)


if __name__ == "__main__":
    main()
