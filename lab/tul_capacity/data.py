"""One canonical 2x4096 stream and a shared long web panel for four capacity forks."""
import hashlib
import os
from pathlib import Path
import time
from typing import NamedTuple

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
import wandb

from experiments.runtime import fingerprint
from lab.tul_stages.restart import seal
from unpack import check, read, sha
from . import fork


class Layout(NamedTuple):
    tokens: np.ndarray
    valid: np.ndarray
    scored: np.ndarray
    web: np.ndarray
    order: np.ndarray


def layout(tokens, lengths, source, width):
    """Move interior quarter padding to the tail, leaving all real words in order.

    No padding is ever a decoder input preceding a scored word. A 4K row has
    one eight-token seed. The next three eight-token spans are valid history
    and take actions but have no loss. Draws follow the identical permutation.
    """
    check(width in fork.WIDTHS and tokens.shape == (2, 4096)
          and lengths.shape == (2, 4) and source.shape == (2,)
          and (lengths > 8).all() and (lengths <= 1024).all(), "bad canonical batch")
    shape = (8192 // width, width)
    valid = (np.arange(1024) < lengths[..., None]).reshape(shape)
    scored = valid & (np.arange(width) % 1024 >= 8)
    order = (~valid).argsort(1, kind="stable")
    def pack(array):
        return np.take_along_axis(array, order, axis=1)
    web = np.repeat(source == -1, 4096 // width)
    return Layout(pack(tokens.reshape(shape)), pack(valid)[:, 8:], pack(scored)[:, 8:], web, order)


def exposure(x, lengths, src):
    """Prove that the labels, valid words and canonical draw indices agree per update."""
    h = hashlib.sha256()
    total = web = 0
    for words, n, names in zip(x, lengths, src, strict=True):
        valid = np.arange(1024) < n[..., None]
        score = valid & (np.arange(1024) >= 8)
        ordered = np.flatnonzero(score)
        for width in fork.WIDTHS:
            batch = layout(words, n, names, width)
            address = batch.order + width * np.arange(len(batch.tokens))[:, None]
            np.testing.assert_array_equal(address[:, 8:][batch.scored], ordered)
            real = np.pad(batch.valid, ((0,0),(8,0)), constant_values=True)
            np.testing.assert_array_equal(address[real], np.flatnonzero(valid))
            np.testing.assert_array_equal(batch.tokens[:, 8:][batch.scored], words.ravel()[ordered])
            check((batch.valid[:, :-1] | ~batch.valid[:, 1:]).all()
                  and not (batch.scored & ~batch.valid).any(), "padding hole")
        total += int(score.sum())
        web += int(score[names == -1].sum())
        h.update(ordered.astype("<i8").tobytes())
        h.update(words.ravel()[ordered].tobytes())
    return dict(positions=x.size, scored=total, web_scored=web,
                synthetic_scored=total-web, targets_sha=h.hexdigest())


def schedule(cfg):
    check(cfg.training_steps == 512 and cfg.prefix == 8 and list(cfg.schedule_counts) == [4,4,2,4],
          "unknown mixture")
    pattern = np.repeat(np.arange(4, dtype="i1"), cfg.schedule_counts)
    rng = np.random.default_rng(cfg.schedule_seed)
    # Each 28-step block has 14 independent synthetic 4K rows.
    blocks = np.stack([rng.permutation(pattern) for _ in range((cfg.training_steps + 27)//28)])
    src = np.full((cfg.training_steps, 2), -1, dtype="i1")
    choice = np.random.default_rng(cfg.position_seed).integers(0, 2, size=cfg.training_steps//2)
    src[np.arange(0, cfg.training_steps, 2), choice] = blocks.ravel()[:len(choice)]
    check((src[1::2] == -1).all() and ((src[::2] == -1).sum(1) == 1).all(), "bad alternation")
    return src


def _read(root, names):
    root = Path(root)
    manifest = read(root/"summary.json")
    check(manifest["complete"] and manifest["wandb"] and
          manifest["data_sha"] == fingerprint(manifest["files"]), "unsealed inputs")
    for name in names:
        filename = name + ".npy"
        check(sha(root/filename) == manifest["files"][filename], f"changed {filename}")
        yield np.load(root/filename, mmap_mode="r", allow_pickle=False)


def panel(root, length):
    """Return full 3840+256 or aligned 768+256 held-out rows and route tapes."""
    x, u = _read(root, ("web", "web_draws"))
    check(length in fork.WIDTHS and x.shape == (512,4096) and u.shape == (*x.shape, 2)
          and x.dtype == np.uint16 and u.dtype == np.float32, "incorrect panel")
    return x[:, -length:].astype(np.int64), u[:, -length:].copy()


def training(root):
    root = Path(root)
    manifest = read(root/"summary.json")
    x, n, src = _read(root, ("tokens", "lengths", "source_ids"))
    check(x.shape == (512, 2, 4096) and x.dtype == np.uint16 and n.shape == (512, 2, 4)
          and src.shape == (512,2) and x.max() < 49169 and (n[src == -1] == 1024).all(),
          "invalid input stream")
    check(sha(root/"config.json") == manifest["files"]["config.json"], "data settings changed")
    np.testing.assert_array_equal(schedule(OmegaConf.create(read(root/"config.json")["settings"])), src)
    check(exposure(x, n, src) == manifest["exposure"], "scored stream mismatch")
    return (x, n, src), manifest


def _alive(cfg):
    root = Path(cfg.out).parent
    if time.time() >= cfg.stop_at or any((root/k).exists() for k in ("PAUSE", "STOP")):
        raise InterruptedError("data preparation interrupted before publication")


def _generate(cfg, out, parent, mix, hops, stream, wb):
    # Import only in the CPU process. The original generator explicitly
    # disables CUDA at import time and must never run in a training worker.
    from lab.tul_stages import stream as old
    from lab.tul_long.stream import PromptCheck
    from lab.tul_stages import quality
    src = schedule(cfg)
    web = src == -1
    n = np.full((*src.shape, 4), 1024, dtype="<u2")
    x = np.empty((*src.shape, 4096), dtype="<u2")
    train_path = old.shard(mix, cfg.train_shard)
    values = np.memmap(train_path, mode="r", dtype="<u2")
    stop = int(web.sum()) * 4096
    check(stop <= len(values), "insufficient contiguous training rows")
    x[web] = values[:stop].reshape(-1, 4096)
    eos = int(hops.task.sources[0].v.eos)
    for step, col in zip(*np.nonzero(~web), strict=True):
        _alive(cfg)
        for quarter in range(4):
            index = cfg.row_start + 8 * int(step) + 4 * int(col) + quarter
            row = hops.train_row(int(src[step, col]), index)
            check(8 < row.n <= 1024 and len(row.tokens) == 1024 and row.tokens[row.n-1] == eos
                  and row.tokens.min() >= 0 and row.tokens.max() < mix.source.vocab,
                  "incomplete synthetic quarter")
            x[step,col,quarter*1024:(quarter+1)*1024] = row.tokens
            n[step,col,quarter] = row.n
        if step % 64 == 0:
            wb.log({"generated_through": int(step)})
    check(x.max() < mix.source.vocab and int(web.sum()) == 768, "invalid training stream")
    # Keep 512 distinct long documents. Do not allow an EOS within a window.
    mix.source.eval = cfg.eval_shard
    mix.eval.prefix, mix.eval.targets, mix.eval.seed = 3840, 256, cfg.web_seed
    held, _, meta = old.web_panel(mix, eos)
    check(held.shape == (cfg.web_windows,4096) and held.max() < mix.source.vocab
          and len({row[-1024:-256].tobytes() for row in held}) == cfg.web_windows,
          "missing or repeated short prompt")
    tapes = np.random.default_rng(cfg.draw_seed).random((*held.shape,2), dtype=np.float32)
    prompts = {"short": list(held[:, -1024:-256]), "long": list(held[:, :3840])}
    for family in mix.eval.families:
        name = f"{family}_head_first_16.npz"
        check(sha(stream/name) == parent["stream"]["files"][name], "changed question fixture")
        with np.load(stream/name, allow_pickle=False) as fixture:
            tokens, positions, _ = quality.ref.depth.cases(dict(fixture))
        prompts[family] = [q[:p] for q,p in zip(tokens, positions, strict=True)]
    # Scan the real, compacted rows, including valid joins between quarters.
    packed = np.stack([layout(a,b,c,4096).tokens for a,b,c in zip(x,n,src,strict=True)])
    hits = PromptCheck(prompts).scan(packed,n.astype("i8").sum(2))
    check(not any(hits.values()), f"prompt overlap {hits}")
    measures = exposure(x,n,src)
    check(measures["web_scored"] == 768*4*1016, "web label count mismatch")
    manifests = dict(train_shard=str(train_path), train_sha=sha(train_path), start=0, stop=stop,
                     eval=meta, prompt_matches=hits, exposure=measures,
                     sources={name:int((src==i).sum()) for i,name in enumerate(mix.mix.names)})
    files = {"config.json":sha(out/"config.json")}
    for name, values in dict(tokens=x,lengths=n,source_ids=src,web=held,web_draws=tapes).items():
        path = out/(name+".npy")
        with path.open("xb") as handle:
            np.save(handle, values, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        np.testing.assert_array_equal(np.load(path, mmap_mode="r", allow_pickle=False), values)
        files[path.name] = sha(path)
    _alive(cfg)
    return dict(files=files, data_sha=fingerprint(files), **manifests)


@hydra.main(config_path=".", config_name="data", version_base=None)
def main(cfg):
    _alive(cfg)
    from lab.tul_stages import stream as old
    from lxtul.pcalm.hops import build_calm_hops
    from lxtul.pcalm.train_ae import build_source
    check(cfg.threads == 1 and cfg.web_windows == 512, "unexpected data recipe")
    torch.set_num_threads(cfg.threads)
    torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(cfg.seed)
    out = Path(cfg.out)
    check(out.is_absolute(), "use an absolute new output path")
    _, _, parent = fork.parent("twice_learned")
    mix = OmegaConf.create(parent["data_recipe"]["settings"])
    source = mix.source
    used = [*source.training, source.eval]
    check(len(set([*used, cfg.train_shard, cfg.eval_shard])) == len(used)+2
          and min(source.training) <= min(cfg.train_shard,cfg.eval_shard)
          and max(cfg.train_shard,cfg.eval_shard) < source.exclude_from
          and cfg.row_start >= mix.mix.row_start + mix.training.steps*mix.training.batch_rows,
          "overlapping training or evaluation ranges")
    ancestors = old.lineage(mix)
    stream = Path(parent["settings"]["stream"])
    check(sha(stream/"config.json") == parent["stream"]["files"]["config.json"]
          and read(stream/"config.json") == parent["data_recipe"], "changed parent stream")
    inherited = OmegaConf.load(Path(source.parent)/"config.json")
    rows, _, _, vocab, manifest, _ = build_source(inherited)
    check(vocab == source.vocab and rows.__self__.mcfg.data.tokenizer == source.tokenizer
          and manifest["seq_len"] == 1024, "tokenizer or synthetic width drift")
    hops = build_calm_hops(OmegaConf.to_container(inherited.task,resolve=True), rows, 4)
    check([k.name for k in hops.task.sources] == list(mix.mix.names), "changed synthetic sources")
    meta = dict(settings=OmegaConf.to_container(cfg,resolve=True), parent=parent["data_recipe"],
                inherited=OmegaConf.to_container(inherited,resolve=True), lineage=ancestors,
                generator=sha(Path(old.__file__)), script=sha(Path(__file__)), vocab=vocab,
                torch=str(torch.__version__), numpy=np.__version__)
    seal(out/"config.json",meta)
    with wandb.init(project=cfg.project,mode="offline",config=meta,name=out.name,dir=str(out)) as wb:
        report = _generate(cfg, out, parent, mix, hops, stream, wb)
        wb.log(report["exposure"])
        report.update(wandb=wb.id, complete=True)
    seal(out/"summary.json", report)
    print("4K capacity stream ready",report["exposure"],report["data_sha"], flush=True)


if __name__ == "__main__":
    main()
