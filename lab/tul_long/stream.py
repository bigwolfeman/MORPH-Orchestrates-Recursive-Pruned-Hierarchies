"""Replay both seed-one prefixes, then save the next consecutive mixed batches."""
import hashlib
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_key] = "1"

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
import wandb

import score_active as reference
from lxtul.pcalm.hops import HopMix, build_calm_hops
from lxtul.pcalm.train_ae import build_source
from unpack import check, read, save, sha


def digest_arrays(tokens, lengths):
    # Match the on-disk convention used by tul_stores.train.training_data.
    digest = hashlib.sha256(lengths)
    digest.update(tokens)
    return digest.hexdigest()


def prompts(cfg):
    """Use the same web windows and exact pre-answer text as the scoring code."""
    local = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    local.device = "cpu"
    # panel verifies shard SHA, nonoverlapping offsets and the complete panel SHA.
    web = reference.depth.panel(local).numpy()[:, :cfg.validation.prefix]
    panels, stamps = reference.depth.fixtures(local)
    control = read(Path(cfg.reference) / "config.json")
    check(stamps == control["hashes"], "changed binding fixtures")
    check(all(control["settings"][k] == cfg[k] for k in ("fresh", "manifest", "windows")),
          "changed reference panel")
    check(control["settings"]["validation"]["prefix"] == cfg.validation.prefix and
          control["settings"]["validation"]["targets"] == cfg.validation.targets,
          "changed web target positions")
    known = {"web": list(web)}
    for name, data in panels.items():
        ids, positions, labels = reference.depth.cases(data)
        np.testing.assert_array_equal(ids[np.arange(len(ids)), positions], labels.ravel())
        known[name] = [row[:pos] for row, pos in zip(ids, positions, strict=True)]
    return known, stamps


class PromptCheck:
    """Exact search in each unpadded row, including prompts after position zero."""

    def __init__(self, known):
        self.counts = {name: len(rows) for name, rows in known.items()}
        self.lookup = {}
        self.shortest = min(len(row) for rows in known.values() for row in rows)
        check(self.shortest >= 4, "prompt too short for index")
        for name, rows in known.items():
            for row in rows:
                x = np.asarray(row, dtype="<u2")
                np.testing.assert_array_equal(x, row)
                first = x[:4].tobytes()
                key = int.from_bytes(first, "little")
                by_size = self.lookup.setdefault(key, {})
                by_size.setdefault(len(x), {}).setdefault(x.tobytes(), set()).add(name)
        self.keys = np.array(sorted(self.lookup), dtype="<u8")

    def scan(self, data, lengths):
        # Four-token keys only filter candidates. Compare every byte of a
        # candidate with the reference before recording an occurrence.
        hits = dict.fromkeys(self.counts, 0)
        for begin in range(0, len(data), 64):
            rows = data[begin:begin+64].reshape(-1, data.shape[-1])
            valid = lengths[begin:begin+64].ravel()
            upto = rows.shape[1] - self.shortest + 4
            windows = np.lib.stride_tricks.sliding_window_view(rows[:, :upto], 4, axis=1)
            keys = windows.view("<u8")[..., 0]
            candidates = self.keys.take(self.keys.searchsorted(keys), mode="clip") == keys
            for i, start in zip(*np.nonzero(candidates), strict=True):
                for width, targets in self.lookup[int(keys[i, start])].items():
                    if start + width <= valid[i]:
                        value = rows[i, start:start+width].tobytes()
                        for name in targets.get(value, ()):
                            hits[name] += 1
        return hits


def previous(cfg, manifest, vocab):
    root = Path(cfg.previous_stream)
    old = read(root / "config.json")
    summary = read(root / "summary.json")
    check(old["manifest"] == manifest and old["vocab"] == vocab, "source metadata changed")
    for key in ("seed", "parent", "parent_sha", "prefix_steps", "prefix_digest", "revision"):
        check(old["settings"][key] == cfg[key], "previous source differs: " + key)
    old_x = np.load(root / "tokens.npy", mmap_mode="r", allow_pickle=False)
    old_n = np.load(root / "lengths.npy", mmap_mode="r", allow_pickle=False)
    check(old_x.shape == (cfg.previous_steps, cfg.training.batch_rows, cfg.training.length)
          and old_n.shape == old_x.shape[:2] and old_x.dtype == old_n.dtype == np.dtype("<u2"),
          "previous file shape or dtype changed")
    check(summary["complete"] and digest_arrays(old_x, old_n) == cfg.previous_sha == summary["data_sha"]
          and old_x.size == summary["positions"] and int(old_n.sum(dtype=np.int64)) - 8 * old_n.size
          == summary["scored"], "previous masked stream changed")
    return old_x, old_n, summary["raw"]


def materialize(source, cfg, vocab, old, screen, wb):
    t = cfg.training
    indices = torch.arange(t.length)[None]
    checks = {}
    for phase, steps in (("parent", cfg.prefix_steps), ("previous", cfg.previous_steps),
                         ("fresh", t.steps)):
        raw = hashlib.sha256()
        tokens = np.empty((steps, t.batch_rows, t.length), dtype="<u2")
        lengths = np.empty((steps, t.batch_rows), dtype="<u2")
        for i in range(steps):
            x, n = source(t.batch_rows)
            check(x.shape == tokens.shape[1:] and n.shape == lengths.shape[1:]
                  and n.min() >= 8 and n.max() <= t.length, "invalid mixed lengths")
            for value in (n, x):
                raw.update(value.contiguous().numpy())
            masked = x.masked_fill(indices >= n[:, None], 0)
            check(masked.min() >= 0 and masked.max() < vocab, "invalid token")
            tokens[i], lengths[i] = masked.numpy(), n.numpy()
            if phase == "previous":
                check(np.array_equal(old[0][i], tokens[i]) and np.array_equal(old[1][i], lengths[i]),
                      f"previous batch {i} does not replay")
            if (i + 1) % 500 == 0:
                print(phase, i + 1, flush=True)
                wb.log({phase + "/batches": i + 1})
        if phase == "parent":
            check(raw.hexdigest() == cfg.prefix_digest, "parent replay changed: " + raw.hexdigest())
        if phase == "previous":
            check(raw.hexdigest() == old[2], "previous unmasked digest changed")
        hits = screen.scan(tokens, lengths)
        checks[phase] = dict(raw=raw.hexdigest(), batches=steps, rows=lengths.size, matches=hits)
        print(phase, checks[phase], flush=True)
        check(hits["web"] == 0, "evaluation prompt found in " + phase)
    check(source.step == cfg.prefix_steps + cfg.previous_steps + t.steps, "wrong stream cursor")
    return tokens, lengths, checks


@hydra.main(config_path=".", config_name="long", version_base=None)
def main(cfg):
    out = Path(cfg.out)
    check(out.resolve() == Path(cfg.stream).resolve() != Path(cfg.previous_stream).resolve(),
          "use one new stream output directory")
    out.mkdir(exist_ok=True, parents=True)
    for file in ("config.json", "tokens.npy", "lengths.npy", "checks.json", "summary.json"):
        if (out / file).exists():
            raise FileExistsError(out / file)
    check(cfg.threads == 1, "CPU preparation needs one thread")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(cfg.seed)
    original = OmegaConf.load(Path(cfg.parent) / "config.json")
    check(original.data.source == "stream" and original.data.stream.exclude_eval_docs,
          "expected the mixed stream with evaluation documents excluded")
    rows, _, _, vocab, manifest, _ = build_source(original)
    check(manifest["seq_len"] == cfg.training.length and 0 < vocab <= 65536,
          "incompatible sequence length or vocabulary")
    hops = build_calm_hops(OmegaConf.to_container(original.task, resolve=True), rows, 4)
    check(hops is not None, "missing mixed hop source")
    source = HopMix(hops, rows)
    old = previous(cfg, manifest, vocab)
    known, hashes = prompts(cfg)
    screen = PromptCheck(known)
    config = dict(settings=OmegaConf.to_container(cfg, resolve=True), parent=OmegaConf.to_container(original),
                  manifest=manifest, vocab=vocab, script=sha(Path(__file__)), web=read(Path(cfg.manifest)),
                  fixtures=hashes, prompt_counts=screen.counts, previous_raw=old[2],
                  preparation_device="cpu", torch=str(torch.__version__), numpy=np.__version__)
    save(out / "config.json", config)
    with wandb.init(project=cfg.project, name=out.name, dir=str(out), mode="offline", config=config) as wb:
        x, n, checks = materialize(source, cfg, vocab, old, screen, wb)
        digest = digest_arrays(x, n)
        count = int(n.sum(dtype=np.int64)) - 8 * n.size
        for name, array in (("tokens", x), ("lengths", n)):
            path = out / (name + ".npy")
            with path.open("xb") as handle:
                np.save(handle, array, allow_pickle=False)
            np.testing.assert_array_equal(np.load(path, mmap_mode="r", allow_pickle=False), array)
        save(out / "checks.json", checks)
        wb.log({"targets": count, "positions": x.size, "cursor": source.step})
        result = dict(complete=True, wandb=wb.id, raw=checks["fresh"]["raw"], data_sha=digest,
                      scored=count, positions=x.size, rows=n.size, cursor=source.step,
                      stream_start=cfg.prefix_steps + cfg.previous_steps, prompt_matches=checks["fresh"]["matches"])
    save(out / "summary.json", result)
    print(result, flush=True)
    print("__DONE__", flush=True)


if __name__ == "__main__":
    main()
