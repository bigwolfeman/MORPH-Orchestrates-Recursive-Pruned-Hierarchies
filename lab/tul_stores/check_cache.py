"""Local CPU integration contract on the pinned Parcae mixed parent."""
from pathlib import Path
import copy

import numpy as np
from omegaconf import OmegaConf
import torch

from lab.tul_stores.cache import StoreGenerator
from lab.tul_stores.model import attach, hidden, record_ends, split_points
from unpack import parent


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = OmegaConf.load(Path(__file__).with_name("wave.yaml"))
    torch.random.default_generator.manual_seed(cfg.seed)
    base, _ = parent(cfg, "cpu")
    p, n = 136, 40
    batch = np.load(Path(cfg.stream) / "tokens.npy", mmap_mode="r")
    ids = torch.from_numpy(batch[0, :1, :p+n].astype(np.int64))
    draws = torch.rand(1, (p + n) // 8, 5)
    # Exercise every possible split on the generated suffix.
    draws[:, -5:] = 0.99999
    for j in range(5):
        draws[:, j - 5, j] = 0.
    for key, variant in cfg.variants.items():
        model = attach(copy.deepcopy(base), cfg, key).eval()
        split, _ = split_points(model, model.encoder(model.embed(ids))[1], draws)
        ends = record_ends(model, split)[0].tolist()
        if variant.routing in ("learned", "random"):
            assert split[0, -5:].tolist() == [2, 3, 4, 5, 6]
        h = hidden(model, ids, draws)[:, p // 8 - 1:].flatten(1, 2)
        logits = h @ model.embed.weight[:model.cfg.vocab_size].T
        dec = StoreGenerator(model, 1, p, n)
        forced, cached, _ = dec.generate(ids[:, :p], forced=ids[:, p:], draws=draws, record=True)
        error = (cached - logits).abs().max().item()
        changes = (cached.argmax(-1) != logits.argmax(-1)).sum().item()
        print(variant.name, "error", error, "greedy changes", changes,
              "records", len(ends), "bytes", dec.cache_bytes(), flush=True)
        assert torch.equal(forced, ids[:, p:]) and ends == dec.ends
        assert error < cfg.tol and changes == 0
        del dec, model


if __name__ == "__main__":
    main()
