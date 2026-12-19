"""Check real eager token, group, revision and sampling paths against the packed model."""
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from . import model
from .cache import StageDecoder


def _match(cfg, m, tokens, draws, p):
    t = tokens.size(1)
    packed, trace = model.hidden(m, tokens, draws, return_plan=True)
    table = m.embed.weight[:m.cfg.vocab_size]
    gold = packed[:, p-8:] @ table.T
    decoder = StageDecoder(m, p, t-p)
    marks = []
    emitted, logits, local, full = decoder.generate(
        tokens[:, :p], draws=draws, forced=tokens[:, p:], mark=marks.append, record=True)
    assert marks == ["prefill", "first"] and torch.equal(emitted, tokens[:, p:])
    assert torch.equal(local, trace.local) and torch.equal(full, trace.full)
    assert decoder.length == int(full.sum()) and decoder.local_count == int(local.sum())
    assert decoder.open_tokens == int(trace.stats["open_tokens"])
    assert decoder.open_groups == int(trace.stats["open_groups"])
    assert decoder.bb.end == int(trace.ends.max()) and decoder.cursor == t
    error = float((logits - gold).abs().max())
    changes = int((logits.argmax(-1) != gold.argmax(-1)).sum())
    print(m.variant.name, p, t-p, "max error", error, "greedy", changes, "full", decoder.length,
          "open", decoder.open_tokens, decoder.open_groups, "bytes", decoder.cache_bytes(), flush=True)
    assert error < cfg.tol and changes == 0

    # Pause in an unfinished segment and continue without replaying any token.
    decoder.prefill(tokens[:, :p], draws[:, :p])
    split = p + (t-p)//2
    partial = []
    for lo, hi in ((p, split), (split, t)):
        partial.append(decoder._decode(draws[:, lo:hi], tokens[:, lo:hi], None, None, True, table))
    assert torch.equal(torch.cat(partial, 1), logits)
    assert torch.equal(local, decoder.local) and torch.equal(full, decoder.full)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = Path(__file__).parent
    cfg = OmegaConf.merge(OmegaConf.load(root / "stages.yaml"), OmegaConf.load(root / "model.yaml"))
    cfg.device = "cpu"
    m = model.build(cfg, "twice_learned").eval()
    web = np.load(Path(cfg.stream) / "web.npy", mmap_mode="r", allow_pickle=False)
    x = torch.tensor(web[:1], dtype=torch.long)
    rng = torch.Generator().manual_seed(cfg.policy.eval_draw_seed)
    # Enable both learned heads before the trained checkpoint is available.
    for layer in (m.lower, m.upper):
        layer.boundary.weight.normal_(generator=rng, std=0.03)
    draws = torch.rand(*x.shape, 2, generator=rng)
    for arm in cfg.variants.values():
        m.variant = arm
        _match(cfg, m, x[:, :792], draws[:, :792], 768)

    m.variant = cfg.variants.twice_learned
    # Two seed records, no subsequent prompt revisions, then enough
    # consecutive closes to cross a wrap. Close on the final word.
    cases = draws[:, :60].clone()
    cases[:, 8:33] = 0.99999
    cases[:, 33:] = 0.
    _match(cfg, m, x[:, :60], cases, 23)
    # Start inside an open group after a local correction. Leave both
    # the final group and the current thought open at request end.
    cases[:, 8:23] = 0.
    cases[:, 23:, 1] = 0.99999
    cases[:, 23:, 0] = 0.
    cases[:, 26:40, 0] = 0.99999
    cases[:, -4:, 0] = 0.99999
    _match(cfg, m, x[:, :60], cases, 35)
    # Shortest legal prompt, an actual seeded sample and a longer request
    # must agree on every common decision and sampled token.
    prefixes = []
    for n in (15, 32):
        dec = StageDecoder(m, 8, n)
        ids = dec.generate(x[:, :8], draws=draws[:, :8+n],
                           rng=torch.Generator().manual_seed(cfg.validation.sample_seed))
        prefixes.append((ids, dec.local, dec.full))
    for a, b in zip(*prefixes, strict=True):
        assert torch.equal(a, b[:, :a.size(1)])
    print("Matched seeded sampling and decisions at both stopping lengths", flush=True)


if __name__ == "__main__":
    main()
