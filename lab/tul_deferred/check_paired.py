"""CPU equivalence check against two ordinary all-active cache appends."""
from pathlib import Path
import json

import numpy as np
from omegaconf import OmegaConf
import torch

from lab.tul_deferred.paired import PairHistory
from span_cache import SpanBackbone, SpanMouth
from unpack import check, parent


class _Trace(PairHistory):
    def reset(self):
        super().reset()
        self.widths = []
        self.reads = []

    def _step(self, x, *args):
        self.widths.append(x.size(0))
        return super()._step(x, *args)

    def _finish(self, states, start):
        self.reads.append(start)
        return super()._finish(states, start)


def _logits(mouth, condition, tokens, table):
    # Predict the next four words, using real commits between predictions.
    states = [mouth.begin(condition, tokens[:, :0])]
    for j in range(3):
        states.append(mouth.advance_with(tokens[:, j], condition))
    return torch.stack(states, dim=1) @ table.T


@torch.no_grad()
def compare(model, ids, prefix, pairs, tol):
    batch = ids.size(0)
    capacity = prefix // 4 + 2 * pairs
    check(prefix % 8 == 0 and ids.size(1) >= prefix + 8 * pairs + 4, "bad token layout")
    serial = SpanBackbone(model, batch, capacity, "refresh")
    paired = _Trace(model, batch, capacity, "refresh")
    table = model.embed.weight[:model.cfg.vocab_size]
    mouth = SpanMouth(model.mouth)
    errors = {}

    def agree(key, a, b):
        check(a.shape == b.shape, "different shape: " + key)
        error = float((a.float() - b.float()).abs().max())
        check(error < tol, f"{key} mismatch {error} at record {paired.length}")
        errors[key] = max(errors.get(key, 0.), error)

    agree("prefill", paired.start(ids[:, :prefix]), serial.start(ids[:, :prefix]))
    delayed = 0
    wraps = 0
    for j in range(pairs):
        offset = prefix + 8 * j
        observed = ids[:, offset:offset + 8]
        left = serial.consume(observed[:, :4])
        right = serial.consume(observed[:, 4:])
        start = paired.length
        paired.widths.clear()
        paired.reads.clear()
        if j % 4 == 2:
            # Make a normal append read the history produced by a pair.
            agree("left", paired.consume(observed[:, :4]), left)
            trial = paired.consume(observed[:, 4:])
            check(paired.widths == [batch] * 12 and paired.reads == [start, start + 1],
                  "ordinary dispatch count changed")
        else:
            delayed += 1
            wraps += int(start % paired.groups == 0)
            trial = paired.consume_pair(observed)
            check(paired.widths == [batch] + [2 * batch] * 5 + [batch],
                  "expected actual seven-dispatch wavefront")
            check(paired.reads == [start + 1], "unexpected coda or detail reads")
        agree("right", trial, right)
        n = start + 2
        check(serial.length == paired.length == n and
              serial.detail.length == paired.detail.length == 4 * n, "cache cursor drift")
        # The current append consumes the first n-1 columns, then writes n.
        agree("versions", paired._kv[..., :n, :], serial._kv[..., :n, :])
        agree("live", paired._live[..., :n-1, :], serial._live[..., :n-1, :])
        agree("tail", paired.detail.tail, serial.detail.tail)
        agree("detail", paired.detail.storage[:, :, :4*n], serial.detail.storage[:, :, :4*n])
        after = ids[:, offset + 8:offset + 12]
        expected = _logits(mouth, right, after, table)
        result = _logits(mouth, trial, after, table)
        agree("logits", result, expected)
        check(torch.equal(expected.argmax(-1), result.argmax(-1)), "greedy prediction changed")
    check(0 < delayed < pairs and wraps > 0, "missing immediate control or cyclic wrap")
    check(paired.cache_bytes() == serial.cache_bytes(), "cache size increased")
    return dict(batch=batch, prefix=prefix, paired=delayed, ordinary=pairs - delayed,
                wraps=wraps, matched_greedy=batch * pairs * 4, max_abs=errors,
                cache_bytes=paired.cache_bytes())


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "tul_stores/wave.yaml")
    model, _ = parent(cfg, "cpu")
    model.eval()
    stream = np.load(Path(cfg.stream) / "tokens.npy", mmap_mode="r")
    ids = torch.from_numpy(stream[0, :2].astype(np.int64))
    for batch, prefix in ((1, 768), (2, 136)):
        print(json.dumps(compare(model, ids[:batch], prefix, 10, cfg.tol)), flush=True)


if __name__ == "__main__":
    main()
