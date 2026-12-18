"""Pinned autoregressive control for the deferred publication comparison.

Use the existing Parcae prefill and append implementation for generation.
At quality time project only the requested prediction rows onto the full,
unpadded vocabulary. A 128+16 case checks both paths against GPT.forward.
"""
import dataclasses
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.nn import functional as F

import score_active as ref
import parcae_lm
from lxtul.build import shape_of
from lxtul.pcalm.ar_cache import FlatDecoder
from lxtul.pcalm.ar_train import hidden
from lab.tul_stores.quality import _arm, _control, contrast


SHA256 = "408b589d6cd58fcb74889e82cf26476076cdd2730d3e09103a1d65e7cc30c8c4"


def load(cfg):
    """Refuse a substituted checkpoint, tokenizer, training stage or head."""
    path = Path(cfg.flat.path)
    ref.check(cfg.flat.sha == SHA256 and ref.sha(path) == SHA256, "wrong Flat14 weights")
    original = ref.read(path.parent / "config.json")
    summary = ref.read(path.parent / "summary.json")
    ref.check(original["vocab"] == original["data"]["vocab_size"] ==
              original["model_config"]["vocab_size"] == cfg.flat.vocab_size,
              "Flat14 vocabulary differs from its training record")
    # The training builder pins model.cuda() unconditionally. Reconstruct
    # its exact GPT config on the CPU, then move to the requested device.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    training = OmegaConf.create(checkpoint["config"])
    shape = shape_of(training)
    c = parcae_lm.create_config(
        original["model_config"]["name"], n_embd=shape.n_embd,
        num_attention_heads=shape.num_attention_heads, num_key_value_heads=shape.num_key_value_heads,
        intermediate_size=shape.intermediate_size, n_layer=training.arm.layers,
        vocab_size=training.data.vocab_size, block_size=shape.block_size, use_fused_head=False)
    model = c.construct_model(gradient_checkpointing=False)
    ref.check(json.loads(json.dumps(dataclasses.asdict(c), default=str)) == original["model_config"],
              "reconstructed GPT config differs from the training record")
    ref.check(c.vocab_size == training.data.vocab_size == cfg.flat.vocab_size and
              c.n_layer == training.arm.layers == 14 and training.arm.name == "flat14" and
              training.run.seed == cfg.seed == 1 and training.task.kind == "hops" and
              training.training.steps == checkpoint["step"] == summary["steps"] == 20000 and
              sum(p.numel() for p in model.parameters()) == summary["params"] and
              c.tie_embeddings and c.logit_softcap is None and not c.use_fused_head,
              "Flat14 mixed training or projection contract changed")
    model.load_state_dict(checkpoint["model"], strict=True)
    # The original weights remain in fp32. Keep their parameter
    # attributes intact so the no_grad autocast cache can reuse bf16 casts.
    return model.eval().to(cfg.device)


class FlatGenerator:
    """Accept TUL request marks and pass the caller's generator through to FlatDecoder.

    With record=True return (tokens, next-token logits, consumed input count).
    For CUDA graph capture supply the device's default generator. No seed
    or generator state is changed explicitly inside this wrapper.
    """

    def __init__(self, model, batch, prefix, outputs):
        ref.check(outputs > 0 and outputs % 4 == 0 and prefix > 0, "invalid output length")
        self.prefix, self.outputs = prefix, outputs
        self.decoder = FlatDecoder(model, batch, prefix + outputs - 1, model.config.vocab_size)

    @property
    def length(self):
        return self.decoder.length

    def cache_bytes(self):
        return self.decoder.cache_bytes()

    def generate(self, ids, *, forced=None, rng=None, mark=None, record=False):
        ref.check(ids.shape[1] == self.prefix and (forced is None) != (rng is None),
                  "Flat14 expects a matching prompt and one of forced IDs or a generator")

        def callback(stage, i):
            if i == 0:
                if stage == "prefill":
                    mark("prefill")
                elif stage == "token":
                    mark("first")

        result = self.decoder.generate(
            ids, self.outputs // 4, mode="teacher" if forced is not None else "sample",
            forced=forced, generator=rng, return_logits=record,
            mark=callback if mark is not None else None,
        )
        ref.check(self.length == self.prefix + self.outputs - 1, "wrong Flat14 terminal position")
        if record:
            return result.tokens, result.logits, self.length
        return result.tokens


def _project(model, states):
    # This is the tied, uncapped native inference head. Padding classes
    # must not compete with the same real classes used by the TUL mouth.
    table = model.transformer.wte.weight[:model.config.vocab_size]
    return (states @ table.T).float()


@torch.no_grad()
def parity(cfg, model, ids):
    """At position t-1 the GPT predicts token t, including the first output."""
    p, n = 128, 16
    ref.check(ids.ndim == 2 and ids.size(0) and ids.size(1) >= p + n,
              "missing short Flat14 parity request")
    case = ids[:1, :p+n]
    reports = {}
    for dt in ("fp32", "bf16"):
        with torch.autocast(case.device.type, dtype=torch.bfloat16, enabled=dt == "bf16"):
            dec = FlatGenerator(model, 1, p, n)
            marks = []
            tokens, cached, length = dec.generate(
                case[:, :p], forced=case[:, p:], mark=marks.append, record=True)
            ref.check(marks == ["prefill", "first"] and torch.equal(tokens, case[:, p:]) and
                      length == p + n - 1 and dec.cache_bytes() > 0, "bad Flat14 forced trajectory")
            native = model(case[:, :-1], return_logits=True)["logits"][:, p-1:, :cfg.flat.vocab_size].float()
            scored = _project(model, hidden(model, case[:, :-1])[:, p-1:])
            row = reports[dt] = dict(tokens=n, consumed=length, cache=dec.cache_bytes())
            for name, actual in (("cached", cached), ("projected", scored)):
                ref.check(actual.shape == native.shape == (1, n, cfg.flat.vocab_size),
                          "Flat14 parity shape mismatch")
                err = float((native - actual).abs().max())
                changes = int((native.argmax(-1) != actual.argmax(-1)).sum())
                row[name] = dict(max_error=err, greedy_changes=changes)
                ref.check(np.isfinite(err) and (dt == "bf16" or
                          (err < min(0.001, cfg.tol) and changes == 0)),
                          f"Flat14 {dt} {name} parity failed {row}")
    return reports


def _questions(cfg, model, fixture):
    # Match document, clean/edit variant and head order in the TUL archive.
    ids, positions, labels = ref.depth.cases(fixture)
    np.testing.assert_array_equal(ids[np.arange(len(ids)), positions], labels.reshape(-1))
    size = cfg.validation.eval_batch
    losses, hits = [], []
    for i in range(0, len(ids), size):
        x = torch.as_tensor(ids[i:i+size], device=cfg.device)
        q = torch.as_tensor(positions[i:i+size], device=x.device, dtype=torch.long)
        row = torch.arange(len(x), device=x.device)
        gold = x[row, q]
        states = hidden(model, x[:, :-1])[row, q-1]
        if i == 0:
            future = torch.arange(x.size(1), device=x.device)[None] >= q[:, None]
            other = torch.where(future, (x + 87) % cfg.flat.vocab_size, x)
            ref.check(torch.equal(states, hidden(model, other[:, :-1])[row, q-1]),
                      "unseen suffix changed Flat14 answer")
        logits = _project(model, states)
        losses.append(F.cross_entropy(logits, gold, reduction="none"))
        hits.append(logits.argmax(-1) == gold)
    return (torch.cat(losses).cpu().numpy().reshape(labels.shape),
            torch.cat(hits).cpu().numpy().reshape(labels.shape))


def _web(cfg, model, rows):
    v = cfg.validation
    losses = []
    for x in rows.split(v.eval_batch):
        logits = _project(model, hidden(model, x[:, :-1])[:, v.prefix-1:])
        y = x[:, v.prefix:]
        loss = F.cross_entropy(logits.flatten(0, 1), y.reshape(-1), reduction="none")
        losses.append(loss.reshape(len(x), v.targets // 8, 8))
        del logits
    return torch.cat(losses).cpu().numpy()


@torch.no_grad()
def score(cfg, model, out, wb):
    """Return full-vocabulary losses and paired contrasts. Positive favors Flat14."""
    ref.check(not model.training and cfg.windows == 512 and
              (cfg.validation.prefix, cfg.validation.targets) == (768, 128),
              "quality requires the original 512-window panel and frozen model")
    panels, hashes = ref.depth.fixtures(cfg)
    arrays = _control(cfg, ref, panels, hashes)
    windows = ref.depth.panel(cfg)
    checks = parity(cfg, model, windows)
    with torch.autocast(windows.device.type, dtype=torch.bfloat16):
        for fam in cfg.families:
            key = fam + "_flat14"
            arrays[key], arrays[key + "_ok"] = _questions(cfg, model, panels[fam + "_head_first_16"])
            print("Flat14 scored", fam, flush=True)
        arrays["web_flat14"] = _web(cfg, model, windows)
    arms = {k: _arm(cfg, arrays, k) for k in ("all_active", "flat14")}
    contrasts = {"flat14_vs_all_active": contrast(cfg, arrays, "flat14")}
    dest = Path(out) / "flat_scores.npz"
    with dest.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    wb.log({f"flat14/{metric}": arms["flat14"][metric]
            for metric in ("web", "clean_accuracy", "edited_accuracy", "edited_loss")})
    exposure = ref.read(Path(cfg.flat.path).parent / "summary.json")
    return dict(arms=arms, contrasts=contrasts, sha=ref.sha(dest), hashes=hashes,
                parity=checks, checkpoint_sha=cfg.flat.sha,
                flat_mixed_positions=exposure["tokens_seen"], flat_mixed_steps=exposure["steps"],
                all_active_additional_steps=cfg.training.steps)
