"""Read-only 12k parents and loadable, independent capacity-study checkpoints."""
from pathlib import Path

import torch
from omegaconf import OmegaConf

from lab.tul_deferred import flat
from lab.tul_stages import model as stages
from unpack import check, read, sha

HERE = Path(__file__).resolve().parent
KEYS = ("flat14", "twice_learned")
WIDTHS = (1024, 4096)
START = 12000
END = START + 512


def parent(key):
    check(key in KEYS, "unexpected capacity parent")
    spec = OmegaConf.load(HERE/"parents.yaml")[key]
    path = Path(spec.path)
    info = read(path.parent/"config.json")
    check(info["settings"]["until"] == START and key in info["params"],
          "unexpected parent trial")
    return path, spec.sha, info


def snapshot(path, expected=None):
    path = Path(path)
    digest = read(path.with_suffix(".digest.json"))
    check(path.stat().st_size == digest["bytes"] and
          (expected is None or expected == digest["sha"]) and sha(path) == digest["sha"],
          f"checkpoint digest mismatch {path}")
    state = torch.load(path, weights_only=False, mmap=True, map_location="cpu")
    check(state["step"] == digest["step"] == state["curve"][-1]["step"], "stale cursor")
    return state


def recipe_for(info, length, device):
    check(length in WIDTHS, "capacity study requires 1K or 4K")
    recipe = OmegaConf.create(info["settings"])
    recipe.device = str(device)
    recipe.training.length = length
    recipe.training.batch_rows = 8192 // length
    recipe.resume = None
    return recipe


def extend(m, key, length):
    """Grow the Flat14 persistent rotary buffer after restoring native weights.

    TUL has no fixed rotary storage. The packed reader constructs tables and
    masks against actual record counts on each call. Check that even its
    maximum legal padded size has a table with the correct lower positions.
    """
    check(length in WIDTHS and key in KEYS, "unexpected width or model")
    if key == "flat14":
        old = m.freqs_cis
        c = m.config
        check(not m.gradient_checkpointing and not c.use_abacus and c.randomize_positions_from is None
              and old.size(1) == c.block_size == m.max_seq_length and c.block_size >= 1024,
              "unsupported Flat14 position settings")
        if length > c.block_size:
            c.block_size = m.max_seq_length = length
            new = m._precompute_freqs_cis().to(device=old.device, dtype=old.dtype)
            check(new.size(1) == length, "Flat14 rotary table truncated")
            # The stored prefix may have been built on a different device.
            torch.testing.assert_close(new[:, :old.size(1)], old, rtol=0, atol=0.001)
            new[:, :old.size(1)].copy_(old)
            m.freqs_cis = new
        check(m.freqs_cis.size(1) >= length and torch.equal(m.freqs_cis[:, :old.size(1)], old),
              "Flat14 changed existing positions")
        return
    bb = m.backbone
    check(bb._plan()[:2] == (16, 6) and bb.schedule.grad_passes == 2
          and bb.needs_detail and m.detail.kind == "full", "wrong TUL schedule")
    size = m.design.full_bucket
    padded = ((length - 6 + size - 1) // size) * size
    tables = bb._tables(padded, m.embed.weight)
    original = bb._tables(1024, m.embed.weight)
    check(all(x.size(0) == padded and torch.equal(x[:1024], y)
              for x, y in zip(tables, original, strict=True)), "TUL rotary table changed or truncated")


def build(key, recipe):
    return flat.load(recipe) if key == "flat14" else stages.build(recipe, key)


def load(key, length, checkpoint=None, *, device="cuda"):
    """Load a 12k parent or a single capacity fork, never both on the GPU."""
    path, digest, info = parent(key)
    recipe = recipe_for(info, length, device)
    m = build(key, recipe)
    if checkpoint is None:
        state = snapshot(path, digest)
        check(state["step"] == START, "wrong 12k parent")
        m.load_state_dict(state["models"][key], strict=True)
        extend(m, key, length)
    else:
        state = snapshot(checkpoint)
        spec = state["signature"]["capacity"]
        check(spec["key"] == key and spec["length"] == length and
              state["signature"]["parent_sha"] == digest and START < state["step"] <= END
              and set(state["models"]) == {key}, "wrong capacity fork")
        extend(m, key, length)
        m.load_state_dict(state["models"][key], strict=True)
    if key == "twice_learned":
        m.backbone.set_step(recipe.base_updates + state["step"])
    return m.eval(), recipe, state["step"]
