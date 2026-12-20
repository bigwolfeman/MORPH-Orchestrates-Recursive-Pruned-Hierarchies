"""Paired effects of freezing the shared token table and the two encoders."""
from pathlib import Path

import hydra
import numpy as np

from lab.tul_stages import quality
from unpack import check, read, sha
from . import eval_continuation as common

TRAINABLE = {"both_frozen":(), "train_table":("embed",), "train_encoders":("lower", "upper"),
             "train_both":("embed", "lower", "upper")}
ARCHIVED = "encoder_correction"


def effects(recipe, arrays):
    """Compute a utility gain on each aligned observation before resampling."""
    def per_unit(dataset, edited=False, hits=False):
        def unit(name):
            x = arrays[f"{dataset}_{name}" + ("_ok" if hits else "")].astype(np.float64)
            return x[:,1].mean(1) if edited else x.mean((1,2))
        # Higher utility means lower loss or higher accuracy.
        a, b, c, d = [unit(name) * (1 if hits else -1) for name in TRAINABLE]
        return dict(freeze_table=((a-b)+(c-d))/2, freeze_encoders=((a-c)+(b-d))/2,
                    interaction=(a-b)-(c-d), table_minus_encoders=c-b,
                    freeze_table_given_frozen_encoders=a-b, freeze_table_given_trained_encoders=c-d,
                    freeze_encoders_given_frozen_table=a-c, freeze_encoders_given_trained_table=b-d)
    units = dict(web_loss_saved=[per_unit("web")],
                 edited_accuracy_gain=[per_unit(fam, True, True) for fam in recipe.families],
                 edited_loss_saved=[per_unit(fam, True) for fam in recipe.families])
    return {effect:{metric:quality.prior._paired(recipe.validation, [s[effect] for s in strata])
                    for metric,strata in units.items()} for effect in units["web_loss_saved"][0]}


def archive_check(recipe, cfg, step, arrays, routes, arms):
    root = Path(cfg.archive.dir)
    check(sha(root/"summary.json") == cfg.archive.summary_sha, "wrong archived local comparison")
    prior = read(root/"summary.json")
    check(prior["complete"] and not prior["partial"] and prior["quality_step"] == cfg.until
          and prior["sha"] == sha(root/"scores.npz") and prior["stream_sha"] == recipe.stream_sha,
          "invalid Encoder Correction reference")
    with np.load(root/"scores.npz", allow_pickle=False) as source:
        for k in ("pairs", "web_bucket", "chain_q", "alias_q", "web_draws", "chain_draws", "alias_draws"):
            np.testing.assert_array_equal(source[k], arrays[k])
        for family in ("web", *recipe.families):
            for suffix in ("_local", "_full"):
                np.testing.assert_array_equal(source[family+"_"+ARCHIVED+suffix],
                                              arrays[family+"_both_frozen"+suffix])
        old = {k:source[k] for k in source.files if ARCHIVED in k}
    merged = {**arrays, **old}
    check(quality._stats(recipe, merged, ARCHIVED) == prior["arms"][ARCHIVED], "reference score drift")
    saved = common.compare(recipe, merged, {**routes, ARCHIVED:prior["routes"][ARCHIVED]},
                           "both_frozen", ARCHIVED)
    error = abs(arms["both_frozen"]["web"] - prior["arms"][ARCHIVED]["web"])
    return dict(archived_step=prior["quality_step"], archived_web=prior["arms"][ARCHIVED]["web"],
                score_sha=prior["sha"], masks_equal=True, absolute_web_error=error,
                tolerance=cfg.archive.tolerance, compared_at_same_step=step == cfg.until,
                reproduced=bool(error <= cfg.archive.tolerance) if step == cfg.until else None,
                both_frozen_vs_encoder_correction=saved)


def analyze(recipe, cfg, step, arrays, routes, arms):
    estimates = effects(recipe, arrays)
    _, lo, hi = estimates["interaction"]["web_loss_saved"]
    reference = archive_check(recipe, cfg, step, arrays, routes, arms)
    return dict(effects=estimates, interaction_definition="table saving with frozen minus trained encoders",
                additive_interval_inside_margin=bool(lo >= -cfg.interaction_margin and hi <= cfg.interaction_margin),
                archived_control=reference, interpretation_ready=reference["reproduced"] is True)


@hydra.main(config_path=".", config_name="eval_factorial", version_base=None)
def main(cfg):
    from . import factorial
    check(cfg.comparison == "factorial" and tuple(cfg.arms) == tuple(TRAINABLE) == factorial.ARMS
          and cfg.archive.tolerance == 0.002 and cfg.interaction_margin == 0.01,
          "wrong factorial comparison or margins")
    common.evaluate(cfg, factorial, TRAINABLE, analyze, __file__)


if __name__ == "__main__":
    main()
