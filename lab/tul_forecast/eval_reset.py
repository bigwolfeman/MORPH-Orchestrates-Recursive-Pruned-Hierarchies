"""Persistent Forecast vs Encoder Reset. The reset signal acts on the following target."""
import hydra
import numpy as np

from unpack import check
from . import eval_continuation as common

CANDIDATE, CONTROL = "persistent_forecast", "encoder_reset"
TRAINABLE = {CANDIDATE:(), CONTROL:()}


def reset_savings(v, candidate, control, full):
    """Resample whole windows together and recompute each stratum's token-weighted mean."""
    n = len(candidate)
    a, b = (x.reshape(n, v.targets).astype(np.float64) for x in (candidate, control))
    check(full.shape == (n, v.prefix + v.targets) and full.dtype == np.bool_, "bad full mask")
    first = full[:,v.prefix-1:-1]
    check(first.shape == a.shape and first.any() and (~first).any(), "missing target type")
    masks = (first, ~first)
    counts = np.column_stack([m.sum(1) for m in masks])
    savings = np.column_stack([((b-a)*m).sum(1) for m in masks])
    point = savings.sum(0)/counts.sum(0)
    np.testing.assert_allclose(np.average(point, weights=counts.sum(0)), (b-a).mean(), atol=1e-12)
    draws = np.empty((v.draws,2), dtype=np.float64)
    rng = np.random.default_rng(v.bootstrap_seed)
    for start in range(0, v.draws, 512):
        chunk = draws[start:start+512]
        idx = rng.integers(n, size=(len(chunk),n))
        denom = counts[idx].sum(1)
        check((denom > 0).all(), "bootstrap sample lacked a target type")
        chunk[:] = savings[idx].sum(1) / denom

    def interval(mean, sample):
        return [float(mean), *np.quantile(sample, [.025,.975]).tolist()]

    result = {}
    for i, name in enumerate(("first_after_reset", "other")):
        mask = masks[i]
        result[name] = dict(targets=int(mask.sum()), windows=int(mask.any(1).sum()),
                            persistent_forecast=float(a[mask].mean()), encoder_reset=float(b[mask].mean()),
                            web_loss_saved=interval(point[i], draws[:,i]))
    result["first_minus_other"] = interval(point[0]-point[1], draws[:,0]-draws[:,1])
    result["resampling"] = "paired whole web windows, pooled target counts per stratum"
    return result


def analyze(recipe, cfg, step, arrays, routes, arms):
    for family in ("web", *recipe.families):
        for suffix in ("_local", "_full", "_suffix_full"):
            np.testing.assert_array_equal(arrays[family+"_"+CANDIDATE+suffix], arrays[family+"_"+CONTROL+suffix])
        for name in TRAINABLE:
            routes[name][family]["matched_masks"] = True
    result = reset_savings(recipe.validation, arrays["web_"+CANDIDATE], arrays["web_"+CONTROL],
                           arrays["web_"+CANDIDATE+"_full"])
    return dict(reset_savings=result, masks_equal=True)


@hydra.main(config_path=".", config_name="eval_reset", version_base=None)
def main(cfg):
    from . import reset
    check(cfg.comparison == "reset" and tuple(cfg.arms) == tuple(TRAINABLE) == reset.ARMS,
          "wrong reset comparison")
    common.evaluate(cfg, reset, TRAINABLE, analyze, __file__)


if __name__ == "__main__":
    main()
