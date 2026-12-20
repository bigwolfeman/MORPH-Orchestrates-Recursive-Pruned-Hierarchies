"""Pair the completed readout trial with the original two 12k controls."""
from argparse import ArgumentParser
from pathlib import Path

from hydra import compose, initialize_config_dir
import numpy as np

from lab.tul_stages import quality, restart
from unpack import check, read, sha
from . import evaluate, model


def merge(cfg, readout, fixed, flat):
    common = {}
    hashes = {}
    panels = None
    for root, arms in ((readout,model.ARMS),(fixed,("fixed_pair",)),(flat,("flat14",))):
        meta = read(root/"summary.json")
        check(meta["complete"] and meta["quality_step"] == cfg.until == 12000
              and meta["eval_draw_seed"] == cfg.policy.eval_draw_seed
              and meta["bootstrap_seed"] == cfg.validation.bootstrap_seed
              and meta["draws"] == cfg.validation.draws
              and sha(root/"scores.npz") == meta["sha"], "incompatible 12k archive")
        current = meta["stream_sha"], meta["hashes"]
        if panels is None:
            panels = current
        check(panels == current, "different stream or evaluation data")
        with np.load(root/"scores.npz",allow_pickle=False) as archive:
            for name in ("pairs","web_bucket","chain_q","alias_q"):
                if name in common:
                    np.testing.assert_array_equal(common[name],archive[name])
                else:
                    common[name] = archive[name]
            for arm in arms:
                common["web_"+arm] = archive["web_"+arm]
                for family in cfg.families:
                    for suffix in ("","_ok"):
                        name = f"{family}_{arm}{suffix}"
                        common[name] = archive[name]
                check(quality._stats(cfg,common,arm) == meta["arms"][arm],
                      f"cannot reproduce scores for {arm}")
                hashes[arm] = meta["sha"]
    return common, hashes


def report(readout, fixed, flat):
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parent),version_base=None):
        cfg = compose(config_name="readout")
    arrays, hashes = merge(cfg,readout,fixed,flat)
    contrasts = {}
    for new, old in ((model.COMMITMENT,model.POSITION),(model.COMMITMENT,"fixed_pair"),
                     (model.POSITION,"fixed_pair"),(model.COMMITMENT,"flat14"),(model.POSITION,"flat14")):
        contrasts[new+"_vs_"+old] = evaluate.contrast(cfg,arrays,new,old)
    return dict(quality_step=cfg.until,archive_sha=hashes,contrasts=contrasts,
                draws=cfg.validation.draws,seed=cfg.validation.bootstrap_seed,
                scope="Paired held-out quality only. Decode timing requires the separate graph study.")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("readout","fixed","flat","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args = p.parse_args()
    result = report(args.readout,args.fixed,args.flat)
    restart.seal(args.out,result)
    print(result["contrasts"]["commitment_read_vs_position_read"]["web_loss_saved"])
