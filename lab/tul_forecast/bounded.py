"""Measure discrete forecast changes on a fixed routing tape under autocast."""
import torch
from lab.tul_stages import model as stages
from lab.tul_stages.model import probability, ragged
from unpack import check, token_loss
from . import forecast as fc


@torch.no_grad()
def observe(model, ids, draws, keep, *, limit, diagnose=False):
    training = model.training
    try:
        model.eval()
        with torch.autocast(ids.device.type, dtype=torch.bfloat16, cache_enabled=False):
            return _iteration(model, ids, draws, keep, limit, diagnose)
    finally:
        model.train(training)


def _iteration(model, ids, draws, keep, limit, diagnose):
    check(model.forecast.arm in fc.GATES and model.variant.local == "fixed"
          and model.variant.upper == "learned" and limit > 0, "only fixed-pair gate comparisons")
    trace = stages.plan(model, ids, draws, keep=keep)
    ends = trace.local_ends
    index = (ends-1).clamp_min(0)
    _, logits, _ = model.upper(trace.group_means, valid=ends>0)
    uniforms = draws[:,:,1].gather(1,index)
    rank = (trace.local.long().cumsum(1)-1).clamp_min(0)
    live = ends > 8
    count = int(live.sum())
    check(count > 0, "no free action")
    features = torch.zeros_like(trace.embeddings)
    eligible = trace.local[:,9::2,None]
    width = eligible.size(1)
    independent = model.forecast.arm == "encoder_gate"
    if independent:
        features[:,9::2] = trace.group_means[:,4:4+width].masked_fill(~eligible,0)
    visited, changes = {}, []
    cycle_start = cycle_length = None
    evidence = None
    residual = None
    # The extra pass measures the returned mask. It never replaces that mask.
    for i in range(max(width + 1, limit + 1) if diagnose else limit + 1):
        if not independent:
            if diagnose:
                key = trace.full.cpu().numpy().tobytes()
                if key in visited and cycle_length is None:
                    cycle_start = visited[key]
                    cycle_length = i - cycle_start
                visited[key] = i
            base, gain = stages.conditions(model,trace)
            h,_ = ragged.decode(model.mouth,ids,keep,base,gain,trace.full,trace.local,
                                trace.ends,model.design.min_mouth_bucket)
            features[:,9::2] = h[:,1::2].masked_fill(~eligible,0)
        extra = model.forecast(ragged.take(features,index),trace.upper).squeeze(-1)
        prob = probability(logits + extra,model.design.logit_bound)
        high = torch.where(live,uniforms < prob,trace.upper_full)
        full = trace.local & high.gather(1,rank)
        delta = int((full != trace.full).sum())
        changes.append(delta)
        if evidence is None and (independent or delta == 0 or i+1 == limit):
            evidence = fc.Evidence(features.clone(),full,trace.local)
            accepted = 0 if independent else i+1
            if independent or delta == 0:
                residual = 0
                break
        elif i == limit:
            residual = delta
        if residual is not None and (not diagnose or delta == 0 or cycle_length is not None):
            break
        full_ends,_ = ragged.pack_ends(full,model.design.full_bucket)
        trace = trace._replace(full=full,upper_full=high,ends=full_ends)
    check(evidence is not None and residual is not None, "missing residual check")
    return evidence, dict(eligible=count, changes=changes, cycle_start=cycle_start,
                          cycle_length=cycle_length, passes=accepted, residual=residual,
                          residual_rate=residual/count, observed_passes=0 if independent else len(changes))


def train_cost(model, ids, draws, keep, evidence):
    h, trace = fc.hidden(model,ids,draws,keep,evidence)
    labels = ids[:,8:].masked_fill(~keep,-100)
    ce = token_loss(model,h.unsqueeze(2),labels)
    policy = stages.policy_loss(trace,ce.detach(),keep,model.design)
    trace.stats["policy"] = policy.detach()
    return ce.sum()/keep.sum()+policy+trace.rate_penalty, ce.detach(), trace.stats
