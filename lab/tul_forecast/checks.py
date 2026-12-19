"""Numerical and causal checks for the four forecast experiments."""
import torch

from lab.tul_stages import model as stages
from lab.tul_stages.cache import StageDecoder
from unpack import check
from . import forecast as fc


def live(model, ids, u, prefix, *, disable=False, sample_seed=None):
    if hasattr(model, "forecast"):
        decoder = fc.ForecastDecoder(model, prefix, ids.size(1)-prefix, capture=True, disable=disable)
    else:
        decoder = StageDecoder(model, prefix, ids.size(1)-prefix)
    args = (dict(forced=ids[:,prefix:]) if sample_seed is None else
            dict(rng=torch.Generator(device=ids.device).manual_seed(sample_seed)))
    words, logits, local, full = decoder.generate(ids[:,:prefix],draws=u,record=True,**args)
    check(decoder.length==int(full.sum()) and decoder.cursor==ids.size(1),
          "incomplete final commit")
    return decoder,words,logits,local,full


@torch.no_grad()
def check_influence(m, ids, draws, cfg):
    """The first eligible decision follows word 10. Word 11 then sees the new condition."""
    a=m.forecast
    u=draws.clone()
    u[:,9::4,1]=0.
    u[:,11::4,1]=1.
    enabled,_,active,_,high = live(m,ids,u,8)
    disabled,_,off,_,control = live(m,ids,u,8,disable=True)
    check(torch.equal(high,control) and high[0,9] and not high[0,11], "controlled schedule changed")
    if a.gate:
        check(torch.equal(active,off), "gate leaked directly into decoder")
        difference=(enabled.original-enabled.adjusted).abs()
        i=int(difference[:-1].argmax())
        check(i>=9 and i%2==1 and difference[i]>0, "gate ignored forecast")
        u[:,i,1]=(enabled.original[i]+enabled.adjusted[i])/2
        _,_,on_scores,_,on_mask=live(m,ids,u,8)
        _,_,off_scores,_,off_mask=live(m,ids,u,8,disable=True)
        check(torch.equal(on_mask[:,:i],off_mask[:,:i]) and on_mask[0,i]!=off_mask[0,i],
              "no actual decision change on intervening draw")
        check(torch.equal(on_scores[:,:i-7],off_scores[:,:i-7]),"changed prediction before gate")
        change=float((on_scores[:,i-7]-off_scores[:,i-7]).abs().max())
        check(change>0, "live choice does not reach the next token")
        return dict(gate_effect=float(difference[i]), flip_after=i+1, next_logit_effect=change)
    end=10 if a.arm==fc.PERSIST else 12
    check(torch.equal(active[:,:end-8],off[:,:end-8]),"signal influenced an earlier token")
    effect=float((active[:,end-8]-off[:,end-8]).abs().max())
    check(effect>0, "forecast does not change the next-token distribution")
    result=dict(first_change_after=end,next_logit_effect=effect)
    if a.arm==fc.PERSIST:
        # Just after the next cheap correction and before the next full reset.
        result["after_local"]=float((active[:,4]-off[:,4]).abs().max())
        check(result["after_local"]>0,"lost persistent gain on correction")
    if a.arm=="commitment_residual":
        word=ids[:,end-1]
        table=m.embed.weight[:m.cfg.vocab_size]
        p=(active[:,end-1-8]/a.temperature).softmax(-1)
        expected=m.embed(word)-torch.einsum("bv,vd->bd",p,table)
        actual=enabled.features[:,end-1]
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
        result["residual_max_error"]=float((actual-expected).abs().max())
    return result


@torch.no_grad()
def parity(m, ids, u, cfg):
    """Replay from the seed, then independently from a prefix ending within a local group."""
    t=cfg.test
    keep=torch.ones_like(ids[:,8:],dtype=torch.bool)
    p=t.prefix
    if hasattr(m,"forecast"):
        evidence=fc.observe(m,ids,u,keep)
        h,trace=fc.hidden(m,ids,u,keep,evidence)
    else:
        h,trace=stages.hidden(m,ids,u,keep=keep,return_plan=True)
    gold=h[:,p-8:] @ m.embed.weight[:m.cfg.vocab_size].T
    d,words,logits,local,full=live(m,ids,u,p)
    check(torch.equal(words,ids[:,p:]) and torch.equal(trace.local,local)
          and torch.equal(trace.full,full),"changed forced tokens or actions")
    delta=float((gold-logits).abs().max())
    greedy=int((gold.argmax(-1)!=logits.argmax(-1)).sum())
    check(delta<t.fp32_tol and greedy==0,f"packed/cache mismatch {delta}, {greedy} greedy changes")
    cut=t.mutate_at
    other=ids.clone()
    other[:,cut:]=(other[:,cut:]+t.mutation)%m.cfg.vocab_size
    _,_,alternate,alt_low,alt_high=live(m,other,u,p)
    check(torch.equal(alternate[:,:cut-p+1],logits[:,:cut-p+1]) and
          torch.equal(alt_low[:,:cut],local[:,:cut]) and torch.equal(alt_high[:,:cut],full[:,:cut]),
          "future word leaked into cached state or prediction")
    if hasattr(m,"forecast"):
        changed=fc.observe(m,other,u,keep)
        h2,_=fc.hidden(m,other,u,keep,changed)
    else:
        h2=stages.hidden(m,other,u,keep=keep)
    earlier=h2[:,p-8:cut-7] @ m.embed.weight[:m.cfg.vocab_size].T
    visible=gold[:,:cut-p+1]
    drift=float((earlier-visible).abs().max())
    check(drift<t.fp32_tol and torch.equal(earlier.argmax(-1),visible.argmax(-1)),
          f"changed packed prefix {drift}")
    report=dict(max_error=delta,greedy_changes=greedy,suffix_max_error=drift,
                local=int(local.sum()),full=int(full.sum()),cache_bytes=d.cache_bytes())
    if hasattr(m,"forecast"):
        free=trace.local_ends>8
        idx=trace.local_ends[free]-1
        chosen=trace.upper_logp[free].exp()
        prob=torch.where(trace.upper_full[free],chosen,1-chosen)
        err=float((prob-d.adjusted[idx]).abs().max())
        check(err<t.fp32_tol and torch.equal(u[0,idx,1]<prob,full[0,idx]),
              f"packed policy disagrees with live probabilities {err}")
        report["probability_error"]=err
        report.update(check_influence(m,ids,u,cfg))
    return report


@torch.no_grad()
def sample(m, ids, draws, cfg):
    """Use identical fresh seeded sampling calls with no gold continuation."""
    p=cfg.test.prefix
    n=p+cfg.test.sample_tokens
    def once():
        return live(m,ids[:,:n],draws[:,:n],p,sample_seed=cfg.test.sample_seed)
    a=once()
    b=once()
    check(all(torch.equal(a[i],b[i]) for i in (1,3,4)), "sample or actions changed")
    return dict(words=a[1][0].tolist(),local=a[3][0].nonzero().flatten().tolist(),
                full=a[4][0].nonzero().flatten().tolist())
