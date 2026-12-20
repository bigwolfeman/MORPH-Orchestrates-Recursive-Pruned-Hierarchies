"""Pre-training numerical, causal, sensitivity and gradient gates."""
import torch

from lxtul.pcalm.compile_check import grad_check
from lab.tul_stages import model as stages
from unpack import check
from . import model
from .cache import ReadoutDecoder


def watch(m):
    return {**stages.watch(m), **{"readout."+k:p for k,p in m.readout.named_parameters()}}


@torch.no_grad()
def live(m, x, u, prefix, *, seed=None):
    decoder = ReadoutDecoder(m, prefix, x.size(1)-prefix, capture=True)
    args = (dict(forced=x[:,prefix:]) if seed is None else
            dict(rng=torch.Generator(device=x.device).manual_seed(seed)))
    words, logits, local, full = decoder.generate(x[:,:prefix], draws=u, record=True, **args)
    check(decoder.length == x.size(1)//4 and decoder.cursor == x.size(1), "missing final commit")
    if seed is None:
        check(torch.equal(words,x[:,prefix:]), "forced input mismatch")
    return words, logits, local, full, decoder.weights[:,prefix:]


@torch.no_grad()
def parity(m, x, u, cfg):
    """Compare all outputs after a partial prefill, then change one committed word."""
    p, cut, tol = cfg.checks.prefix, cfg.checks.cut, cfg.checks.fp32_tol
    check(not m.training and x.size(0) == 1 and p < cut < x.size(1)-4
          and cut % 4 == 0 and p % 4 == 1 and tol == 0.001, "incorrect parity case")
    keep = torch.ones_like(x[:,8:],dtype=torch.bool)
    table = m.embed.weight[:m.cfg.vocab_size]

    def score(ids):
        cap = {}
        h, trace = model.hidden(m,ids,u,keep,capture=cap)
        logits = h @ table.T
        _, cached, local, full, weights = live(m, ids, u, p)
        expected = logits[:,p-8:]
        check(torch.equal(local,trace.local) and torch.equal(full,trace.full), "boundary mismatch")
        error = float((cached-expected).abs().max())
        delta = float((weights-cap["weights"][:,p-8:]).abs().max())
        check(error < tol and delta < tol and torch.equal(cached.argmax(-1),expected.argmax(-1)),
              f"cache parity failed, logits {error}, weights {delta}")
        return logits, cap, trace, error, delta

    logits, a, trace, error, weight_error = score(x)
    # The augmented lookup must leave the ordinary decoder condition intact.
    base, _ = stages.conditions(m, trace)
    torch.testing.assert_close(a["base"],base,atol=tol,rtol=0)
    changed = x.clone()
    changed[:,cut] = (changed[:,cut] + cfg.checks.mutation) % m.cfg.vocab_size
    alternate, b, _, alt_error, alt_weights = score(changed)
    before = slice(None, cut-8+1)
    check(torch.equal(logits[:,before],alternate[:,before]), "future token changed an earlier prediction")
    # Candidate at public end cut serves positions cut through cut+3.
    count = cut//4
    check(torch.equal(a["candidates"][:,:count],b["candidates"][:,:count]),
          "commitment changed an already prepared residual")
    check(not torch.equal(a["candidates"][:,count],b["candidates"][:,count]),
          "new evidence failed to reach the following revision")
    influence = float((a["weights"][:,cut-7]-b["weights"][:,cut-7]).abs().max())
    check((influence > 0) == (m.readout.key == model.COMMITMENT), "wrong selector sensitivity")
    stop = p+cfg.checks.sample_tokens
    check(stop <= x.size(1), "sample exceeds check panel")
    def sample():
        return live(m, x[:,:stop],u[:,:stop],p,seed=cfg.validation.sample_seed)
    first, second = sample(), sample()
    check(all(torch.equal(first[j],second[j]) for j in (0,2,3,4)), "seeded replay mismatch")
    return dict(max_error=max(error,alt_error),max_weight_error=max(weight_error,alt_weights),
                selector_effect=influence,greedy_changes=0,replayed=cfg.checks.sample_tokens), logits,a


@torch.no_grad()
def paired(machines, x, draws, cfg, *, initial):
    reports, outputs = {}, {}
    with torch.compiler.set_stance("force_eager"):
        for k,m in machines.items():
            m.eval()
            reports[k], logits, cap = parity(m,x,draws,cfg)
            outputs[k] = logits, cap
    if initial:
        left, a = outputs[model.POSITION]
        right, b = outputs[model.COMMITMENT]
        for name in ("base","candidates"):
            check(torch.equal(a[name], b[name]), f"unequal initial {name}")
        for x,y in ((left,right),(a["weights"],b["weights"])):
            check(torch.equal(x[:,::4], y[:,::4]), "different first-word predictions")
            check(not torch.equal(x[:,1::4], y[:,1::4]), "dead commitment path")
    return reports


def gradients(m, ids, draws, keep, recipe):
    m.train()
    def loss():
        with torch.autocast("cuda",dtype=torch.bfloat16):
            return model.objective(m,ids,draws,keep)[0]
    return grad_check(m,loss,recipe.training.compile_check_tol)
