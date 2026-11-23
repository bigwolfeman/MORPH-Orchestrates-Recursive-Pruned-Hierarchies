"""Sanity anchor: ask for a register's OWN entry value (program ignored). A working train path must reach 1.0."""
import sys, torch
sys.path.insert(0, '.')
from omegaconf import OmegaConf
import toy_data, toy_train
from toy_model import ThoughtMapToy
arm, amp, steps = sys.argv[1], sys.argv[2] == 'amp', int(sys.argv[3])
cfg = OmegaConf.load('conf/config.yaml'); cfg.arm = arm; cfg.amp = amp; cfg.steps = steps
orig = toy_data.make_batch
def mb(v, B, n, gen, device):
    b = orig(v, B, n, gen, device)
    asked = torch.randint(0, 8, (B,), generator=gen, device=device)
    b.tokens[:, -1, -1] = b.names.gather(1, asked[:, None])[:, 0]
    b.answer = b.entry.gather(1, asked[:, None])[:, 0]
    return b
toy_train.make_batch = mb
dev = torch.device('cuda'); torch.manual_seed(0)
v = toy_data.Vocab(64, 64); model = ThoughtMapToy(cfg).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
gen = torch.Generator(device=dev).manual_seed(0)
for step in range(1, steps + 1):
    b = mb(v, 256, 1, gen, dev)
    for g in opt.param_groups: g['lr'] = toy_train.lr_at(step - 1, cfg)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        p = model(b.tokens, [1])[1]
    loss = ThoughtMapToy.nll(p, b.answer)
    opt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if step % 250 == 0:
        print(arm, 'amp' if amp else 'fp32', step, round(loss.item(), 4), 'acc', round((p.argmax(-1) == b.answer).float().mean().item(), 3), 'gn', round(float(gn), 4), flush=True)
