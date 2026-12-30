"""Italian training loop, shared by the six models on a single power channel."""
import numpy as np
import torch,json,time
from dataset.paper import origins
from models.backbones import create
from models.periods import fast
from .inference import features

def train(d,st,m,h,dev,out,epochs):
    batch=128 if m=="TimesNet" else 512
    a, b = (152 * 96, 182 * 96) if st == "SAT" else (730 * 96, 761 * 96)
    tr, va = [
        torch.as_tensor(origins(d,h,lo,hi), device=dev) for lo, hi in ((0, a), (a, b))
    ]
    x,t=[torch.as_tensor(q,device=dev,dtype=torch.float32) for q in features(d,st,h)[:2]]
    ix = torch.arange(-96, 0, device=dev)
    iy = torch.arange(h, device=dev)
    net = create(m,h,False).to(dev)
    if m == "TimesNet":
        fast(net, True)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10, eta_min=0.00005)
    best = np.inf
    records = []

    def forward(z):
        k = z[:, None] + ix
        return net(x[k], t[k] if m!="PatchTST" else None, None, None)[:, -h:, -1]

    for ep in range(1,(epochs or 10)+1):
        t0 = time.time()
        net.train()
        for i in tr[torch.randperm(len(tr), device=dev)].split(batch):
            opt.zero_grad(set_to_none=True)
            loss = (forward(i) - x[i[:, None] + iy, 0]).square().mean()
            loss.backward()
            if m == "TimesNet" and ep == 2:
                assert net.model[0].conv[0].kernels[0].weight.grad is not None
            opt.step()
        sch.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([forward(i) for i in va.split(batch)])
            score = (pred - x[va[:, None] + iy, 0]).square().mean().item()
        assert np.isfinite(score)
        records.append([ep, score, time.time() - t0])
        print(
            st, m, h, batch, ep, round(score, 6), round(records[-1][-1], 2), flush=True
        )
        if score < best:
            best, idx = score, ep
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep - idx >= 3:
            break
    out.with_suffix(".json").write_text(
        json.dumps(
            dict(
                seed=2021,
                train=len(tr),
                val=len(va),
                epoch=idx,
                batch=batch,
                trace=records,
            )
        )
    )
    tmp = out.with_suffix(".pending")
    torch.save(state, tmp)
    tmp.replace(out)
