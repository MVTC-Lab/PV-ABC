"""Original frozen-backbone inference with aligned covariates and per-origin periods."""
import numpy as np
import torch
import pandas as pd
from dataset.paper import PVOD
from dataset.pvod_loader import Dataset_PVOD
from models.backbones import create
from models.periods import fast

def features(d,key,h):
    if key in PVOD:
        p=d["path"]
        ds=Dataset_PVOD(None,str(p.parent),flag="test",size=(96,48,h),features="MS",
                        data_path=p.name,timeenc=1,freq="h")
        return ds.data_x,ds.data_stamp,d['cal']-96,ds.scaler.mean_[-1],ds.scaler.scale_[-1]
    t=pd.DatetimeIndex(d["date"])
    x=((d['p']-d['mu'])/d['sd'])[:,None]
    marks=np.column_stack([t.hour/23,t.dayofweek/6,(t.day-1)/30,(t.dayofyear-1)/365])-.5
    return x,marks,0,d['mu'],d['sd']

@torch.inference_mode()
def issue(d,key,s,model,h,state,device):
    net=create(model,h,key in PVOD)
    net.load_state_dict(state,strict=True)
    net.to(device).eval()
    x,t,offset,mu,sd=features(d,key,h)
    x,t=[torch.as_tensor(v,dtype=torch.float32,device=device) for v in (x,t)]
    ix=torch.as_tensor((s-offset)[:,None]+np.arange(-96,0),device=device)
    def forward(j):
        return net(x[j],t[j] if model!="PatchTST" else None,None,None)[:,-h:,-1]
    check=np.unique([0,1,len(s)//3,len(s)//2,len(s)-1])
    baseline=torch.cat([forward(ix[i:i+1]) for i in check]).cpu().numpy()
    if model=="TimesNet":fast(net,False)
    if key in PVOD and model in ("PatchTST","TimeMixer"):
        # Independent channels. Retain the trained target-channel affine map.
        x=x[:,-1:].contiguous()
        if model=="TimeMixer":
            net.configs.c_out=1
            for layer in net.normalize_layers:
                if layer.affine:
                    for attr in ("affine_weight","affine_bias"):
                        setattr(layer,attr,torch.nn.Parameter(getattr(layer,attr)[-1:].clone(),requires_grad=False))
    batch=128 if model=='TimesNet' else 192
    if key not in PVOD and model in ("PatchTST","TimeMixer"):batch=256
    r=torch.cat([forward(j).cpu() for j in ix.split(batch)]).numpy()
    np.testing.assert_allclose(baseline,r[check],rtol=0,atol=1e-4)
    return r.astype(float)*sd+mu
