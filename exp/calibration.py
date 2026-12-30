"""Re-estimate A, B and C from archived calibration forecasts and design statistics."""
import io
import numpy as np
from threadpoolctl import threadpool_limits
from dataset.paper import PVOD,load,source
from models.refit import fit_b,solve,select
from models.peak import prediction
from models.solar import AngleCorrection
from models.revision import parts,fit_gain
from utils.artifacts import read_signals,archive

def inputs(z,name):
    with np.load(io.BytesIO(z.read(f'calibration/{name}.npz')),allow_pickle=False) as x:return dict(x)

def pvod_coefficients(z,key,d):
    m=inputs(z,'moments')
    w=inputs(z,'moments_width')
    support=np.clip(1-7*96/(d['cal']-d['train']),0,1)
    recipes=[(6.,8.,'support',True),(6.,8.,'support',True,4)]
    joint=np.column_stack([solve(m['glob'],m[key],m['sel'],item,support) for item in recipes])
    return {key+'_joint':joint,key+'_plain':select(w,key,d,1),key+'_protect':select(w,key,d,4)}

def refit(key,d,z):
    d=dict(d,train_end=d['train'],st=key)
    if key in PVOD:
        d.update(stop=d['train'],cal=d['train']+(d['cal']-d['train'])//2)
        shared=pvod_coefficients(z,key,d)
    elif key=='SAT':d.update(stop=182*96,cal=244*96)
    else:d.update(stop=761*96,cal=820*96-4)
    solved={}
    records=[]
    for h in (16,48,96):
        v=inputs(z,f"{key}_{h}")
        if h==16:
            s=v.pop('s')
            bank={k:v.pop(k) for k in ('l1','u1','l2','u2')}
        starts=v['start']
        raw=v.pop('raw')
        if starts[0]<d['stop'] or starts[-1]+h>d['cal']:raise ValueError('Calibration boundary crossed')
        t=starts[:,None]+np.arange(h)
        angle=d['a'][t]
        v.update(angle=angle,prev=np.where(angle>10,d['p'][t-96],0).max(1),
                 sigma=d['sd'],q90=d['q90'],cap=d['cap'])
        a=AngleCorrection.fit(raw,angle,d['p'][t])
        adjusted=a.predict(raw,angle)
        b=shared if key in PVOD else fit_b(d,h,v,adjusted)
        ids=np.searchsorted(starts,s)
        np.testing.assert_array_equal(starts[ids],s)
        aux={k:val[ids] if np.ndim(val) else val for k,val in v.items()}
        ab=prediction(key,adjusted[ids],aux,d['bm'][:s[-1]],b)
        records.append((s,parts(d,s,h,ab,{k:u[:,:h] for k,u in bank.items()})))
        solved[h]=dict(solar=np.array([a.intercept,a.slope,a.origin_slope]),
                       **{label:b[key+'_'+label] for label in ['joint','plain','protect']})
    gain=fit_gain(d,records)
    for profile in solved.values():profile['gain']=gain
    return solved

def check(args):
    from pathlib import Path
    out=Path(args.out)
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):raise ValueError('Choose an empty output folder.')
    with archive(args.assets,'signals') as sig,archive(args.assets,'calibration') as z,threadpool_limits(limits=1):
        for key in dict.fromkeys(map(source,args.sites)):
            values=refit(key,load(args.root,key),z)
            for h,est in values.items():
                frozen=read_signals(sig,key,h)
                gaps={k:float(np.max(abs(val-frozen[k]))) for k,val in est.items()}
                print(key,h,' '.join(f'{k}={x:.2g}' for k,x in gaps.items()),flush=True)
                if max(gaps.values())>1e-8:raise ValueError("Coefficient mismatch")
                np.savez(out/f"{key}_{h}.npz",**est)
