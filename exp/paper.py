"""Recompute site metrics and the paired photovoltaic rows in Table 2."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from dataset.paper import load,DATA,PVOD,PERIODS
from models.calibrator import PaperCalibration
from utils.artifacts import archive,forecast

MODELS=['PatchTST','TimeMixer','iTransformer','DLinear','TimeXer','TimesNet']
HORIZONS=[16,48,96]

def score(d,s,h,profiles):
    y=d['p'][s[:,None]+np.arange(h)]
    result={}
    for name,p in profiles.items():
        e=(p-y)/d["sd"]
        if not np.isfinite(e).all():raise ValueError("Nonfinite error")
        result[name+'_mse']=np.mean(e**2)
        result[name+'_mae']=np.mean(abs(e))
    return result

def summarize(df):
    rows=[]
    table=pd.read_csv(DATA/'Table_2_full.csv').set_index(['dataset','model','steps'])
    for (key,m),g in df.groupby(['dataset','model'],sort=False):
        label={'Q2':'Q2-I','Q2new':'Q2-II'}.get(key,key)
        expected=set(PVOD if key=='PVOD' else [key])
        if set(g.site)!=expected:continue
        avg=g.groupby('steps')[['raw_mse','raw_mae','ABC_mse','ABC_mae']].mean()
        avg.index=avg.index.astype(str)
        if len(avg)==3:avg.loc['Avg']=avg.mean()
        for h,values in avg.iterrows():
            ref=table.loc[(label,m,h),['raw_mse','raw_mae','corrected_mse','corrected_mae']].to_numpy(float)
            gap=np.max(abs(values.to_numpy()-ref))
            rows.append(dict(dataset=label,model=m,steps=h,**values.to_dict(),max_abs_delta=gap))
    return pd.DataFrame(rows)

def run(args):
    from_weights=args.command=='infer'
    if from_weights:
        from exp.inference import issue
        import torch
        torch.set_num_threads(args.threads)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError("Choose a fresh output folder.")
    manifest=pd.read_csv(DATA/'manifest.csv').set_index(['site','model','steps'])
    references=pd.read_csv(DATA/'sites.csv').set_index(['site','model','steps'])
    results=[]
    with archive(args.assets,'signals') as signals,archive(args.assets,'weights' if from_weights else 'forecasts') as inputs,threadpool_limits(limits=args.threads):
        for key in args.sites:
            d=load(args.root,key)
            for h in args.horizons:
                cal=PaperCalibration(d,key,h,signals)
                s=cal.s
                for m in args.models:
                    idx=(key,m,h)
                    rec=manifest.loc[idx]
                    if len(s)!=rec.windows or d['date'][s[0]]!=np.datetime64(rec['first']) or d['date'][s[-1]+h-1]!=np.datetime64(rec['last']):
                        raise ValueError(f"Origin alignment error for {idx}")
                    raw=forecast(inputs,key,m,h,rec,from_weights)
                    if from_weights:raw=issue(d,key,s,m,h,raw,args.device)
                    values=cal.apply(d,raw)
                    stats=score(d,s,h,values)
                    gap=max(abs(value-references.loc[idx,k]) for k,value in stats.items())
                    results.append(dict(dataset=rec.dataset,site=key,model=m,steps=h,windows=len(s),**stats,max_abs_delta=gap))
                    if args.profiles:np.savez_compressed(out/f"{key}_{m}_{h}.npz",origin=d['date'][s],**values)
                frame=pd.DataFrame(results)
                frame.to_csv(out/'sites.csv',index=False)
                print(f"{key:10s} H={h:02d}  {len(s):5d} origins  {len(results)} runs  max delta {frame.max_abs_delta.max():.3g}",flush=True)
                del cal,values
    summary=summarize(frame)
    if len(summary):summary.to_csv(out/'paired.csv',index=False)
    tolerance=args.tolerance if args.tolerance is not None else (1e-4 if from_weights else 1e-8)
    gap=max(frame.max_abs_delta.max(),summary.max_abs_delta.max() if len(summary) else 0)
    if gap>tolerance:raise ValueError(f"Result delta {gap:.5g} exceeds tolerance {tolerance}. Inspect {out}.")
    print(f"Verified {len(frame)} site runs and {len(summary)} complete table rows, including available averages. Largest difference {gap:.3g}.")
