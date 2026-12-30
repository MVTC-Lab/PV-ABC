"""Check every archived state dict and compare representative origins with issued forecasts."""
import argparse
import numpy as np
import pandas as pd
import torch
from dataset.paper import DATA,load,origins,PERIODS
from exp.inference import issue
from utils.artifacts import archive,forecast

def check(root,assets,sites,device):
    torch.set_num_threads(2)
    records=pd.read_csv(DATA/'manifest.csv')
    total=0
    peak=0.
    with archive(assets,'weights') as weights,archive(assets,'forecasts') as forecasts:
        for key in sites:
            d=load(root,key)
            for rec in records[records.site==key].itertuples():
                h,m=rec.steps,rec.model
                s=origins(d,h)
                ids=np.unique([0,1,len(s)//3,len(s)//2,len(s)-1])
                state=forecast(weights,key,m,h,rec,True)
                actual=issue(d,key,s[ids],m,h,state,device)
                expected=forecast(forecasts,key,m,h,rec)[ids]
                error=np.max(abs(actual-expected))/d['sd']
                peak=max(peak,error)
                if not error<1e-4:raise ValueError((key,m,h,error))
                total+=len(ids)
            print(f'{key}  {total} origins checked  max normalized difference {peak:.3g}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='local_data')
    p.add_argument('--assets',default='artifacts')
    p.add_argument('--sites',nargs='+',choices=PERIODS,default=PERIODS)
    p.add_argument('--device',default='cpu')
    check(**vars(p.parse_args()))
