"""Train a backbone from provider data without changing any archived weight or score."""
from pathlib import Path
import random
import torch
import numpy as np
import pandas as pd
from dataset.paper import PVOD,load,origins,source
from models.calibrator import PaperCalibration
from .paper import score
from .pvod_training import Experiment
from .italy_training import train
from .inference import issue
from utils.artifacts import archive

def run(args):
    root=Path(args.out)
    root.mkdir(exist_ok=True,parents=True)
    if any(root.iterdir()):raise ValueError("Choose a fresh --out directory.")
    torch.set_num_threads(args.threads)
    results=[]
    with archive(args.assets,"signals") as z:
        for key in args.sites:
            d=load(args.root,key)
            site=source(key)
            for h in args.horizons:
                cal=PaperCalibration(d,key,h,z)
                for name in args.models:
                    folder=root/site/f"{name}_{h}"
                    file=folder/("checkpoint.pth" if site in PVOD else "checkpoint.pt")
                    if not file.exists():
                        folder.mkdir(parents=True,exist_ok=True)
                        random.seed(2021)
                        np.random.seed(2021)
                        torch.manual_seed(2021)
                        if site in PVOD:
                            exp=Experiment(d['path'],name,h,folder,args.device,args.epochs)
                            exp.train('.')
                            del exp
                        else:
                            train(d,site,name,h,args.device,file,args.epochs)
                    params=torch.load(file,map_location='cpu',weights_only=True)
                    raw=issue(d,key,cal.s,name,h,params,args.device)
                    vals=cal.apply(d,raw)
                    results.append(dict(site=key,model=name,steps=h,**score(d,cal.s,h,vals)))
                    pd.DataFrame(results).to_csv(root/'new_runs.csv',index=False)
                    print(f"{key} {name} {h} saved",flush=True)
