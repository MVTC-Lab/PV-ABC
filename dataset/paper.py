"""Load the original quarter-hour evaluation periods from provider files."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from .italy import station
from .solar_geometry import solar_position
from .preprocess_pvod import preprocess

DATA=Path(__file__).resolve().parents[1]/"data"
SOURCES=json.loads((DATA/"sources.json").read_text())
PVOD=[site for site in SOURCES if site.startswith("station")]
PERIODS=PVOD+["SAT","Q2","Q2new"]

def source(key):
    return 'Q2' if key=='Q2new' else key

def locate(root,key):
    st=source(key)
    rec=SOURCES[st]
    name=rec.get('file',f'{st}.csv')
    f=root/name
    if not f.exists():
        raise FileNotFoundError(f"Missing {f}. See data/README.md for the original source and filename.")
    raw=f.read_bytes()
    if sha256(raw).hexdigest()!=rec['source_sha256'] and sha256(raw.replace(b'\r\n',b'\n')).hexdigest()!=rec.get('source_lf_sha256'):
        raise ValueError(f"Source hash differs for {f}. Verify the published version before comparing scores.")
    return f

def pvod(root,st,src):
    cfg=SOURCES[st]
    out=root/"processed"/f"{st}_prep_uv.csv"
    if not out.exists():
        preprocess(src,out,8,1.,5.,repair_timestamp_anomalies=True)
    if sha256(out.read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=cfg["processed_sha256"]:
        raise ValueError(f"Preprocessing mismatch for {out}. Check pandas version and original CSV.")
    f=pd.read_csv(out)
    dt=pd.DatetimeIndex(f.date)
    n=int(.7*len(f))
    cal=len(f)-int(.2*len(f))
    angle=solar_position(dt,cfg['latitude'],cfg['longitude'])[0]
    p=f.power.to_numpy()
    cap=cfg['capacity']
    bm=np.column_stack([p/cap,f.lmd_totalirrad/1000,f.lmd_diffuseirrad/1000,
                        f.nwp_globalirrad/1000,f.nwp_humidity/100,f.lmd_temperature/30])
    ok=f['__valid__'].to_numpy(bool)
    train=p[:n][ok[:n]]
    return dict(p=p,cap=cap,ok=ok,sd=train.std(),mu=train.mean(),train=n,cal=cal,a=angle,
                bm=bm,date=dt.values.astype("datetime64[m]"),path=out)

def load(root,key):
    root=Path(root)
    src=locate(root,key)
    d=pvod(root,key,src) if key in PVOD else station(root,key)
    n=d['train']
    p,a=d['p'],d['a']
    def upper(x):
        q=pd.Series(x[:n]).groupby(np.floor(a[:n]/2)).quantile(.95).dropna()
        return np.interp(a,2*q.index+1,q.values)
    d['sky']=np.maximum(.15*np.nanquantile(p[:n],.99),upper(p))
    d['time']=((d['date']-d['date'][d['cal']])/np.timedelta64(15,'m')).astype(int)
    if np.any(np.diff(d['time'])<=0):raise ValueError("Nonmonotone clock")
    d['q90']=np.nanquantile(p[:n][a[:n]>10],.9)
    if key not in PVOD:
        irr=d['g']
        scale=np.maximum(50.,upper(irr))
        filled=pd.Series(irr).ffill(limit=8).to_numpy()
        filled=np.where(np.isfinite(filled),filled,.55*scale)
        gap=(1-(filled/scale).clip(0,2)).clip(0,1)*(a>10)
        zeros=np.zeros(len(p))
        d['bm']=np.column_stack([p/d['cap'],filled/1000,filled*gap/1000,scale/1000,zeros+.5,zeros+.3])
    return d

def origins(d,h,lo=None,hi=None):
    lo=d['cal'] if lo is None else max(lo,96)
    hi=len(d['p']) if hi is None else hi
    s=np.arange(lo,hi-h+1)
    gaps=np.r_[0,(~d["ok"]).cumsum()]
    return s[(gaps[s-96]==gaps[s+h]) & (d['time'][s+h-1]-d['time'][s-96]==95+h)]
