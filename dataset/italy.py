"""Time alignment, conversion and fitted envelopes for the Italian plants."""
from datetime import timezone,timedelta
from types import SimpleNamespace
import pandas as pd
import numpy as np
from .solar_geometry import solar_position

def load(site,lock):

    start,stop=lock[site.SITE]
    if site.SITE=='SAT':
        clock=pd.date_range("2024-01-01",stop,freq="15min",inclusive="left",tz="UTC")
        tt=pd.date_range("2024-01-01",stop,freq="5min",inclusive="left",tz="UTC")
        src=site.DATA/'TRUSTPV_2024_Zenodo.csv'
        power="System.Active_Power.kW"
        rad="Tracker1.Pyranometer_Gpoa.W/m2"
        f=pd.read_csv(src,usecols=['time',power,rad],parse_dates=['time']).set_index('time').reindex(tt)
        p=f[power].where(f[power]>=0).to_numpy().reshape(-1,3).mean(1)
        g=f[rad].where(f[rad].between(-10,1600)).clip(lower=0).to_numpy().reshape(-1,3).mean(1)
        ok=np.isfinite(p)
        assert clock[site.END]==pd.Timestamp(start,tz="UTC")
        solar_clock=clock+pd.Timedelta(minutes=5)
    else:
        clock=pd.date_range(site.cet("2013-01-01"),site.cet(stop),freq="15min",inclusive="left")
        assert clock[site.END]==site.cet(start)
        n=(pd.Timestamp(stop)-pd.Timestamp("2013-01-01")).days*96
        df=pd.read_csv(site.DATA/'PV_Q2.csv',nrows=n)
        local=pd.DatetimeIndex(pd.to_datetime(df.date.astype(str)+df.time,format="%Y%m%d%H:%M:%S"))
        assert local.equals(pd.date_range("2013-01-01",stop,freq="15min",inclusive="left"))
        dates=local.tz_localize("Europe/Rome",ambiguous="NaT",nonexistent="NaT").tz_convert(site.tz)
        df.index=dates
        df=df.loc[~dates.isna()].reindex(clock)
        parts=[]
        for i,n in enumerate((3,3,2),1):
            current=sum(df[f'inv{i}_str{j}_curr'] for j in range(1,n+1))
            parts.append(df[f'inv{i}_volt']*current/1000)
        p=sum(parts).to_numpy()
        ok=np.isfinite(p)&(p>=0)&(p<=15.9*1.25)
        p[~ok]=np.nan
        g=df.irradiance.where(df.irradiance.between(0,1600)).to_numpy()
        solar_clock=clock
    a=site.solar_position(solar_clock,site.LAT,site.LON,None)[0]

    n=(152 if site.SITE=='SAT' else 730)*96
    return dict(p=p,g=g,ok=ok,a=a,date=clock.tz_localize(None).values.astype("datetime64[m]"),
                mu=np.nanmean(p[:n]),sd=np.nanstd(p[:n]),train=n)

def station(root,key):
    tz=timezone(timedelta(hours=1))
    def cet(t):return pd.Timestamp(t,tz="Europe/Rome").tz_convert(tz)
    sat=key=='SAT'
    tag='SAT' if sat else 'Q2'
    last='2018-10-01' if key=='Q2new' else '2017-10-01'
    settings=SimpleNamespace(SITE=tag,cet=cet,tz=tz,DATA=root,solar_position=solar_position,
        LAT=46.4758 if sat else 45.64413722052132,LON=11.3302 if sat else 13.850041741818321,
        END=305*96 if sat else (pd.Timestamp('2015-10-01')-pd.Timestamp('2013-01-01')).days*96-4)
    d=load(settings,dict(SAT=['2024-11-01','2025-01-01'],Q2=['2015-10-01',last]))
    start='2017-10-01' if key=='Q2new' else '2016-10-01'
    d['cal']=settings.END if sat else int(np.searchsorted(d['date'],cet(start).tz_localize(None).to_datetime64()))
    d['cap']=17.64 if sat else 15.9
    return d
