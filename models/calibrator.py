"""Paper A/B/C applied to matched rolling forecasts, using the fitted site experts."""
import numpy as np
from .solar import AngleCorrection
from .peak import prediction
from .revision import parts,apply_gain
from dataset.paper import origins,source
from utils.artifacts import read_signals

class PaperCalibration:
    def __init__(self,d,key,h,archive):
        self.key=key
        self.h=h
        self.site=source(key)
        self.s=s=origins(d,h)
        starts=origins(d,16)
        ids=np.searchsorted(starts,s)
        np.testing.assert_array_equal(starts[ids],s)
        short=read_signals(archive,key,16)
        self.bank={k:short.pop(k)[ids,:h] for k in ('l1','u1','l2','u2')}
        z=short if h==16 else read_signals(archive,key,h)
        self.a=AngleCorrection(h,*z.pop('solar'))
        self.b={self.site+'_'+k:z.pop(k) for k in ('plain','protect','joint')}
        self.gain=z.pop("gain")
        target=s[:,None]+np.arange(h)
        angle=d['a'][target]
        # At lead 96 the latest historical power accessed here is still s-1.
        previous=np.where(angle>10,d['p'][target-96],0).max(1)
        self.aux=dict(z,start=s,prev=previous,angle=angle,sigma=d['sd'],cap=d['cap'],q90=d['q90'])
        if z['shape'].shape!=angle.shape:raise ValueError("Origin grid does not match the archived expert outputs")

    def apply(self,d,raw):
        s,h=self.s,self.h
        a=self.a.predict(raw,self.aux["angle"])
        b=np.empty_like(a)
        for i in range(0,len(s),480):
            sl=slice(i,i+480)
            sub={k:v[sl] if np.ndim(v) else v for k,v in self.aux.items()}
            b[sl]=prediction(self.site,a[sl],sub,d['bm'][:s[sl][-1]],self.b)
        part=parts(d,s,h,b,self.bank)
        _,angle,active,upper,mean=part
        abc=apply_gain(d,s,part,self.gain)
        np.testing.assert_array_equal(a[angle<=10],b[angle<=10])
        np.testing.assert_array_equal(abc[~active],b[~active])
        np.testing.assert_array_equal(abc[:,4:],mean[:,4:])
        np.testing.assert_array_equal(abc[np.r_[True,np.diff(s)>1]],mean[np.r_[True,np.diff(s)>1]])
        np.testing.assert_array_equal((angle>10)&(b>upper),(angle>10)&(abc>upper))
        return {'raw':raw,'A':a,'AB':b,'Mean':mean,'ABC':abc}
