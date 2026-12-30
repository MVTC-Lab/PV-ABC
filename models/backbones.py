"""Configuration used for the archived models. All checkpoints load strictly."""
from types import SimpleNamespace
from importlib import import_module

SHAPE = {
    "PatchTST": (128,4,2,256),
    "TimeMixer": (16,4,3,32),
    "DLinear": (64,4,2,128),
    "iTransformer": (256,8,3,512),
    "TimeXer": (256,8,1,512),
    "TimesNet": (32,4,2,32),
}

def create(model,h,pvod):
    dm,heads,depth,ff=SHAPE[model]
    channels=14 if pvod else 1
    cfg=SimpleNamespace(task_name="long_term_forecast",seq_len=96,pred_len=h,
        label_len=0 if pvod and model=='TimeMixer' else 48,
        features="MS" if pvod else "S",use_norm=1,patch_len=8,
        enc_in=channels,dec_in=channels,c_out=channels,dropout=.2,d_model=dm,
        n_heads=heads,e_layers=depth,d_layers=1,d_ff=ff,activation='gelu',moving_avg=25,
        freq="h",embed="timeF",factor=3,top_k=5,num_kernels=6,output_attention=False,
        down_sampling_layers=3,down_sampling_method="avg",down_sampling_window=2,
        channel_independence=1,decomp_method="moving_avg")
    return import_module("models."+model).Model(cfg)
