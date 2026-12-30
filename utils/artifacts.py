"""Read verified release artifacts directly from ZIPs, without extracting them."""
from hashlib import sha256
import io,json,zipfile
from pathlib import Path
import numpy as np
from dataset.paper import DATA,source

INFO=json.loads((DATA/'artifacts.json').read_text())

def archive(folder,kind):
    name=f'PV-ABC-{kind}.zip'
    f=Path(folder)/name
    if not f.is_file():
        raise FileNotFoundError(f"Place {name} in {folder}. See README.md for the release assets.")
    if f.stat().st_size!=INFO[name]['bytes']:raise ValueError(f"Wrong size for {f}")
    h=sha256()
    with f.open('rb') as fp:
        for part in iter(lambda:fp.read(1048576),b''):h.update(part)
    if h.hexdigest()!=INFO[name]['sha256']:raise ValueError(f"Wrong digest for {f}")
    return zipfile.ZipFile(f)

def read_signals(z,site,h):
    with np.load(io.BytesIO(z.read(f"signals/{site}_{h}.npz")),allow_pickle=False) as data:
        return dict(data)

def forecast(z,site,m,h,record,weights=False):
    name=f'weights/{source(site)}/{m}_{h}.pt' if weights else f'forecasts/{site}/{m}_{h}.npy'
    blob=z.read(name)
    digest=record.checkpoint_sha256 if weights else record.raw_sha256
    if sha256(blob).hexdigest()!=digest:raise ValueError(f"Hash mismatch for {name}")
    if weights:
        import torch
        return torch.load(io.BytesIO(blob),map_location='cpu',weights_only=True)
    return np.load(io.BytesIO(blob),allow_pickle=False)
