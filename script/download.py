"""Download and verify the exact public Italian station files."""
import argparse
from pathlib import Path
from urllib.request import urlopen
from hashlib import sha256
from dataset.paper import SOURCES,locate

def download(root,sites):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    for site in sites:
        rec=SOURCES[site]
        f=root/rec['file']
        if not f.exists():
            url=f"https://zenodo.org/records/{rec['record']}/files/{f.name}?download=1"
            print(f"Downloading {url}",flush=True)
            with urlopen(url,timeout=120) as response:
                content=response.read()
            if sha256(content).hexdigest()!=rec['source_sha256']:raise ValueError(f"SHA-256 mismatch for {f.name}")
            with f.open('xb') as output:output.write(content)
        print("Verified",locate(root,site))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='local_data')
    parser.add_argument('--sites',choices=['SAT','Q2'],nargs='+',default=['SAT','Q2'])
    args=parser.parse_args()
    download(args.root,args.sites)
