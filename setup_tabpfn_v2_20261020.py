"""Fetch only public author checkpoint/code metadata. No study data is uploaded."""
from pathlib import Path
import requests,hashlib,json
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/tabpfn_local_increment_20261020'
DEST=OUT/'upstream';DEST.mkdir(parents=True,exist_ok=True)
REV='4972a65a1b30806315c6f92499959ffbfc69a673'
records=[]
for name in ['LICENSE.txt','README.md','config.json','tabpfn-v2-regressor.ckpt']:
    url=f'https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/{REV}/{name}'
    p=DEST/name
    if not p.exists():
        with requests.get(url,stream=True,timeout=(30,180)) as r:
            r.raise_for_status()
            with p.with_suffix(p.suffix+'.partial').open('wb') as f:
                for b in r.iter_content(1024*1024):f.write(b)
        p.with_suffix(p.suffix+'.partial').rename(p)
    records.append(dict(url=url,file=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    print(name,p.stat().st_size,flush=True)
(DEST/'download_receipt.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
