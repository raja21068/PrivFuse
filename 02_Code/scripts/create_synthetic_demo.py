"""Deterministic SYNTHETIC input for software QA, not publishable clinical results."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from trustfed_v5.data import save_split

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--sites',type=int,default=4)
    p.add_argument('--dim',type=int,default=12);p.add_argument('--classes',type=int,default=3);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();out=Path(a.out)
    if out.exists():raise FileExistsError('Choose new directory')
    out.mkdir(parents=True)
    rng=np.random.default_rng(a.seed)
    centers=rng.normal(size=(a.classes,a.dim));centers/=np.linalg.norm(centers,axis=1,keepdims=True)
    for site in range(a.sites):
        for split,n in [('train',120),('dev',45),('audit',120),('test',180)]:
            y=rng.integers(0,a.classes,n)
            x=centers[y]+rng.normal(scale=.5,size=(n,a.dim))+rng.normal(scale=.05,size=(1,a.dim))
            ids=[f'syn-{site}-{split}-{j}' for j in range(n)]
            save_split(out/f'client_{site}'/f'{split}.npz',x,y,ids,'record')
    (out/'PROVENANCE.json').write_text(json.dumps({'synthetic':True,'classes':a.classes,'unit_type':'record',
            'patient_grouping_verified':False,'test_extracted':True,'origin':'synthetic generated; no patients',
            'seed':a.seed},indent=2))
    print('SYNTHETIC QA ONLY:',out)
if __name__=='__main__':main()
