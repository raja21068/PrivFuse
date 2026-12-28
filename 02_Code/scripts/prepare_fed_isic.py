"""Fed-ISIC2019 official-source partitions -> local fixed-feature, four-way study.

RUN ON AUTHORIZED MACHINE. Uses one cached medical image encoder, not LLM tuning.
During pilot, official test split is NOT downloaded or embedded by this script.
Final mode must use a NEW output directory, the same public split seed/configuration,
and only run AFTER freezing candidate selection and hyperparameters.

Record-level unit IDs only: this release does not establish patient identities.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from trustfed_v5.data import save_split


def subdivide(labels,seed):
    """train/dev/audit disjoint indices; stratify when each class permits."""
    idx=np.arange(len(labels));rng=np.random.default_rng(seed)
    def split(group,frac,seed):
        lab=labels[group];count=np.bincount(lab,minlength=max(labels)+1)
        strat=lab if count[count>0].min()>=2 and np.all(count[count>0]*frac>=1) else None
        try:a,b=train_test_split(group,test_size=frac,random_state=seed,stratify=strat)
        except ValueError:a,b=train_test_split(group,test_size=frac,random_state=seed)
        return a,b
    train_plus_dev,audit=split(idx,.15,seed)
    train,dev=split(train_plus_dev,.17647058823529413,seed+1)
    return {'train':train,'dev':dev,'audit':audit}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True);p.add_argument('--dataset-revision',required=True,help='Hugging Face immutable commit hash')
    p.add_argument('--encoder-ref',default='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    p.add_argument('--encoder-revision-note',required=True,help='Record checkpoint commit and source provenance')
    p.add_argument('--stage',choices=['development','final'],default='development')
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--projection-dim',type=int,default=32,help='0=no fixed random projection; specify before data work')
    p.add_argument('--limit-per-center',type=int,default=0,help='Development-only limited samples, not for paper results')
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    a=p.parse_args()
    if a.batch_size<1 or a.projection_dim<0 or a.limit_per_center<0:p.error('Invalid positive parameters')
    if a.stage=='final' and a.limit_per_center:p.error('Final stage cannot cap centers')
    if a.dataset_revision.lower() in ('main','latest','master','unverified'):p.error('Use an immutable dataset revision')
    output=Path(a.out)
    if output.exists():p.error('Output exists; never overwrite cached source splits')
    try:
        import torch,open_clip
        from datasets import load_dataset
    except ImportError as err:
        raise SystemExit('Install optional data dependencies: pip install -r requirements-data.txt') from err
    device='cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device)
    if device=='cuda' and not torch.cuda.is_available():raise SystemExit('CUDA requested but not available')
    model,_,preproc=open_clip.create_model_and_transforms(a.encoder_ref)
    model=model.eval().to(device)
    for param in model.parameters():param.requires_grad_(False)
    ds=load_dataset('flwrlabs/fed-isic2019',revision=a.dataset_revision)
    seeds={}
    # Public random Johnson-Lindenstrauss-style projection, independent of labels.
    # Projection fixed by public seed; no tuning on private or test labels.
    public_matrix=None
    def embed(records,indices):
        nonlocal public_matrix
        feats=[];lab=[];ids=[]
        for at in range(0,len(indices),a.batch_size):
            subset=indices[at:at+a.batch_size]
            imgs=torch.stack([preproc(records[int(j)]['image'].convert('RGB')) for j in subset]).to(device)
            with torch.inference_mode():
                vectors=model.encode_image(imgs).float().cpu().numpy()
            if public_matrix is None and a.projection_dim:
                dim=vectors.shape[1]
                public_matrix=np.random.default_rng(a.seed).normal(size=(dim,a.projection_dim))/np.sqrt(a.projection_dim)
            if a.projection_dim:vectors=vectors@public_matrix
            norms=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-12)
            feats.append((vectors/norms).astype('float32'))
            lab.extend(int(records[int(j)]['label']) for j in subset)
            ids.extend(f'fed-isic:{records.split}:{int(j):08d}' for j in subset)
        return np.concatenate(feats),np.array(lab,dtype=np.int64),np.array(ids,dtype=str)
    # Use official train for ALL model training and selection. Test only in final stage.
    records=ds['train'];center=np.asarray(records['center']);classes=8
    output.mkdir(parents=True)
    for c in sorted(set(center)):
        idx=np.flatnonzero(center==c)
        if a.limit_per_center and len(idx)>a.limit_per_center:
            idx=np.sort(np.random.default_rng(a.seed+int(c)).choice(idx,a.limit_per_center,replace=False))
        labels=np.asarray(records['label'])[idx].astype(int)
        slices=subdivide(labels,a.seed+int(c));seeds[str(c)]=a.seed+int(c)
        for name,portion in slices.items():
            x,y,u=embed(records,idx[portion]);save_split(output/f'client_{int(c)}'/f'{name}.npz',x,y,u,'record')
            print('center',c,name,len(y),flush=True)
    if a.stage=='final':
        test=ds['test'];tc=np.asarray(test['center'])
        for c in sorted(set(tc)):
            idx=np.flatnonzero(tc==c)
            x,y,u=embed(test,idx)
            save_split(output/f'client_{int(c)}'/'test.npz',x,y,u,'record')
            print('center',c,'official test',len(y),flush=True)
    (output/'PROVENANCE.json').write_text(json.dumps({'synthetic':False,'classes':classes,
        'unit_type':'record','patient_grouping_verified':False,'test_extracted':a.stage=='final',
        'dataset':'flwrlabs/fed-isic2019','dataset_revision':a.dataset_revision,
        'encoder':a.encoder_ref,'encoder_revision_note':a.encoder_revision_note,
        'projection_dim':a.projection_dim,'projection_public_seed':a.seed,
        'split_seed_by_center':seeds,'stage':a.stage,'limit_per_center':a.limit_per_center,
        'source_license':'CC-BY-NC-4.0; verify terms before use',
        'important':'No demonstrated unique-patient grouping; record-level DP only. Centre test split is held out.'},indent=2))
    print('Finished. Keep local source images, cached features and non-DP metrics restricted.')
if __name__=='__main__':main()
