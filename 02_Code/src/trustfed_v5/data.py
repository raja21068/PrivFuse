"""Locked source-center feature splits. Patient-level claims require verified IDs.

All local splits and records must be privacy-unit disjoint. This cannot identify
image duplicates under DIFFERENT source identifiers; separate duplicate audits
are required for publication.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np

@dataclass(frozen=True)
class Split:
    x: np.ndarray
    y: np.ndarray
    unit_id: np.ndarray
    unit_type: str


def save_split(path,x,y,ids,unit_type):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(f'Refuse overwrite: {path}')
    np.savez_compressed(path,x=np.asarray(x,dtype=np.float32),y=np.asarray(y,dtype=np.int64),
                        unit_id=np.asarray(ids,dtype=str),unit_type=np.asarray(unit_type))


def load_split(path,required_unit,classes):
    with np.load(path,allow_pickle=False) as f:
        fields={'x','y','unit_id','unit_type'}
        if not fields.issubset(f.files):raise ValueError(f'{path}: absent {fields-set(f.files)}')
        x=np.asarray(f['x'],dtype=np.float64)
        y=np.asarray(f['y'])
        ids=np.asarray(f['unit_id']).astype(str)
        actual=str(np.asarray(f['unit_type']).item())
    if actual!=required_unit:raise ValueError(f'Privacy unit mismatch: {path}')
    if x.ndim!=2 or len(x)<1 or len(y)!=len(x) or len(ids)!=len(x):raise ValueError(f'Invalid array shapes: {path}')
    if not np.issubdtype(y.dtype,np.integer):raise ValueError('Integer labels required')
    y=y.astype(np.int64)
    if not np.isfinite(x).all() or np.any((y<0)|(y>=classes)):raise ValueError(f'Invalid feature/label: {path}')
    if any(not p.strip() for p in ids):raise ValueError(f'Blank ID: {path}')
    if any(np.linalg.norm(row)<1e-12 for row in x):raise ValueError(f'Zero feature norm: {path}')
    return Split(x,y,ids,actual)


def load_sites(root,unit,classes,*,require_test=False,allow_synthetic=False):
    root=Path(root);pro_path=root/'PROVENANCE.json'
    if not pro_path.exists():raise FileNotFoundError('PROVENANCE.json missing')
    provenance=json.loads(pro_path.read_text(encoding='utf8'))
    if unit not in ('record','patient') or provenance.get('unit_type')!=unit:raise ValueError('Privacy-unit mismatch')
    if provenance.get('classes')!=classes or classes<2:raise ValueError('Class vocabulary mismatch')
    if provenance.get('synthetic') is not False and not allow_synthetic:raise ValueError('Real-runner refuses synthetic inputs')
    if unit=='patient' and provenance.get('patient_grouping_verified') is not True:
        raise ValueError('Patient-level privacy requires verified patient grouping')
    splits=('train','dev','audit','test') if require_test else ('train','dev','audit')
    if require_test and provenance.get('test_extracted') is not True:
        raise ValueError('Final test not unlocked in provenance')
    sites={};seen={};feature_dims=set()
    for path in sorted(root.glob('client_*')):
        if not path.is_dir():continue
        parts={name:load_split(path/f'{name}.npz',unit,classes) for name in splits}
        for name,sp in parts.items():
            feature_dims.add(sp.x.shape[1])
            for identifier in set(sp.unit_id):
                if identifier in seen and seen[identifier]!=(path.name,name):
                    raise ValueError(f'Cross-site/split privacy-unit overlap: {identifier}')
                seen[identifier]=(path.name,name)
        sites[path.name]=parts
    if len(sites)<2 or len(feature_dims)!=1:raise ValueError('Need >=2 sites with identical feature dimension')
    return sites,provenance
