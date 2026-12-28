"""TCGA-CRC-DX (Zenodo 3832231) -> frozen BiomedCLIP features, institution = TCGA tissue-source site.

Protocol (v7 plan item E): tiles from TRAIN.zip and TEST.zip are pooled and re-split by us; site = the two
characters after 'TCGA-' in the barcode embedded in each tile filename; patient = 'TCGA-XX-YYYY'; label = 1 for
MSIH, 0 for nonMSIH (folder name). Sites with >= 3 patients are kept; per site 30% of patients (>= 1) form the
test set (fixed public seed); each patient is capped at 300 randomly chosen tiles.
"""
import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas  # noqa: F401  (Windows: load pandas/sklearn DLLs before torch to avoid a heap-corruption crash)
import sklearn  # noqa: F401
import torch
from PIL import Image

CAP = 300
PAT = re.compile(r'(TCGA-([A-Z0-9]{2})-[A-Z0-9]{4})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../02_Code/data/tcga-crc-dx')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit('refusing to overwrite')
    entries = []
    zips = [Path(a.data) / 'TRAIN.zip', Path(a.data) / 'TEST.zip']
    for zi, zp in enumerate(zips):
        with zipfile.ZipFile(zp) as zf:
            for info in zf.infolist():
                nm = info.filename
                if not nm.lower().endswith(('.png', '.jpg', '.tif')):
                    continue
                m = PAT.search(nm)
                folder = nm.split('/')[-2] if '/' in nm else ''
                if m is None or folder not in ('MSIH', 'nonMSIH'):
                    continue
                lab = 1 if folder == 'MSIH' else 0
                entries.append((zi, nm, m.group(1), m.group(2), lab))
    print('tiles', len(entries), flush=True)
    pats = {}
    for e in entries:
        pats.setdefault(e[3], set()).add(e[2])
    sites = sorted(s for s, p in pats.items() if len(p) >= 3)
    site_id = {s: i for i, s in enumerate(sites)}
    rng = np.random.default_rng(20261013)
    test_pat, keep = set(), []
    by_pat = {}
    for e in entries:
        if e[3] in site_id:
            by_pat.setdefault(e[2], []).append(e)
    for s in sites:
        P = sorted(pats[s])
        nt = max(1, int(round(0.3 * len(P))))
        test_pat |= set(rng.permutation(P)[:nt].tolist())
    for p in sorted(by_pat):
        L = by_pat[p]
        idx = rng.choice(len(L), min(CAP, len(L)), replace=False)
        keep += [L[i] for i in sorted(idx)]
    print('sites', len(sites), 'patients', len(by_pat), 'tiles kept', len(keep), flush=True)
    import open_clip
    model, preprocess = open_clip.create_model_from_pretrained(
        'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(dev).eval()
    feats = np.zeros((len(keep), 512), np.float32)
    zfs = [zipfile.ZipFile(z) for z in zips]
    for s in range(0, len(keep), 128):
        chunk = keep[s:s + 128]
        x = torch.stack([preprocess(Image.open(io.BytesIO(zfs[e[0]].read(e[1]))).convert('RGB')) for e in chunk])
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16, enabled=dev == 'cuda'):
            f = torch.nn.functional.normalize(model.encode_image(x.to(dev)).float(), dim=1)
        feats[s:s + len(chunk)] = f.cpu().numpy()
        if s % (128 * 40) == 0:
            print(s, len(keep), flush=True)
    pat_ids = sorted(by_pat)
    pid = {p: i for i, p in enumerate(pat_ids)}
    meta = {'encoder': 'biomedclip', 'dataset': 'TCGA-CRC-DX (Zenodo 3832231)', 'cap_per_patient': CAP,
            'sites': sites, 'zip_sha256': {z.name: hashlib.sha256(z.read_bytes()).hexdigest() for z in zips}}
    np.savez_compressed(out, x=feats, y=np.array([e[4] for e in keep], np.int64),
                        center=np.array([site_id[e[3]] for e in keep], np.int64),
                        official_test=np.array([e[2] in test_pat for e in keep]),
                        unit=np.array([pid[e[2]] for e in keep], np.int64),
                        row=np.arange(len(keep)), meta=json.dumps(meta))
    print(json.dumps({k: v for k, v in meta.items() if k != 'zip_sha256'}))


if __name__ == '__main__':
    main()
