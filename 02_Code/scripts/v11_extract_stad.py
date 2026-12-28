"""TCGA-STAD (Zenodo 2530835, STAD_*.zip only) -> frozen BiomedCLIP features; institution = TCGA tissue-source site.

Pre-specified in protocol/V11_EXTERNAL_VALIDATION_PLAN.md (frozen before any STAD tile was read). The protocol is
identical to the TCGA-CRC-DX extraction (v7_extract_tcga.py): tiles of the record's TRAIN and TEST archives are pooled
and re-split by us; site = the two characters after 'TCGA-' in the barcode embedded in each tile filename;
patient = 'TCGA-XX-YYYY'; label = 1 for MSIMUT (MSI or highly mutated), 0 for MSS, taken from the archive name;
sites with >= 3 patients are kept; per site 30% of patients (>= 1) form the test set (fixed public seed 20261013);
each patient is capped at 300 randomly chosen tiles.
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
ZIPS = [('STAD_TRAIN_MSIMUT.zip', 1), ('STAD_TRAIN_MSS.zip', 0), ('STAD_TEST_MSIMUT.zip', 1), ('STAD_TEST_MSS.zip', 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../02_Code/data/tcga-stad')
    ap.add_argument('--out', required=True)
    ap.add_argument('--inventory-only', action='store_true', help='count tiles/patients/sites, read no pixels')
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit('refusing to overwrite')
    zips = [Path(a.data) / z for z, _ in ZIPS]
    entries = []
    for zi, (zp, lab) in enumerate(zip(zips, [l for _, l in ZIPS])):
        with zipfile.ZipFile(zp) as zf:
            for info in zf.infolist():
                nm = info.filename
                if not nm.lower().endswith(('.png', '.jpg', '.tif')):
                    continue
                m = PAT.search(nm)
                if m is None:
                    continue
                entries.append((zi, nm, m.group(1), m.group(2), lab))
    print('tiles', len(entries), flush=True)
    lab_by_pat = {}
    for e in entries:
        lab_by_pat.setdefault(e[2], set()).add(e[4])
    conflict = [p for p, s in lab_by_pat.items() if len(s) > 1]
    if conflict:
        raise SystemExit(f'patients with both labels: {conflict[:5]}')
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
    inv = {s: {'patients': len(pats[s]),
               'test_patients': len([p for p in pats[s] if p in test_pat]),
               'msimut_patients': len([p for p in pats[s] if 1 in lab_by_pat[p]]),
               'test_msimut_patients': len([p for p in pats[s] if p in test_pat and 1 in lab_by_pat[p]]),
               'test_mss_patients': len([p for p in pats[s] if p in test_pat and 0 in lab_by_pat[p]])} for s in sites}
    Path(str(out) + '.inventory.json').write_text(json.dumps(inv, indent=1))
    if a.inventory_only:
        return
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
    meta = {'encoder': 'biomedclip', 'dataset': 'TCGA-STAD (Zenodo 2530835, STAD archives)', 'cap_per_patient': CAP,
            'sites': sites, 'patients': pat_ids,
            'zip_md5_verified': Path(a.data, 'md5_check.txt').read_text() if Path(a.data, 'md5_check.txt').exists() else ''}
    np.savez_compressed(out, x=feats, y=np.array([e[4] for e in keep], np.int64),
                        center=np.array([site_id[e[3]] for e in keep], np.int64),
                        official_test=np.array([e[2] in test_pat for e in keep]),
                        unit=np.array([pid[e[2]] for e in keep], np.int64),
                        row=np.arange(len(keep)), meta=json.dumps(meta))
    print(json.dumps({k: v for k, v in meta.items() if k not in ('patients',)}))


if __name__ == '__main__':
    main()
