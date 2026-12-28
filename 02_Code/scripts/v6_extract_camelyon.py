"""Camelyon17-WILDS external replication: patient-disjoint split + frozen BiomedCLIP features.

Protocol (pre-registered, Deviation 4 item 9): per hospital, 30% of patients (>= 1, fixed public seed) form
the test set; each patient is capped at 600 randomly chosen patches (seeded). Output npz has the same
schema as the Fed-ISIC features plus `unit` (patient id) for patient-level privacy.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

REV = 'd784d5344ba6c967f83f9f3d9b2f1e2a4d6eb78f'
CAP = 600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../02_Code/data/camelyon17-wilds/data')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit('refusing to overwrite')
    files = sorted(Path(a.data).glob('*.parquet'))
    meta_rows = []
    for fi, f in enumerate(files):
        t = pq.read_table(f, columns=['label', 'center', 'patient', 'slide'])
        for j, (lab, cen, pat, sl) in enumerate(zip(*[t[c].to_numpy() for c in ('label', 'center', 'patient', 'slide')])):
            meta_rows.append((fi, j, int(lab), int(cen), int(pat), int(sl)))
    M = np.array(meta_rows)
    rng = np.random.default_rng(20261012)
    keep, test_flag = [], {}
    for cen in sorted(np.unique(M[:, 3])):
        pats = sorted(np.unique(M[M[:, 3] == cen, 4]))
        n_test = max(1, int(round(0.3 * len(pats))))
        tp = set(rng.permutation(pats)[:n_test].tolist())
        for p in pats:
            idx = np.where((M[:, 3] == cen) & (M[:, 4] == p))[0]
            if len(idx) > CAP:
                idx = np.sort(rng.choice(idx, CAP, replace=False))
            keep.extend(idx.tolist())
            test_flag[(cen, p)] = p in tp
    keep = np.array(sorted(keep))
    print('selected', len(keep), 'of', len(M), flush=True)

    import open_clip
    model, preprocess = open_clip.create_model_from_pretrained(
        'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(dev).eval()
    feats = np.zeros((len(keep), 512), np.float32)
    sel = M[keep]
    pos = 0
    for fi, f in enumerate(files):
        rows_f = sel[sel[:, 0] == fi]
        if len(rows_f) == 0:
            continue
        tab = pq.read_table(f, columns=['image'])
        imgs = tab['image'].to_pylist()
        for s in range(0, len(rows_f), 128):
            chunk = rows_f[s:s + 128]
            x = torch.stack([preprocess(Image.open(io.BytesIO(imgs[j]['bytes'])).convert('RGB')) for j in chunk[:, 1]])
            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16, enabled=dev == 'cuda'):
                e = torch.nn.functional.normalize(model.encode_image(x.to(dev)).float(), dim=1)
            feats[pos:pos + len(chunk)] = e.cpu().numpy()
            pos += len(chunk)
        print(f.name, pos, flush=True)
    # order of feats follows files then rows -> reorder `sel` identically
    order = np.lexsort((sel[:, 1], sel[:, 0]))
    sel = sel[order]
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    meta = {'encoder': 'biomedclip', 'dataset': 'wltjr1007/Camelyon17-WILDS', 'dataset_revision': REV,
            'parquet_sha256': hashes, 'cap_per_patient': CAP, 'test_patient_fraction': 0.3}
    np.savez_compressed(out, x=feats, y=sel[:, 2].astype(np.int64), center=sel[:, 3].astype(np.int64),
                        official_test=np.array([test_flag[(c, p)] for c, p in sel[:, 3:5]]),
                        unit=(sel[:, 3] * 1000 + sel[:, 4]).astype(np.int64), row=sel[:, 1],
                        meta=json.dumps(meta))
    print(json.dumps({k: v for k, v in meta.items() if k != 'parquet_sha256'}))


if __name__ == '__main__':
    main()
