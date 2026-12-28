"""Extract frozen, L2-normalised image embeddings for Fed-ISIC2019 (v6).

Encoders are loaded from the local Hugging Face cache only (no network).
Output: one .npz per encoder with features, labels, centers, official split
flags, row indices, and provenance (dataset revision, parquet SHA-256).
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

DATASET_REVISION = 'd1457caea44f57dfe855bcf67e2ec09bb06781e9'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_encoder(name, device):
    if name == 'biomedclip':
        import open_clip
        model, preprocess = open_clip.create_model_from_pretrained(
            'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
        model = model.to(device).eval()
        encode = lambda x: model.encode_image(x)
        return encode, preprocess
    if name == 'clip-l14-336':
        from transformers import CLIPModel, CLIPImageProcessor
        model = CLIPModel.from_pretrained('openai/clip-vit-large-patch14-336').to(device).eval()
        proc = CLIPImageProcessor.from_pretrained('openai/clip-vit-large-patch14-336')
        preprocess = lambda im: proc(images=im, return_tensors='pt')['pixel_values'][0]
        def encode(x):
            out = model.get_image_features(pixel_values=x)
            return out if torch.is_tensor(out) else out.pooler_output
        return encode, preprocess
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../02_Code/data/fed-isic2019/data')
    ap.add_argument('--encoder', required=True, choices=['biomedclip', 'clip-l14-336'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=64)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'Refusing to overwrite {out}')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    encode, preprocess = load_encoder(a.encoder, device)
    feats, labels, centers, official_test, rows, hashes = [], [], [], [], [], {}
    for split in ['train', 'test']:
        p = Path(a.data) / f'{split}-00000-of-00001.parquet'
        hashes[split] = sha256(p)
        df = pd.read_parquet(p)
        for start in range(0, len(df), a.batch):
            chunk = df.iloc[start:start + a.batch]
            ims = [Image.open(io.BytesIO(r['bytes'])).convert('RGB') for r in chunk['image']]
            x = torch.stack([preprocess(im) for im in ims]).to(device)
            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device == 'cuda'):
                f = encode(x).float()
            f = torch.nn.functional.normalize(f, dim=1)
            feats.append(f.cpu().numpy().astype(np.float32))
            labels.append(chunk['label'].to_numpy())
            centers.append(chunk['center'].to_numpy())
            official_test.append(np.full(len(chunk), split == 'test'))
            rows.append(np.arange(start, start + len(chunk)))
            if start % (a.batch * 40) == 0:
                print(split, start, len(df), flush=True)
    meta = {'encoder': a.encoder, 'dataset': 'flwrlabs/fed-isic2019',
            'dataset_revision': DATASET_REVISION, 'parquet_sha256': hashes,
            'torch': torch.__version__, 'device': device}
    np.savez_compressed(out, x=np.concatenate(feats), y=np.concatenate(labels).astype(np.int64),
                        center=np.concatenate(centers).astype(np.int64),
                        official_test=np.concatenate(official_test),
                        row=np.concatenate(rows), meta=json.dumps(meta))
    print(json.dumps(meta))


if __name__ == '__main__':
    main()
