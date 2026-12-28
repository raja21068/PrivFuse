"""CLIP ViT-L/14-336 features for Camelyon17-WILDS and TCGA-CRC-DX (revision R1). Run from 02_Code/.
Executes the ORIGINAL extraction scripts with only the encoder and feature width replaced, so tile selection and patient
splits are identical; then checks labels, sites, split and patient ids against the stored BiomedCLIP file.
Usage: python scripts/r1_extract_clip.py camelyon|tcga"""
import sys
from pathlib import Path

import numpy as np
import pandas, sklearn  # noqa: F401,E401  (before torch on Windows)

which = sys.argv[1]
src, ref, out = {'camelyon': ('v6_extract_camelyon.py', 'camelyon_biomedclip.npz', 'camelyon_clipl14.npz'),
                 'tcga': ('v7_extract_tcga.py', 'tcga_biomedclip.npz', 'tcga_clipl14.npz')}[which]
code = (Path(__file__).parent / src).read_text(encoding='utf-8')
for old, new in (("""    import open_clip
    model, preprocess = open_clip.create_model_from_pretrained(
        'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
""", "    model, preprocess = CLIP_LOADER()\n"),
                 ('(len(keep), 512)', '(len(keep), 768)'), ("'encoder': 'biomedclip'", "'encoder': 'clip-l14-336'")):
    assert code.count(old) == 1, old
    code = code.replace(old, new)


def clip_loader():
    import torch
    from transformers import CLIPImageProcessor, CLIPModel
    name = 'openai/clip-vit-large-patch14-336'
    net, proc = CLIPModel.from_pretrained(name), CLIPImageProcessor.from_pretrained(name)

    class Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.net = net

        def encode_image(self, x):
            out = []
            for s in x.split(16):  # 8 GB GPU: 128 images at 336 px do not fit
                o = self.net.get_image_features(pixel_values=s)
                out.append(o if torch.is_tensor(o) else o.pooler_output)
            return torch.cat(out)
    return Wrap(), lambda im: proc(images=im, return_tensors='pt')['pixel_values'][0]


path = Path('features') / out
sys.argv = [src, '--out', str(path)]
exec(compile(code, src, 'exec'), {'__name__': '__main__', 'CLIP_LOADER': clip_loader})
a, b = np.load(path), np.load(Path('features') / ref)
for k in ('y', 'center', 'official_test', 'unit', 'row'):
    assert np.array_equal(a[k], b[k]), f'{k} differs from {ref}'
assert np.allclose(np.linalg.norm(a['x'], axis=1), 1, atol=1e-4)
print('VERIFIED same records as', ref, a['x'].shape)
