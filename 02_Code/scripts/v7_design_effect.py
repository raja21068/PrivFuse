"""Design effect of patient clustering on local class-mean error (post hoc diagnostic, v7).

For each site and class with >= 3 patients and >= 20 tiles: variance of the class mean under resampling of
PATIENTS (cluster bootstrap) divided by the i.i.d. estimate of Lemma 1, (1 - ||m||^2)/(n - 1). A ratio >> 1 means
Lemma 1 underestimates local error for clustered data, so fusion trusts local means too much.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('runner', HERE.parent / 'v6_run_experiments.py')
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)


def deff(features, tag, B=300, rng=np.random.default_rng(3)):
    z = np.load(features)
    X = R.project(z['x'], 64)
    Y, C, T, U = z['y'], z['center'], z['official_test'], z['unit']
    rows = []
    for c in np.unique(C):
        for k in np.unique(Y):
            sel = (C == c) & ~T & (Y == k)
            pats = np.unique(U[sel])
            if len(pats) < 3 or sel.sum() < 20:
                continue
            x, u = X[sel], U[sel]
            m = x.mean(0)
            v_iid = max(1 - float(m @ m), 1e-9) / (len(x) - 1)
            idx = {p: np.where(u == p)[0] for p in pats}
            boots = []
            for _ in range(B):
                bp = rng.choice(pats, len(pats), replace=True)
                ii = np.concatenate([idx[p] for p in bp])
                boots.append(x[ii].mean(0))
            v_clu = float(np.mean(np.sum((np.array(boots) - np.mean(boots, 0)) ** 2, 1)))
            rows.append(dict(dataset=tag, site=int(c), cls=int(k), patients=len(pats), tiles=int(sel.sum()),
                             design_effect=v_clu / v_iid))
    return pd.DataFrame(rows)


def main():
    df = pd.concat([deff('../02_Code/features/camelyon_biomedclip.npz', 'Camelyon17'),
                    deff('../02_Code/features/tcga_biomedclip.npz', 'TCGA-CRC-DX')])
    out = Path('../04_Outputs/results/v7/analysis')
    df.round(3).to_csv(out / 'design_effect.csv', index=False)
    summ = df.groupby('dataset').design_effect.describe()[['count', '25%', '50%', '75%']].round(1)
    BS = chr(92)
    lines = [f'{BS}newcommand{{{BS}numDeff{t}}}{{{summ.loc[n, "50%"]:.0f}}}' for n, t in (('Camelyon17', 'Cam'), ('TCGA-CRC-DX', 'TCGA'))]
    lines += [f'{BS}newcommand{{{BS}numDeff{t}Q}}{{{summ.loc[n, "25%"]:.0f}--{summ.loc[n, "75%"]:.0f}}}'
              for n, t in (('Camelyon17', 'Cam'), ('TCGA-CRC-DX', 'TCGA'))]
    (out / 'numbers_deff.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (out / 'design_effect_summary.json').write_text(summ.to_json())
    print(summ.to_string())


if __name__ == '__main__':
    main()
