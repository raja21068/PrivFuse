"""R1 addendum (protocol: 03_Evidence/protocol/R1_REVISION_PLAN.md, Addendum A). Run from 02_Code/.
Global models with (all) and without (loo) the packet of the target institution. Same packets, splits and seeds as r1_run.py.
Arms: dppl_{all,loo}, glda_{all,loo} (Global-DP), dpgh_{all,loo} (gamma=0.5), dpfedpft_loo (--pft only)."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import importlib.util
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
_s = importlib.util.spec_from_file_location('r1_run', HERE.parent / 'r1_run.py')
Q = importlib.util.module_from_spec(_s); _s.loader.exec_module(Q)
E, R, K, sig = Q.E, Q.R, Q.K, Q.sig


def one_rep(job):
    a, r = job
    z = np.load(a['features'])
    X, Y, CEN, TEST = R.project(z['x'], a['d'], a['proj_seed']), z['y'], z['center'], z['official_test']
    d = X.shape[1]; centers = sorted(np.unique(CEN))
    tr = {c: np.where((CEN == c) & ~TEST)[0] for c in centers}
    te = {c: np.where((CEN == c) & TEST)[0] for c in centers}
    rows = []
    for e in a['eps']:
        s, s3 = sig(e, Q.DELTA), sig(e, Q.DELTA, math.sqrt(3))
        q = lambda t: np.random.default_rng([r, int(1000 * e), t, d])
        g = q(99); pk = {c: E.release_packet(X[tr[c]], Y[tr[c]], K, s, g) for c in centers}
        g = q(205); po = {c: Q.moments_packet(X[tr[c]], Y[tr[c]], s3, g, False) for c in centers}
        if a['pft']:
            g = q(203); pc = {c: Q.moments_packet(X[tr[c]], Y[tr[c]], s3, g, True) for c in centers}
        for c in centers:
            i = np.random.default_rng([r, int(c), 7]).permutation(tr[c])
            pool, xte, yte = i[int(round(0.3 * len(i))):], X[te[c]], Y[te[c]]
            for tag, use in (('all', centers), ('loo', [j for j in centers if j != c])):
                gl = E.global_protos(sum(pk[j] for j in use), s ** 2 * len(use), d)
                h = Q.gauss_head({j: po[j] for j in use}, s3, d, 0.5)
                fixed = {f'dppl_{tag}': Q.cosine(gl, xte),
                         f'dpgh_{tag}': xte @ h[0].T + h[1] if h else np.zeros((len(xte), K))}
                if a['pft'] and tag == 'loo':
                    xs, ys = Q.fedpft_synth({j: pc[j] for j in use}, s3, d, np.random.default_rng([r, int(1000 * e), 304, d, int(c)]))
                    fixed['dpfedpft_loo'] = Q.lr_proba(xs, ys, xte)
                for nb in (16, 64):
                    loc = pool if nb >= len(pool) else np.random.default_rng([r, int(c), nb, 11]).choice(pool, nb, replace=False)
                    xl, yl = X[loc], Y[loc]; n = np.bincount(yl, minlength=K)
                    for m, P in {**fixed, f'glda_{tag}': E.LDA(gl, xl, yl, n).proba(xte)}.items():
                        rows.append(dict(d=d, proj_seed=a['proj_seed'], center=int(c), rep=r, eps=e, budget_label=nb, method=m, **Q.metric(yte, P)))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', required=True); p.add_argument('--out', required=True)
    p.add_argument('--d', type=int, default=64); p.add_argument('--proj-seed', type=int, default=20261012)
    p.add_argument('--eps', type=float, nargs='+', default=[1.0]); p.add_argument('--reps', type=int, default=20)
    p.add_argument('--workers', type=int, default=10); p.add_argument('--pft', action='store_true')
    a = vars(p.parse_args()); out = Path(a['out'])
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    with ProcessPoolExecutor(a['workers']) as ex:
        rows = [q for part in ex.map(one_rep, [(a, r) for r in range(a['reps'])]) for q in part]
    pd.DataFrame(rows).to_csv(out, index=False); print('wrote', out, len(rows), flush=True)
