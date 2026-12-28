"""Pre-release utility forecast (Proposition 4): uses only official-TRAIN class counts,
the public mechanism and an assumed ||mu||^2 (estimated from train features); no test data.

For a target with n_k local records of class k and anticipated peer count N_k, the fraction
of local prototype MSE that fusion can remove is at most 1/(1+rho_k),
rho_k = V (d+1) n_k / (N_k^2 (1 - ||mu_k||^2)),  V = (C-1) sigma(eps, delta)^2.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from trustfed_v6.fusion import analytic_gaussian_sigma  # noqa: E402

K = 8


def main(features='../02_Code/features/fedisic_biomedclip.npz', out='../04_Outputs/results/v6/analysis'):
    out = Path(out); (out / 'figures').mkdir(parents=True, exist_ok=True)
    z = np.load(features)
    tr = ~z['official_test']
    X, Y, C = z['x'][tr], z['y'][tr], z['center'][tr]
    centers = np.unique(C)
    # ||mu_k||^2 in the public-projection space is close to the native one after renormalisation;
    # use the native train estimate (an assumption a site would make from its own data)
    mu2 = np.array([float(np.sum(X[Y == k].mean(0) ** 2)) for k in range(K)])
    eps_grid = np.array([0.25, 0.5, 1, 2, 4, 8, 16])
    res = {'mu_norm2': mu2.round(4).tolist(), 'sigma': {}, 'rows': []}
    for e in eps_grid:
        res['sigma'][str(e)] = analytic_gaussian_sigma(float(e), 1e-5)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, n_local in zip(axes, [64, 'all']):
        for d, ls in zip([16, 64, 512], [':', '-', '--']):
            fr = []
            for e in eps_grid:
                V = (len(centers) - 1) * analytic_gaussian_sigma(float(e), 1e-5) ** 2
                vals = []
                for c in centers:
                    nc = np.bincount(Y[C == c], minlength=K).astype(float)
                    if n_local != 'all':
                        nc = nc * (n_local / nc.sum())
                    Np = np.bincount(Y[C != c], minlength=K).astype(float)
                    for k in range(K):
                        if nc[k] >= 1 and Np[k] > 0:
                            rho = V * (d + 1) * nc[k] / (Np[k] ** 2 * (1 - mu2[k]))
                            vals.append(1 / (1 + rho))
                            res['rows'].append(dict(n_local=str(n_local), d=d, eps=float(e), center=int(c), cls=k,
                                                    n_k=float(nc[k]), N_k=float(Np[k]), rho=float(rho),
                                                    max_fraction=float(1 / (1 + rho))))
                fr.append(np.median(vals))
            ax.plot(eps_grid, fr, ls=ls, marker='o', ms=3, label=f'd = {d}')
        ax.set_xscale('log', base=2)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel('privacy budget ε (δ = 1e-5)')
        ax.set_title(f'local records: {n_local} (expected class mix)')
        ax.grid(alpha=.3)
    axes[0].set_ylabel('median bound on removable\nfraction of local prototype MSE')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'figures' / 'fig_prerelease_forecast.pdf')
    fig.savefig(out / 'figures' / 'fig_prerelease_forecast.png', dpi=200)
    (out / 'prerelease_forecast.json').write_text(json.dumps(res, indent=0))
    for e in (1, 4):
        print('eps', e, 'sigma', round(res['sigma'][str(float(e))], 3))


if __name__ == '__main__':
    main()
