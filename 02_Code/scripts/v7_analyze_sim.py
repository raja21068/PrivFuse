"""Analyse the v7 factorial simulation: figures, a summary table and LaTeX macros (numbers_sim.tex)."""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SIM = Path('../04_Outputs/results/v7/sim')
OUT = Path('../04_Outputs/results/v7/analysis')
LAB = {'scalar_dp': 'Scalar plug-in (DP-aware)', 'scalar_nodp': 'Scalar plug-in (DP-unaware)',
       'inverse_var': 'Inverse-variance (no shift)', 'oracle_scalar': 'Oracle scalar',
       'spectral_lw': 'Spectral, LW, proportional shift', 'spectral_lw_own': 'Spectral, LW, own-gap shift',
       'spectral_lw_shared': 'Spectral, LW, shared shift profile', 'spectral_iso': 'Spectral, isotropic cov.',
       'spectral_iso_shared': 'Spectral, isotropic, shared profile',
       'spectral_trueSigma': 'Spectral, true $\\Sigma$, proportional',
       'spectral_trueSigma_shared': 'Spectral, true $\\Sigma$, shared profile', 'oracle_spectral': 'Oracle spectral'}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'figures').mkdir(exist_ok=True)
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(SIM / 'sim_shard*.csv')))])
    M = []
    put = lambda k, v, f='{:.2f}': M.append(f'\\newcommand{{\\num{k}}}{{{f.format(v)}}}')
    # Table: mean relative risk by method x regime (shift > 0 cells)
    s = d[d['shift'] > 0]
    tab = s.groupby(['method', 'struct']).rel_risk.mean().unstack()
    tabm = s.groupby(['method', 'struct']).rel_risk_mahal.mean().unstack()
    tab = tab.join(tabm, rsuffix='_mahal').drop(index='local')
    order = [m for m in LAB if m in tab.index]
    tab = tab.loc[order]
    tab.index = [LAB[m] for m in tab.index]
    tab.round(4).to_csv(OUT / 'table_sim_summary.csv')
    L = ['\\begin{table}[t]', '\\centering\\scriptsize',
         '\\caption{Simulation (Section~\\ref{sec:sim}): risk relative to the local mean (lower is better), averaged over '
         'all cells with non-zero shift. ``Shared'': all classes shift along a common direction; ``random'': '
         'class-specific random shift directions. Oracle rows use the true covariance and shift (not feasible).}'
         '\\label{tab:sim}', '\\begin{tabular}{lrrrr}', '\\toprule',
         'Estimator & \\multicolumn{2}{c}{Euclidean} & \\multicolumn{2}{c}{Mahalanobis}\\\\',
         ' & shared & random & shared & random\\\\', '\\midrule']
    for i, r in tab.iterrows():
        L.append(f"{i} & {r['shared']:.3f} & {r['random']:.3f} & {r['shared_mahal']:.3f} & {r['random_mahal']:.3f}\\\\")
    L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    (OUT / 'table_sim.tex').write_text('\n'.join(L), encoding='utf-8')
    for m, k in (('scalar_dp', 'ScalarDP'), ('scalar_nodp', 'ScalarNoDP'), ('oracle_scalar', 'OrScalar'),
                 ('oracle_spectral', 'OrSpectral'), ('spectral_lw', 'SpecProp'), ('spectral_lw_shared', 'SpecShared'),
                 ('spectral_lw_own', 'SpecOwn'), ('spectral_iso_shared', 'SpecIsoShared'),
                 ('spectral_trueSigma_shared', 'SpecTrueShared')):
        for st in ('shared', 'random'):
            put(f'Sim{k}{st.capitalize()}', float(tab.loc[LAB[m], st]))
    # Prop 3 check: oracle spectral advantage over oracle scalar vs kappa, with/without privacy noise, zero shift
    z = d[(d['shift'] == 0) & (d.struct == 'shared') & (d.phi == 0)]
    adv = z.pivot_table(index=['kappa', 'eps', 'n', 'N', 'theta'], columns='method', values='rel_risk')
    adv['gap'] = adv['oracle_scalar'] - adv['oracle_spectral']
    g = adv.groupby(['kappa', 'eps']).gap.mean().unstack()
    g.round(4).to_csv(OUT / 'sim_prop3_advantage.csv')
    put('SimAdvKappaOneEpsOne', float(g.loc[1, 1.0]), '{:.3f}')
    put('SimAdvKappaHundredEpsOne', float(g.loc[100, 1.0]), '{:.3f}')
    put('SimAdvKappaHundredEpsInf', abs(float(g.loc[100, float('inf')])), '{:.3f}')
    # Figure: relative risk vs kappa (shift 0.1, n 16, N 2000, eps 1, phi 0), shared and random structure
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    meths = ['scalar_dp', 'oracle_scalar', 'spectral_lw', 'spectral_lw_shared', 'spectral_iso_shared', 'oracle_spectral']
    cols = dict(zip(meths, ['#7f7f7f', '#bcbd22', '#1f77b4', '#d62728', '#ff7f0e', '#2ca02c']))
    for ax, (st, th, title) in zip(axes, [('shared', 0, 'shared shift, along top eigenvector'),
                                           ('shared', 90, 'shared shift, along bottom eigenvector'),
                                           ('random', 0, 'class-specific random shift')]):
        q = d[(d.struct == st) & (d.theta == th) & (d['shift'] == 0.1) & (d.n == 16) & (d.N == 2000) & (d.eps == 1.0) & (d.phi == 0)]
        for m in meths:
            r = q[q.method == m].sort_values('kappa')
            ax.plot(r.kappa, r.rel_risk, marker='o', ms=3, color=cols[m], label=LAB[m].replace('$\\Sigma$', 'Σ'),
                    ls='--' if 'oracle' in m else '-')
        ax.set_xscale('log'); ax.set_title(title, fontsize=9); ax.set_xlabel('covariance anisotropy κ'); ax.grid(alpha=.3)
    axes[0].set_ylabel('risk relative to local mean'); axes[0].legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(OUT / 'figures' / 'fig_sim_kappa.pdf'); fig.savefig(OUT / 'figures' / 'fig_sim_kappa.png', dpi=180)
    plt.close(fig)
    # misalignment effect (phi) for feasible shared spectral
    mis = d[(d['shift'] > 0) & (d.struct == 'shared')].groupby(['phi', 'method']).rel_risk.mean().unstack()
    mis.round(4).to_csv(OUT / 'sim_misalignment.csv')
    put('SimSharedPhiZero', float(mis.loc[0, 'spectral_lw_shared'])); put('SimSharedPhiFortyFive', float(mis.loc[45, 'spectral_lw_shared']))
    put('SimScalarPhiFortyFive', float(mis.loc[45, 'scalar_dp']))
    # offset experiment
    o = pd.read_csv(SIM / 'offset.csv')
    ot = o.pivot_table(index=['common_shift', 'n_major'], columns='method', values='rel_risk').round(4)
    ot.to_csv(OUT / 'sim_offset.csv')
    big = o[o.common_shift > 0].groupby('method').rel_risk.mean()
    put('SimOCindep', float(big['oc_indep']), '{:.3f}'); put('SimOCdc', float(big['oc_dc']), '{:.3f}')
    put('SimNoOC', float(big['spectral_noOC']), '{:.3f}')
    zero = o[o.common_shift == 0].groupby('method').rel_risk.mean()
    put('SimOCindepZero', float(zero['oc_indep']), '{:.3f}'); put('SimOCdcZero', float(zero['oc_dc']), '{:.3f}')
    put('SimNoOCZero', float(zero['spectral_noOC']), '{:.3f}')
    put('SimCells', float(d.groupby(['kappa', 'shift', 'theta', 'phi', 'n', 'N', 'eps', 'struct']).ngroups), '{:.0f}')
    (OUT / 'numbers_sim.tex').write_text('\n'.join(M) + '\n', encoding='utf-8')
    print(tab.round(3).to_string()); print(g.round(4).to_string()); print(ot.to_string())


if __name__ == '__main__':
    main()
