"""Redraws six supplement figures with the names, colours and units of the main paper. Same stored results, no new computation."""
import glob, json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd
R = Path(__file__).resolve().parents[2]; O = R / '04_Outputs/results'; F = R / '04_Outputs/figures'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial'], 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6, 'lines.linewidth': 1.1, 'lines.markersize': 3, 'pdf.fonttype': 42, 'legend.frameon': False, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic'})
BL, OR, PK, GR, GN, SK = '#0072B2', '#E69F00', '#CC79A7', '#777777', '#009E73', '#56B4E9'
INF = float('inf'); EL = lambda e: '$\\varepsilon=\\infty$ (no noise)' if e == INF else f'$\\varepsilon={e:g}$'
def save(f, n): f.savefig(F / f'supp_{n}.pdf'); f.savefig(F / f'supp_{n}.png', dpi=300); plt.close(f)
def letters(ax):
    for a, l in zip(ax, 'abc'): a.text(-.12, 1.06, l, transform=a.transAxes, fontsize=8, fontweight='bold')
# simulation
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(O / 'v7/sim/sim_shard*.csv')))])
M = {'scalar_dp': ('Scalar', GR, '-'), 'spectral_lw': ('Direction-wise, proportional', PK, '-'), 'spectral_lw_shared': ('Direction-wise, shared profile', BL, '-'), 'spectral_iso_shared': ('Direction-wise, isotropic, shared profile', OR, '-'), 'oracle_scalar': ('Oracle scalar', GR, '--'), 'oracle_spectral': ('Oracle direction-wise', GN, '--')}
f, ax = plt.subplots(1, 3, figsize=(6.5, 2.35), sharey=True)
for a, (st, th, t) in zip(ax, [('shared', 0, 'Shared shift, high-variance direction'), ('shared', 90, 'Shared shift, low-variance direction'), ('random', 0, 'Class-specific shift')]):
    q = d[(d.struct == st) & (d.theta == th) & (d['shift'] == .1) & (d.n == 16) & (d.N == 2000) & (d.eps == 1) & (d.phi == 0)]
    for m, (l, c, ls) in M.items():
        r = q[q.method == m].sort_values('kappa'); a.plot(r.kappa, r.rel_risk, ls, marker='o', color=c, label=l)
    a.set_xscale('log'); a.set_title(t); a.set_xlabel('Covariance anisotropy $\\kappa$'); a.set_ylim(0, .72)
ax[0].set_ylabel('Risk relative to the local mean'); letters(ax)
f.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=3); f.tight_layout(rect=(0, .14, 1, 1)); save(f, 'sim')
# curves
P = pd.read_csv(O / 'v6/final/biomedclip_d64.csv'); P['b'] = P.budget_label.astype(str); order = ['16', '32', '64', '128', '256', 'all']
cm = lambda x, k: x.groupby(k + ['center', 'method']).bacc.mean().groupby(k + ['method']).mean().unstack()
M = {'local_lr': ('Local LR', BL, '-'), 'local_lda': ('Local LDA', SK, '-'), 'dppl_cosine': ('DPPL', GN, '-'), 'dp_global_lda': ('Global-DP', OR, '-'), 'privfuse_oc': ('PrivFuse', PK, '-'), 'pooled_lr_nonprivate': ('Pooled LR (not private)', GR, '--')}
f, ax = plt.subplots(1, 3, figsize=(6.5, 2.45), sharey=True)
for a, e in zip(ax, (1., 4., INF)):
    m = cm(P[P.eps == e], ['b']).loc[order] * 100
    for k, (l, c, ls) in M.items(): a.plot(range(6), m[k], ls, marker='o', color=c, label=l)
    a.set_xticks(range(6), order); a.set_title(EL(e)); a.set_xlabel('Local samples $n_b$')
ax[0].set_ylabel('BACC (%)'); letters(ax); f.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=6, columnspacing=1.2, handlelength=1.6); f.tight_layout(rect=(0, .07, 1, 1)); save(f, 'curves')
# heatmap
g = P[P.method.isin(['privfuse_oc', 'local_lda'])].groupby(['eps', 'b', 'center', 'method']).bacc.mean().unstack(); g = (g.privfuse_oc - g.local_lda) * 100
G = g.groupby(['eps', 'b']).mean().unstack()[order]; N = (g > 0).groupby(['eps', 'b']).sum().unstack()[order]
f, a = plt.subplots(figsize=(4.6, 2.7)); v = np.abs(G.values).max(); im = a.imshow(G.values, cmap='RdBu', vmin=-v, vmax=v, aspect='auto')
for i in range(len(G)):
    for j in range(6): a.text(j, i, f'{G.values[i, j]:.1f} ({N.values[i, j]})'.replace('-0.0', '0.0').replace('-', '\u2212'), ha='center', va='center', fontsize=6.5, color='white' if abs(G.values[i, j]) > .6 * v else 'black')
a.set_xticks(range(6), order); a.set_yticks(range(len(G)), ['∞' if e == INF else f'{e:g}' for e in G.index]); a.set_xlabel('Local samples $n_b$'); a.set_ylabel('Privacy budget $\\varepsilon$'); a.spines[:].set_visible(False); a.tick_params(length=0)
c = f.colorbar(im, ax=a, label='Gain over Local LDA (points)'); c.outline.set_visible(False); f.tight_layout(); save(f, 'heatmap')
# predicted vs measured
D = pd.read_csv(O / 'v6/final/biomedclip_d64_classdiag.csv'); D['b'] = D.budget_label.astype(str); D = D[D.err_local.notna() & D.err_fused.notna() & (D.n_local >= 2) & D.usable].copy(); D['real'] = D.err_local - D.err_fused
A = D.groupby(['eps', 'b', 'center', 'cls'])[['forecast_gain', 'real']].mean().reset_index(); f, a = plt.subplots(figsize=(3.2, 2.7)); E = sorted(A.eps.unique())
for e, c in zip(E, plt.cm.viridis(np.linspace(0, .93, len(E)))):
    s = A[A.eps == e]; a.scatter(s.forecast_gain, s.real, s=7, color=c, alpha=.8, lw=0, label='$\\varepsilon=\\infty$' if e == INF else f'$\\varepsilon={e:g}$')
l = [min(A.forecast_gain.min(), A.real.min()), max(A.forecast_gain.max(), A.real.max())]; a.plot(l, l, '--', color=GR, lw=.8); a.set_xlabel('Predicted reduction of the squared error'); a.set_ylabel('Measured reduction of the squared error'); a.legend(ncol=2, handletextpad=.1, columnspacing=.8); f.tight_layout(); save(f, 'forecast')
# ceiling
J = pd.DataFrame(json.load(open(O / 'v6/analysis/prerelease_forecast.json'))['rows']); f, ax = plt.subplots(1, 2, figsize=(5.4, 2.3), sharey=True)
for a, n in zip(ax, ('64', 'all')):
    for dd, c in zip((16, 64, 512), (BL, PK, GR)):
        r = J[(J.n_local == n) & (J.d == dd)].groupby('eps').max_fraction.median() * 100; a.plot(r.index, r.values, marker='o', color=c, label=f'$d={dd}$')
        if dd == 64: print('ceiling at eps=1, d=64, n =', n, round(r.loc[1.], 1))
    a.set_xscale('log', base=2); t = [.25, .5, 1, 2, 4, 8, 16]; a.set_xticks(t, [f'{x:g}' for x in t]); a.set_ylim(0, 102); a.set_xlabel('Privacy budget $\\varepsilon$'); a.set_title('All local samples' if n == 'all' else '64 local samples')
ax[0].set_ylabel('Largest removable error (%)'); ax[1].legend(); letters(ax); f.tight_layout(); save(f, 'ceiling')
# dimension
W = pd.read_csv(O / 'v6/final/biomedclip_dsweep.csv'); W['b'] = W.budget_label.astype(str); W = pd.concat([W, P[P.d == 64]]); t = cm(W[W.eps.isin([1., 4., INF]) & W.b.isin(['16', '64', 'all'])], ['b', 'eps', 'd']); t = (t.privfuse_oc - t.local_lda) * 100
f, ax = plt.subplots(1, 3, figsize=(6.5, 2.2))
for a, b in zip(ax, ('16', '64', 'all')):
    for e, c in zip((1., 4., INF), (PK, OR, BL)): s = t.loc[(b, e)]; a.plot(s.index, s.values, marker='o', color=c, label=EL(e))
    a.axhline(0, color='k', lw=.6); a.set_xscale('log', base=2); a.set_xticks([16, 32, 64, 128], ['16', '32', '64', '128']); a.set_title('All local samples' if b == 'all' else f'$n_b={b}$'); a.set_xlabel('Projection dimension $d$')
ax[0].set_ylabel('Gain over Local LDA (points)'); letters(ax); f.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=3); f.tight_layout(rect=(0, .08, 1, 1)); save(f, 'dim')
print(G.round(1).to_string()); print(t.loc[('16', 1.)].round(2).to_dict())
# confusion matrices in a readable size
cz = np.load(O / 'v6/ext/test/main_biomedclip_confusion.npz'); cls = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC']
f, ax = plt.subplots(2, 3, figsize=(6.5, 4.5)); ax = ax.ravel(); ax[5].axis('off')
for i, (a, (m, name)) in enumerate(zip(ax, [('local_lr', 'Local LR'), ('dppl_cosine', 'DPPL'), ('dp_global_lda', 'Global-DP'), ('dpfedavg_ft', 'DP-FedAvg+FT'), ('privfuse_oc', 'PrivFuse')])):
    C = sum(cz[k] for k in cz.files if k.startswith(m + '__')); C = C / np.maximum(C.sum(1, keepdims=True), 1) * 100; im = a.imshow(C, cmap='Blues', vmin=0, vmax=100)
    for r in range(8):
        for c in range(8): a.text(c, r, f'{C[r, c]:.0f}', ha='center', va='center', fontsize=6, color='white' if C[r, c] > 50 else 'black')
    a.set_xticks(range(8), cls, rotation=90); a.set_yticks(range(8), cls); a.tick_params(length=0); a.spines[:].set_visible(False); a.set_title(name)
    a.set_xlabel('Predicted class') if i > 1 else None; a.set_ylabel('True class') if i % 3 == 0 else None
c = f.colorbar(im, ax=ax[5], location='left', fraction=.08, aspect=14, label='Images of the true class (%)'); c.outline.set_visible(False)
f.tight_layout(w_pad=1.2); save(f, 'confusion')
