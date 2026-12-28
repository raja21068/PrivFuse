"""Generate all v6 tables/figures from final result CSVs (no manual numbers)."""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LABEL = {'local_lda': 'Local LDA', 'local_lr': 'Local LR', 'local_lr_native': 'Local LR (native dim.)',
         'dp_global_lda': 'Global DP prototypes (LDA)', 'dppl_cosine': 'DPPL-style cosine',
         'count_fusion': 'Count-weighted fusion', 'peer_only_lda': 'Peer DP prototypes only',
         'shrink_dp': 'Scalar shrinkage (DP-aware)', 'shrink_nodp': 'Scalar shrinkage (DP-unaware)',
         'shrink_spec': 'Spectral shrinkage', 'shrink_spec_nodp': 'Spectral shrinkage (DP-unaware)',
         'shrink_spec_iso': 'Spectral shrinkage (isotropic shift)',
         'privfuse_oc': 'PrivFuse (proposed)', 'privfuse_oc_nodp': 'PrivFuse w/o DP variance',
         'global_oc_lda': 'Offset-corrected peer prototypes',
         'privfuse_oc+gate': 'PrivFuse + audit gate', 'dp_global_lda+gate': 'Global DP + audit gate',
         'riskcoupled_v5+gate': 'RiskCoupled v5 + gate', 'riskcoupled_v5_local': 'v5 local softmax head',
         'pooled_lr_nonprivate': 'Pooled LR (non-private ref.)',
         'privfuse': 'privfuse (gate absent)', 'privfuse_raw': 'privfuse_raw', 'privfuse_drop': 'privfuse_drop'}
MAIN = ['local_lr', 'local_lda', 'dppl_cosine', 'dp_global_lda', 'count_fusion', 'privfuse_oc',
        'privfuse_oc+gate', 'riskcoupled_v5+gate', 'pooled_lr_nonprivate']
ABL = ['local_lda', 'shrink_dp', 'shrink_nodp', 'shrink_spec', 'shrink_spec_nodp', 'privfuse_oc_nodp',
       'global_oc_lda', 'privfuse_oc']
PRIMARY = dict(eps=1.0, budget_label='64')


def signflip_p(v):
    v = np.asarray(v, float)
    stats = [abs(np.mean(v * np.array(s))) for s in itertools.product((-1, 1), repeat=len(v))]
    return float(np.mean(np.array(stats) >= abs(v.mean()) - 1e-12))


def center_means(df, metric='bacc'):
    return df.groupby(['center', 'method'])[metric].mean().unstack()


def esc(s):
    return s.replace('_', '\\_').replace('%', '\\%')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--final', default='../04_Outputs/results/v6/final')
    ap.add_argument('--out', default='../04_Outputs/results/v6/analysis')
    a = ap.parse_args()
    fin, out = Path(a.final), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    figdir = out / 'figures'
    figdir.mkdir(exist_ok=True)
    summary = {}

    prim = pd.read_csv(fin / 'biomedclip_d64.csv')
    prim['budget_label'] = prim['budget_label'].astype(str)
    clipl = pd.read_csv(fin / 'clipl14_d64.csv') if (fin / 'clipl14_d64.csv').exists() else None
    if clipl is not None:
        clipl['budget_label'] = clipl['budget_label'].astype(str)
    dsw = pd.read_csv(fin / 'biomedclip_dsweep.csv') if (fin / 'biomedclip_dsweep.csv').exists() else None
    if dsw is not None:
        dsw['budget_label'] = dsw['budget_label'].astype(str)

    # ---------------- primary analysis -------------------------------------------------
    def primary_block(df, tag):
        sel = df[(df.eps == PRIMARY['eps']) & (df.budget_label == PRIMARY['budget_label'])]
        cm = center_means(sel)
        sd = sel.groupby(['center', 'method']).bacc.std().unstack()
        res = {}
        for name, comp in (('P1', 'local_lda'), ('P2', 'dp_global_lda'), ('P3', 'count_fusion'),
                           ('vs_local_lr', 'local_lr'), ('vs_dppl', 'dppl_cosine')):
            diff = cm['privfuse_oc'] - cm[comp]
            res[name] = {'comparator': comp, 'per_center': diff.round(4).to_dict(),
                         'center_mean': float(diff.mean()), 'n_positive': int((diff > 0).sum()),
                         'signflip_p_exploratory': signflip_p(diff.values)}
        tab = cm[[m for m in MAIN if m in cm.columns]].T
        tab.columns = [f'C{c}' for c in tab.columns]
        tab['Mean'] = tab.mean(1)
        tab.index = [LABEL[m] for m in tab.index]
        sdtab = sd[[m for m in MAIN if m in sd.columns]].T
        return tab, res, sdtab

    tab, res, sdtab = primary_block(prim, 'biomedclip')
    summary['primary_biomedclip'] = res
    tab.round(4).to_csv(out / 'table_primary_biomedclip.csv')
    sdtab.round(4).to_csv(out / 'table_primary_biomedclip_sd.csv')
    write_tex(tab, out / 'table_primary_biomedclip.tex',
              'Official-test balanced accuracy per center at the primary setting (BiomedCLIP, $d=64$, '
              '$\\varepsilon=1$, $\\delta=10^{-5}$, $n_b=64$ local training records). Mean over 20 repetitions '
              '(training subsample and DP noise redrawn); C0--C5 are the six source centers; Mean is the '
              'center-unweighted mean. The pooled LR row is a non-private reference that is not privacy-matched.',
              'tab:primary')
    if clipl is not None:
        tab2, res2, _ = primary_block(clipl, 'clipl')
        summary['primary_clipl14'] = res2
        tab2.round(4).to_csv(out / 'table_primary_clipl14.csv')
        write_tex(tab2, out / 'table_primary_clipl14.tex',
                  'As Table~\\ref{tab:primary} with CLIP ViT-L/14-336 features (secondary encoder).',
                  'tab:primary_clip')

    # ---------------- grid: gain over local and over global DP ------------------------
    def grid(df):
        cm = df.groupby(['eps', 'budget_label', 'center', 'method']).bacc.mean().unstack()
        g = {}
        for comp in ('local_lda', 'local_lr', 'dp_global_lda', 'dppl_cosine'):
            diff = (cm['privfuse_oc'] - cm[comp]).groupby(['eps', 'budget_label']).mean().unstack()
            npos = ((cm['privfuse_oc'] - cm[comp]) > 0).groupby(['eps', 'budget_label']).sum().unstack()
            g[comp] = (diff, npos)
        return cm, g

    order = ['16', '32', '64', '128', '256', 'all']
    cm, g = grid(prim)
    for comp, (diff, npos) in g.items():
        diff = diff[[c for c in order if c in diff.columns]]
        npos = npos[[c for c in order if c in npos.columns]]
        diff.round(4).to_csv(out / f'grid_gain_vs_{comp}.csv')
        npos.to_csv(out / f'grid_npos_vs_{comp}.csv')
    summary['grid_gain_vs_local_lda'] = g['local_lda'][0].round(4).to_dict()
    # secondary endpoint: macro-F1 at the primary setting
    selp = prim[(prim.eps == PRIMARY['eps']) & (prim.budget_label == PRIMARY['budget_label'])]
    f1 = center_means(selp, 'macro_f1')[[m for m in MAIN if m in selp.method.unique()]].T
    f1.columns = [f'C{c}' for c in f1.columns]
    f1['Mean'] = f1.mean(1)
    f1.index = [LABEL[m] for m in f1.index]
    f1.round(4).to_csv(out / 'table_primary_macro_f1.csv')

    # ---------------- figure: bAcc vs local size ---------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    meth = ['local_lr', 'local_lda', 'dppl_cosine', 'dp_global_lda', 'privfuse_oc', 'pooled_lr_nonprivate']
    colors = dict(zip(meth, ['#7f7f7f', '#1f77b4', '#ff7f0e', '#9467bd', '#d62728', '#2ca02c']))
    for ax, e in zip(axes, [1.0, 4.0, float('inf')]):
        sub = prim[prim.eps == e]
        m = sub.groupby(['budget_label', 'center', 'method']).bacc.mean().groupby(['budget_label', 'method']).mean().unstack()
        m = m.loc[[c for c in order if c in m.index]]
        for k in meth:
            if k in m:
                ls = '--' if k == 'pooled_lr_nonprivate' else '-'
                ax.plot(range(len(m)), m[k], marker='o', ms=3, ls=ls, color=colors[k], label=LABEL[k])
        ax.set_xticks(range(len(m)))
        ax.set_xticklabels(m.index)
        ax.set_title(f'ε = {e:g}' if np.isfinite(e) else 'ε = ∞ (no noise)')
        ax.set_xlabel('local training records $n_b$')
        ax.grid(alpha=.3)
    axes[0].set_ylabel('center-mean balanced accuracy')
    axes[0].legend(fontsize=7, loc='lower right')
    fig.tight_layout()
    fig.savefig(figdir / 'fig_budget_curves.pdf')
    fig.savefig(figdir / 'fig_budget_curves.png', dpi=200)
    plt.close(fig)

    # ---------------- heatmap of gain over local LDA ------------------------------------
    diff = g['local_lda'][0][[c for c in order if c in g['local_lda'][0].columns]]
    npos = g['local_lda'][1][[c for c in order if c in g['local_lda'][1].columns]]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    vmax = np.nanmax(np.abs(diff.values))
    im = ax.imshow(diff.values, cmap='RdBu', vmin=-vmax, vmax=vmax, aspect='auto')
    ax.set_xticks(range(diff.shape[1]))
    ax.set_xticklabels(diff.columns)
    ax.set_yticks(range(diff.shape[0]))
    ax.set_yticklabels([f'{e:g}' if np.isfinite(e) else '∞' for e in diff.index])
    for i in range(diff.shape[0]):
        for j in range(diff.shape[1]):
            ax.text(j, i, f'{diff.values[i, j]:+.3f}\n{int(npos.values[i, j])}/6', ha='center', va='center', fontsize=6.5)
    ax.set_xlabel('local training records $n_b$')
    ax.set_ylabel('privacy budget ε (δ=1e-5)')
    fig.colorbar(im, ax=ax, label='Δ balanced accuracy vs local LDA')
    fig.tight_layout()
    fig.savefig(figdir / 'fig_gain_heatmap.pdf')
    fig.savefig(figdir / 'fig_gain_heatmap.png', dpi=200)
    plt.close(fig)

    # ---------------- ablations ---------------------------------------------------------
    ab = prim[prim.method.isin(ABL)]
    abt = ab[ab.eps.isin([1.0, 4.0, float('inf')]) & ab.budget_label.isin(['16', '64', '256'])]
    abtab = abt.groupby(['eps', 'budget_label', 'center', 'method']).bacc.mean().groupby(
        ['eps', 'budget_label', 'method']).mean().unstack(['eps', 'budget_label'])
    abtab = abtab.loc[[m for m in ABL if m in abtab.index]]
    abtab = abtab[[(e, b) for e in (1.0, 4.0, float('inf')) for b in ('16', '64', '256')]]
    abtab.index = [LABEL[m] for m in abtab.index]
    abtab.columns = [f"ε={e:g}, n={b}" if np.isfinite(e) else f"ε=∞, n={b}" for e, b in abtab.columns]
    abtab.round(4).to_csv(out / 'table_ablation.csv')
    write_tex(abtab, out / 'table_ablation.tex',
              'Ablation (BiomedCLIP, $d=64$, center-mean balanced accuracy over 20 repetitions). '
              'Scalar DP-aware and DP-unaware shrinkage coincide, as predicted by Proposition~\\ref{prop:absorb}.',
              'tab:ablation')
    same = prim[prim.method.isin(['shrink_dp', 'shrink_nodp'])].pivot_table(
        index=['eps', 'budget_label', 'center', 'rep'], columns='method', values='bacc')
    summary['scalar_dp_vs_nodp_max_abs_diff'] = float((same['shrink_dp'] - same['shrink_nodp']).abs().max())
    summary['scalar_dp_vs_nodp_frac_identical'] = float(((same['shrink_dp'] - same['shrink_nodp']).abs() < 1e-12).mean())

    # ---------------- gates / abstention ------------------------------------------------
    gates = prim[prim.method.str.endswith('+gate')].groupby(['method', 'eps']).accepted.mean().unstack()
    gates.round(3).to_csv(out / 'table_gate_acceptance.csv')
    summary['gate_acceptance'] = {m: {str(k): float(v) for k, v in r.items()} for m, r in gates.iterrows()}

    # ---------------- dimension sweep ---------------------------------------------------
    if dsw is not None:
        alld = pd.concat([dsw, prim[prim.d == 64]])
        sub = alld[alld.method.isin(['local_lda', 'privfuse_oc', 'dp_global_lda']) & alld.eps.isin([1.0, 4.0, float('inf')])
                   & alld.budget_label.isin(['16', '64', 'all'])]
        dt = sub.groupby(['budget_label', 'eps', 'center', 'd', 'method']).bacc.mean().groupby(
            ['budget_label', 'eps', 'd', 'method']).mean().unstack('method')
        dt['gain_vs_local'] = dt['privfuse_oc'] - dt['local_lda']
        dt.round(4).to_csv(out / 'table_dim_sweep.csv')
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=False)
        for ax, b in zip(axes, ['16', '64', 'all']):
            for e, c in zip([1.0, 4.0, float('inf')], ['#d62728', '#ff7f0e', '#1f77b4']):
                s = dt.loc[(b, e)]
                ax.plot(s.index, s['gain_vs_local'], marker='o', color=c, label=f'ε={e:g}' if np.isfinite(e) else 'ε=∞')
            ax.axhline(0, color='k', lw=.6)
            ax.set_xscale('log', base=2)
            ax.set_title(f'$n_b$ = {b}')
            ax.set_xlabel('released dimension d')
            ax.grid(alpha=.3)
        axes[0].set_ylabel('Δ bAcc, PrivFuse − local LDA')
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figdir / 'fig_dim_sweep.pdf')
        fig.savefig(figdir / 'fig_dim_sweep.png', dpi=200)
        plt.close(fig)

    # ---------------- mechanism: forecast calibration ------------------------------------
    diag = pd.read_csv(fin / 'biomedclip_d64_classdiag.csv')
    diag['budget_label'] = diag['budget_label'].astype(str)
    dd = diag[diag.err_local.notna() & diag.err_fused.notna() & (diag.n_local >= 2) & diag.usable].copy()
    dd['realized_gain'] = dd.err_local - dd.err_fused
    cal = dd.groupby(['eps', 'budget_label']).agg(classes=('cls', 'size'), mean_weight=('weight', 'mean'),
                                                  err_local=('err_local', 'mean'), err_fused=('err_fused', 'mean'),
                                                  forecast_gain=('forecast_gain', 'mean'),
                                                  realized_gain=('realized_gain', 'mean'))
    cal['relative_reduction'] = cal.realized_gain / cal.err_local
    cal.round(5).to_csv(out / 'table_forecast_calibration.csv')
    summary['forecast_spearman'] = float(dd[['forecast_gain', 'realized_gain']].corr('spearman').iloc[0, 1])
    summary['forecast_pearson'] = float(dd[['forecast_gain', 'realized_gain']].corr().iloc[0, 1])
    agg = dd.groupby(['eps', 'budget_label', 'center', 'cls'])[['forecast_gain', 'realized_gain']].mean().reset_index()
    summary['forecast_pearson_cellmeans'] = float(agg[['forecast_gain', 'realized_gain']].corr().iloc[0, 1])
    fig, ax = plt.subplots(figsize=(4.4, 4))
    for e, c in zip(sorted(agg.eps.unique()), plt.cm.viridis(np.linspace(0, 1, agg.eps.nunique()))):
        s = agg[agg.eps == e]
        ax.scatter(s.forecast_gain, s.realized_gain, s=8, color=c, label=f'ε={e:g}' if np.isfinite(e) else 'ε=∞', alpha=.7)
    lim = [min(agg.forecast_gain.min(), agg.realized_gain.min()), max(agg.forecast_gain.max(), agg.realized_gain.max())]
    ax.plot(lim, lim, 'k--', lw=.7)
    ax.set_xlabel('forecast reduction of prototype MSE')
    ax.set_ylabel('realized reduction (unbiased, official test)')
    ax.legend(fontsize=6, ncol=2)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(figdir / 'fig_forecast_calibration.pdf')
    fig.savefig(figdir / 'fig_forecast_calibration.png', dpi=200)
    plt.close(fig)

    write_macros(out, summary, prim, clipl, g, cal, gates, tab)
    summary['n_rows'] = {'primary': int(len(prim)), 'clipl': int(len(clipl)) if clipl is not None else 0,
                         'dsweep': int(len(dsw)) if dsw is not None else 0}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float)[:6000])


def write_macros(out, summary, prim, clipl, g, cal, gates, tab):
    """Every number quoted in the manuscript prose comes from this file."""
    M = {}

    def put(name, val, fmt='{:+.3f}'):
        M[name] = fmt.format(val)

    for enc, key in (('B', 'primary_biomedclip'), ('L', 'primary_clipl14')):
        if key not in summary:
            continue
        for c, r in summary[key].items():
            tag = {'P1': 'POne', 'P2': 'PTwo', 'P3': 'PThree', 'vs_local_lr': 'LR', 'vs_dppl': 'DPPL'}[c]
            put(f'{enc}{tag}', r['center_mean'])
            put(f'{enc}{tag}Npos', r['n_positive'], '{:d}')
            put(f'{enc}{tag}P', r['signflip_p_exploratory'], '{:.3f}')
    for m, lab in (('PrivFuse (proposed)', 'PF'), ('Local LR', 'LocLR'), ('Local LDA', 'LocLDA'),
                   ('Pooled LR (non-private ref.)', 'Pooled'), ('DPPL-style cosine', 'DPPL'),
                   ('Global DP prototypes (LDA)', 'GDP')):
        put(f'Mean{lab}', float(tab.loc[m, 'Mean']), '{:.3f}')
    gl, glr = g['local_lda'][0], g['local_lr'][0]
    for e, et in ((1.0, 'One'), (4.0, 'Four'), (float('inf'), 'Inf')):
        for b, bt in (('16', 'Sixteen'), ('32', 'ThirtyTwo'), ('64', 'SixtyFour'), ('128', 'OneTwoEight'),
                      ('256', 'TwoFiveSix'), ('all', 'All')):
            put(f'GainLDA{et}{bt}', float(gl.loc[e, b]))
            put(f'GainLR{et}{bt}', float(glr.loc[e, b]))
    for e, et in ((0.25, 'Quarter'), (1.0, 'One'), (4.0, 'Four'), (float('inf'), 'Inf')):
        for b, bt in (('16', 'Sixteen'), ('64', 'SixtyFour'), ('256', 'TwoFiveSix')):
            r = cal.loc[(e, b)]
            put(f'RelRed{et}{bt}', 100 * float(r.relative_reduction), '{:.0f}')
            put(f'FcRatio{et}{bt}', float(r.forecast_gain / r.realized_gain), '{:.2f}')
    put('FcSpearman', summary['forecast_spearman'], '{:.2f}')
    put('FcPearsonCells', summary['forecast_pearson_cellmeans'], '{:.2f}')
    put('AbsorbIdentical', 100 * summary['scalar_dp_vs_nodp_frac_identical'], '{:.0f}')
    acc = gates
    put('GatePFmin', 100 * float(acc.loc['privfuse_oc+gate'].min()), '{:.0f}')
    put('GatePFmax', 100 * float(acc.loc['privfuse_oc+gate'].max()), '{:.0f}')
    put('GateGDPmin', 100 * float(acc.loc['dp_global_lda+gate'].min()), '{:.0f}')
    put('GateGDPmax', 100 * float(acc.loc['dp_global_lda+gate'].max()), '{:.0f}')
    put('GateRCinf', 100 * float(acc.loc['riskcoupled_v5+gate'][float('inf')]), '{:.0f}')
    put('GateRCeightmax', 100 * float(acc.loc['riskcoupled_v5+gate'][8.0]), '{:.1f}')
    lines = ['% AUTO-GENERATED by code/scripts/v6_analyze.py -- do not edit by hand']
    for k, v in M.items():
        lines.append(f'\\newcommand{{\\num{k}}}{{{v}}}')
    (out / 'numbers.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_tex(df, path, caption, label):
    cols = list(df.columns)
    lines = ['\\begin{table}[t]', '\\centering\\scriptsize', f'\\caption{{{caption}}}\\label{{{label}}}',
             '\\resizebox{\\textwidth}{!}{%' if len(cols) > 7 else '{%',
             '\\begin{tabular}{l' + 'r' * len(cols) + '}', '\\toprule',
             ' & '.join([''] + [esc(str(c)).replace('ε', '$\\varepsilon$').replace('∞', '$\\infty$') for c in cols]) + '\\\\',
             '\\midrule']
    for idx, row in df.iterrows():
        cells = ['{:.3f}'.format(x) if np.isfinite(x) else '--' for x in row.astype(float)]
        lines.append(' & '.join([esc(str(idx))] + cells) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
    Path(path).write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
