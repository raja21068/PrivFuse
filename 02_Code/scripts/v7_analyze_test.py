"""Analyse v7 test runs: primary tables, grids, decision evaluation, covariance comparison, mixed models,
matched-specificity operating points, patient-clustered bootstrap. Writes numbers_v7.tex + tables."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

ORDER = ['16', '32', '64', '128', '256', 'all']
T = Path('../04_Outputs/results/v7/test')
OUT = Path('../04_Outputs/results/v7/analysis')
LAB = {'local_lr': 'Local LR', 'local_lda_lw': 'Local LDA (LW)', 'local_lda_iso': 'Local LDA (isotropic)',
       'dp_global_lda': 'Global DP prototypes', 'inverse_var': 'Inverse-variance fusion (no shift)',
       'scalar_eb': 'Scalar gap-based shrinkage', 'peer_sim': 'Per-peer similarity weighting',
       'pf_lw_prop': 'PrivFuse v6 (LW)', 'privfuse_v7': 'PrivFuse (adaptive covariance)',
       'decide_post': 'PrivFuse-or-local (post-release decision)', 'decide_pre': 'PrivFuse-or-local (pre-release decision)',
       'oracle_scalar': 'Oracle scalar fusion$^\\dagger$', 'oracle_spectral': 'Oracle spectral fusion$^\\dagger$'}
DATA = {'FI': ('fedisic_biomedclip.csv', 'Fed-ISIC2019 (BiomedCLIP)'), 'FL': ('fedisic_clipl14.csv', 'Fed-ISIC2019 (CLIP-L)'),
        'CA': ('camelyon.csv', 'Camelyon17-WILDS'), 'TC': ('tcga.csv', 'TCGA-CRC-DX')}


def load(fn):
    d = pd.read_csv(T / fn)
    d['budget_label'] = d.budget_label.astype(str)
    return d


def signflip(v):
    import itertools
    v = np.asarray(v)
    s = [abs(np.mean(v * np.array(x))) for x in itertools.product((-1, 1), repeat=len(v))]
    return float(np.mean(np.array(s) >= abs(v.mean()) - 1e-12))


def mixed(d, a, b, eps=1.0, budget='64'):
    p = d[(d.eps == eps) & (d.budget_label == budget) & d.method.isin([a, b])].pivot_table(
        index=['center', 'rep'], columns='method', values='bacc').reset_index()
    p['diff'] = p[a] - p[b]
    fit = smf.mixedlm('diff ~ 1', p, groups=p['center']).fit(reml=True)
    lo, hi = fit.conf_int().loc['Intercept'].tolist()
    return float(fit.params['Intercept']), float(lo), float(hi)


def decision_eval(d, col):
    pf = d[d.method == 'privfuse_v7'].set_index(['center', 'rep', 'budget_label', 'eps'])
    lr = d[d.method == 'local_lr'].set_index(['center', 'rep', 'budget_label', 'eps']).bacc
    t = pf[['bacc', col]].join(lr.rename('lr')).dropna()
    fin = t.index.get_level_values('eps') < np.inf
    t = t[fin]
    y = (t.bacc > t.lr).astype(int)
    p = t[col]
    share = p >= 0.5
    chosen = np.where(share, t.bacc, t.lr)
    best = np.maximum(t.bacc, t.lr)
    out = dict(n=int(len(t)), base_rate=float(y.mean()), auroc=float(roc_auc_score(y, p)) if y.nunique() > 1 else np.nan,
               brier=float(np.mean((p - y) ** 2)), accuracy=float(np.mean(share == (y == 1))),
               harmful_share_rate=float(np.mean(y[share] == 0)) if share.any() else np.nan,
               missed_benefit_rate=float(np.mean(~share[y == 1])) if (y == 1).any() else np.nan,
               share_rate=float(share.mean()), regret=float(np.mean(best - chosen)),
               regret_always_share=float(np.mean(best - t.bacc)), regret_never_share=float(np.mean(best - t.lr)),
               gain_vs_local=float(np.mean(chosen - t.lr)))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    M, S = [], {}
    put = lambda k, v, f='{:+.3f}': M.append(f'\\newcommand{{\\num{k}}}{{{f.format(v) if np.isfinite(v) else "--"}}}')
    for key, (fn, name) in DATA.items():
        if not (T / fn).exists():
            continue
        d = load(fn)
        S[key] = {}
        cm = d.groupby(['eps', 'budget_label', 'center', 'method']).bacc.mean().unstack()
        prim = cm.loc[(1.0, '64')]
        meths = [m for m in LAB if m in prim.columns]
        tab = prim[meths].T
        tab.columns = [f'S{c}' for c in tab.columns]
        tab['Mean'] = tab.mean(1)
        tab.index = [LAB[m] for m in tab.index]
        tab.round(4).to_csv(OUT / f'v7_primary_{key}.csv')
        L = ['\\begin{table}[t]', '\\centering\\scriptsize',
             f'\\caption{{{name}: balanced accuracy at $\\varepsilon=1$, $n_b=64$ (mean over 20 repetitions; '
             'sites in columns). $^\\dagger$Oracle rows use test-set class means and are not feasible.}'
             f'\\label{{tab:v7prim{key}}}', '\\resizebox{\\textwidth}{!}{%' if tab.shape[1] > 8 else '{%',
             '\\begin{tabular}{l' + 'r' * tab.shape[1] + '}', '\\toprule', ' & '.join([''] + list(tab.columns)) + '\\\\',
             '\\midrule']
        for i, r in tab.iterrows():
            L.append(i + ' & ' + ' & '.join(f'{v:.3f}' for v in r) + '\\\\')
        L += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
        (OUT / f'table_v7_primary_{key}.tex').write_text('\n'.join(L), encoding='utf-8')
        # compact summary (used for many-site datasets): mean, median and #sites better than local LR
        diffs = prim[meths].sub(prim['local_lr'], axis=0)
        summ = pd.DataFrame({'Mean': prim[meths].mean(), 'Median': prim[meths].median(),
                             'Sites $>$ local LR': (diffs > 0).sum()}).loc[meths]
        summ.index = [LAB[m] for m in summ.index]
        L2 = ['\\begin{table}[t]', '\\centering\\scriptsize',
              f'\\caption{{{name}: site-level summary of balanced accuracy at $\\varepsilon=1$, $n_b=64$ over '
              f'{prim.shape[0]} sites (mean over 20 repetitions per site). $^\\dagger$Oracle rows use test-set class '
              'means and are not feasible.}' f'\\label{{tab:v7sum{key}}}',
              '\\begin{tabular}{lrrr}', '\\toprule', ' & Mean & Median & Sites $>$ local LR\\\\', '\\midrule']
        for i, r in summ.iterrows():
            L2.append(f"{i} & {r['Mean']:.3f} & {r['Median']:.3f} & {int(r['Sites $>$ local LR'])}\\\\")
        L2 += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
        (OUT / f'table_v7_summary_{key}.tex').write_text('\n'.join(L2), encoding='utf-8')
        for m, lab in (('privfuse_v7', 'PF'), ('local_lr', 'LR'), ('decide_post', 'Dec'), ('local_lda_lw', 'LDA'),
                       ('oracle_spectral', 'OrSp'), ('oracle_scalar', 'OrSc'), ('peer_sim', 'Sim'), ('scalar_eb', 'EB'),
                       ('pf_lw_prop', 'PFsix'), ('dp_global_lda', 'GDP')):
            if m in prim:
                put(f'V{key}Mean{lab}', float(prim[m].mean()), '{:.3f}')
        for a, b, tag in (('privfuse_v7', 'local_lr', 'PFvsLR'), ('decide_post', 'local_lr', 'DecvsLR'),
                          ('privfuse_v7', 'pf_lw_prop', 'PFvsSix'), ('privfuse_v7', 'local_lda_iso', 'PFvsLDAiso')):
            diff = prim[a] - prim[b]
            put(f'V{key}{tag}', float(diff.mean())); put(f'V{key}{tag}N', int((diff > 0).sum()), '{:d}')
            put(f'V{key}{tag}P', signflip(diff.values), '{:.3f}')
            est, lo, hi = mixed(d, a, b)
            put(f'V{key}{tag}Mix', est); put(f'V{key}{tag}Lo', lo); put(f'V{key}{tag}Hi', hi)
            S[key][tag] = dict(mean=float(diff.mean()), npos=int((diff > 0).sum()), p=signflip(diff.values),
                               mixed=[est, lo, hi], sites=int(len(diff)))
        put(f'V{key}Sites', float(prim.shape[0]), '{:.0f}')
        for a, b, tag in (('privfuse_v7', 'local_lr', 'PFvsLR'), ('decide_post', 'local_lr', 'DecvsLR')):
            g = (cm[a] - cm[b]).groupby(['eps', 'budget_label']).mean().unstack()[ORDER]
            n = ((cm[a] - cm[b]) > 0).groupby(['eps', 'budget_label']).sum().unstack()[ORDER]
            g.round(4).to_csv(OUT / f'v7_grid_{key}_{tag}.csv'); n.to_csv(OUT / f'v7_grid_{key}_{tag}_npos.csv')
            for e, et in ((1.0, 'One'), (4.0, 'Four')):
                for b_, bt in (('16', 'Sixteen'), ('64', 'SixtyFour'), ('256', 'TwoFiveSix'), ('all', 'All')):
                    put(f'V{key}G{tag}{et}{bt}', float(g.loc[e, b_]))
            fin = g.loc[[e for e in g.index if np.isfinite(e)]]
            put(f'V{key}G{tag}MinFinite', float(fin.values.min())); put(f'V{key}G{tag}MeanFinite', float(fin.values.mean()))
            S[key][f'grid_{tag}_min'] = float(fin.values.min())
        # decisions
        for col, tag in (('p_benefit_post', 'Post'), ('p_benefit_pre', 'Pre')):
            ev = decision_eval(d, col)
            S[key][f'decision_{tag}'] = ev
            for k_, v_ in ev.items():
                if k_ != 'n':
                    put(f'V{key}Dec{tag}{k_.replace("_", "").capitalize()}', v_, '{:.3f}')
        # covariance comparison at eps=1
        cov = cm.loc[1.0][[c for c in cm.columns if c.startswith('pf_') and c.endswith('_prop')] +
                          [c for c in cm.columns if c.startswith('local_lda_')]].groupby('budget_label').mean().loc[ORDER]
        cov.round(4).to_csv(OUT / f'v7_cov_{key}.csv')
        # matched specificity
        ms = d[(d.eps == 1.0) & (d.budget_label == '64') & d.method.isin(['privfuse_v7', 'local_lr_ms'])]
        if 'ms_sens' in ms:
            msm = ms.groupby(['method', 'center'])[['ms_sens', 'ms_spec']].mean().groupby('method').mean()
            S[key]['matched_spec'] = msm.round(4).to_dict()
            for m, lab in (('privfuse_v7', 'PF'), ('local_lr_ms', 'LR')):
                if m in msm.index:
                    put(f'V{key}MS{lab}Sens', float(msm.loc[m, 'ms_sens']), '{:.3f}')
                    put(f'V{key}MS{lab}Spec', float(msm.loc[m, 'ms_spec']), '{:.3f}')
        # table of grid for the paper (PFvsLR and DecvsLR)
        if key in ('FI', 'CA', 'TC'):
            gp = pd.read_csv(OUT / f'v7_grid_{key}_PFvsLR.csv', index_col=0)
            gd = pd.read_csv(OUT / f'v7_grid_{key}_DecvsLR.csv', index_col=0)
            lab = lambda e: '$\\infty$' if not np.isfinite(float(e)) else f'{float(e):g}'
            L = ['\\begin{table}[t]', '\\centering\\scriptsize',
                 f'\\caption{{{name}: difference in site-mean balanced accuracy versus local LR for PrivFuse (top) and '
                 'for the decision-augmented PrivFuse-or-local system (bottom), over privacy budgets and local sizes.}'
                 f'\\label{{tab:v7grid{key}}}', '\\begin{tabular}{l' + 'r' * 6 + '}', '\\toprule',
                 '$\\varepsilon$ & ' + ' & '.join(f'$n_b$={b}' for b in ORDER) + '\\\\', '\\midrule',
                 '\\multicolumn{7}{l}{\\emph{PrivFuse $-$ local LR}}\\\\']
            for e in gp.index:
                L.append(lab(e) + ' & ' + ' & '.join(f'{v:+.3f}' for v in gp.loc[e, ORDER]) + '\\\\')
            L.append('\\midrule\\multicolumn{7}{l}{\\emph{PrivFuse-or-local (post-release decision) $-$ local LR}}\\\\')
            for e in gd.index:
                if np.isfinite(float(e)):
                    L.append(lab(e) + ' & ' + ' & '.join(f'{v:+.3f}' for v in gd.loc[e, ORDER]) + '\\\\')
            L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
            (OUT / f'table_v7_grid_{key}.tex').write_text('\n'.join(L), encoding='utf-8')
    # genuinely small institutions: TCGA sites with ALL their local data (no subsampling)
    if (T / 'tcga.csv').exists():
        from scipy.stats import spearmanr
        d = load('tcga.csv')
        s = d[(d.budget_label == 'all') & (d.eps == 1.0) & d.method.isin(['privfuse_v7', 'local_lr'])]
        g = s.groupby(['center', 'method']).agg(bacc=('bacc', 'mean'), n=('n_budget', 'mean')).unstack()
        diff = g[('bacc', 'privfuse_v7')] - g[('bacc', 'local_lr')]
        size = g[('n', 'privfuse_v7')]
        r, p = spearmanr(size, diff)
        small = size <= size.median()
        res = dict(spearman_size_vs_gain=float(r), p=float(p), median_size=float(size.median()),
                   gain_small=float(diff[small].mean()), gain_large=float(diff[~small].mean()),
                   npos_small=int((diff[small] > 0).sum()), n_small=int(small.sum()),
                   npos_large=int((diff[~small] > 0).sum()), n_large=int((~small).sum()))
        S.setdefault('TC', {})['small_sites_all_data'] = res
        put('VTCSmallGain', res['gain_small']); put('VTCLargeGain', res['gain_large'])
        put('VTCSmallN', res['npos_small'], '{:d}'); put('VTCSmallTot', res['n_small'], '{:d}')
        put('VTCLargeN', res['npos_large'], '{:d}'); put('VTCLargeTot', res['n_large'], '{:d}')
        put('VTCSizeRho', r, '{:.2f}'); put('VTCSizeP', p, '{:.3f}'); put('VTCMedSize', res['median_size'], '{:.0f}')
    # patient-clustered bootstrap (Camelyon, TCGA)
    for key, fn, feat in (('CA', 'camelyon_preds.json', '../02_Code/features/camelyon_biomedclip.npz'),
                          ('TC', 'tcga_preds.json', '../02_Code/features/tcga_biomedclip.npz')):
        if not (T / fn).exists():
            continue
        z = np.load(feat)
        P = json.loads((T / fn).read_text())
        rng = np.random.default_rng(5)
        res = []
        for c in sorted({p['center'] for p in P}):
            runs = [p for p in P if p['center'] == c]
            idx = np.array(runs[0]['idx'])
            y = z['y'][idx]; u = z['unit'][idx]
            pats = np.unique(u)
            pf = np.array([r['pf'] for r in runs]); lr = np.array([r['lr'] for r in runs])
            def stat(sel):
                yy = y[sel]
                if len(np.unique(yy)) < 2:
                    return np.nan
                return np.mean([balanced_accuracy_score(yy, pf[r][sel]) - balanced_accuracy_score(yy, lr[r][sel])
                                for r in range(len(runs))])
            point = stat(np.arange(len(y)))
            boots = []
            for _ in range(1000):
                bp = rng.choice(pats, len(pats), replace=True)
                sel = np.concatenate([np.where(u == p_)[0] for p_ in bp])
                boots.append(stat(sel))
            boots = np.array([b for b in boots if np.isfinite(b)])
            if len(boots) < 100 or not np.isfinite(point):
                res.append(dict(site=int(c), test_patients=int(len(pats)), diff=point, lo=np.nan, hi=np.nan))
                continue
            res.append(dict(site=int(c), test_patients=int(len(pats)), diff=point,
                            lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5))))
        df = pd.DataFrame(res)
        df.round(4).to_csv(OUT / f'v7_patient_boot_{key}.csv', index=False)
        S.setdefault(key, {})['patient_boot'] = df.round(4).to_dict('records')
        put(f'V{key}BootPos', int((df.lo > 0).sum()), '{:d}'); put(f'V{key}BootNeg', int((df.hi < 0).sum()), '{:d}')
        put(f'V{key}BootSites', int(df.lo.notna().sum()), '{:d}')
        put(f'V{key}BootSingleClass', int(df.lo.isna().sum()), '{:d}')
    (OUT / 'numbers_v7.tex').write_text('\n'.join(M) + '\n', encoding='utf-8')
    (OUT / 'v7_summary.json').write_text(json.dumps(S, indent=1, default=float))
    print(json.dumps(S, indent=1, default=float)[:8000])


if __name__ == '__main__':
    main()
