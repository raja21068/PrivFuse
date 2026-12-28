"""v8 revision analyses from EXISTING v7 test results (no new runs):
(1) 2x2 attribution: prototypes (local vs PrivFuse-fused) x classifier covariance (Ledoit-Wolf vs isotropic),
    at eps=1 and n_b in {16, 64}, with institution-level mixed-model CIs;
(2) the pre-specified v6 design (pf_lw_prop) versus local LR on all three datasets (primary method in v8).
Writes numbers_v8.tex, table_attribution.tex and v8_attribution.json.
"""
import json
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

T = Path('../04_Outputs/results/v7/test')
OUT = Path('../04_Outputs/results/v7/analysis')
BS = chr(92)
DATA = (('FI', 'fedisic_biomedclip.csv', 'Fed-ISIC2019'), ('CA', 'camelyon.csv', 'Camelyon17-WILDS'),
        ('TC', 'tcga.csv', 'TCGA-CRC-DX'))


def mixed(p, a, b):
    q = p[['center', 'rep', a, b]].copy()
    q['diff'] = q[a] - q[b]
    try:
        fit = smf.mixedlm('diff ~ 1', q, groups=q['center']).fit(reml=True)
        lo, hi = fit.conf_int().loc['Intercept'].tolist()
        return float(fit.params['Intercept']), float(lo), float(hi)
    except Exception:   # singular fit (no between-site variance): t-interval over site means
        from scipy import stats
        s = q.groupby('center')['diff'].mean()
        h = stats.t.ppf(0.975, len(s) - 1) * s.std(ddof=1) / len(s) ** 0.5
        return float(s.mean()), float(s.mean() - h), float(s.mean() + h)


def main():
    M, rows, S = [], [], {}

    def put(k, v, f='{:+.3f}'):
        M.append(f'{BS}newcommand{{{BS}num{k}}}{{{f.format(v)}}}')

    for key, fn, name in DATA:
        d = pd.read_csv(T / fn)
        d['budget_label'] = d.budget_label.astype(str)
        for b, bt in (('64', ''), ('16', 'Sixteen')):
            p = d[(d.eps == 1.0) & (d.budget_label == b)].pivot_table(
                index=['center', 'rep'], columns='method', values='bacc').reset_index()
            site = p.groupby('center').mean(numeric_only=True)
            means = {c: float(site[m].mean()) for c, m in (('loc_lw', 'local_lda_lw'), ('loc_iso', 'local_lda_iso'),
                                                           ('fus_lw', 'pf_lw_prop'), ('fus_iso', 'pf_iso_prop'),
                                                           ('lr', 'local_lr'))}
            eff = {'FusLW': mixed(p, 'pf_lw_prop', 'local_lda_lw'), 'FusIso': mixed(p, 'pf_iso_prop', 'local_lda_iso'),
                   'CovLoc': mixed(p, 'local_lda_iso', 'local_lda_lw'), 'CovFus': mixed(p, 'pf_iso_prop', 'pf_lw_prop'),
                   'SixLR': mixed(p, 'pf_lw_prop', 'local_lr')}
            # Shapley split of the 2x2 (average of the two marginal effects), with mixed-model CIs
            p['shap_fus'] = 0.5 * ((p['pf_lw_prop'] - p['local_lda_lw']) + (p['pf_iso_prop'] - p['local_lda_iso']))
            p['shap_cov'] = 0.5 * ((p['local_lda_iso'] - p['local_lda_lw']) + (p['pf_iso_prop'] - p['pf_lw_prop']))
            p['zero'] = 0.0
            eff['ShapFus'] = mixed(p, 'shap_fus', 'zero')
            eff['ShapCov'] = mixed(p, 'shap_cov', 'zero')
            # exact sign-flip test over sites for pre-specified PrivFuse vs local LR
            import itertools
            import numpy as np
            dv = (site['pf_lw_prop'] - site['local_lr']).values
            if len(dv) <= 16:
                stats = [abs(np.mean(dv * np.array(s))) for s in itertools.product((-1, 1), repeat=len(dv))]
                sf = float(np.mean(np.array(stats) >= abs(dv.mean()) - 1e-12))
            else:
                rng = np.random.default_rng(0)
                stats = [abs(np.mean(dv * rng.choice([-1, 1], len(dv)))) for _ in range(20000)]
                sf = float(np.mean(np.array(stats) >= abs(dv.mean()) - 1e-12))
            put(f'At{key}SixLR{bt}SignP', sf, '{:.3f}')
            npos = int((site['pf_lw_prop'] > site['local_lr']).sum())
            S[f'{key}_{b}'] = dict(means=means, effects=eff, v6_vs_lr_npos=npos, sites=int(len(site)))
            for tag, (est, lo, hi) in eff.items():
                put(f'At{key}{tag}{bt}', est); put(f'At{key}{tag}{bt}Lo', lo); put(f'At{key}{tag}{bt}Hi', hi)
            put(f'At{key}SixLR{bt}N', npos, '{:d}')
            put(f'At{key}Sites{bt}', len(site), '{:d}')
            put(f'At{key}MeanSix{bt}', means['fus_lw'], '{:.3f}')
            put(f'At{key}MeanLR{bt}', means['lr'], '{:.3f}')
            if b == '64':
                rows.append((name, means, eff))
    L = [BS + 'begin{table}[t]', BS + 'centering' + BS + 'scriptsize',
         BS + 'caption{Attribution at $' + BS + 'varepsilon=1$, $n_b=64$: a $2' + BS + 'times2$ factorial of prototypes '
         '(local means vs PrivFuse-fused) and LDA covariance (Ledoit--Wolf vs isotropic), all other components '
         'identical. Columns 2--6: site-mean balanced accuracy. Columns 7--10: mixed-model estimates (random site '
         'intercept) of the fusion effect (fused $-$ local at fixed covariance) and of the covariance effect '
         '(isotropic $-$ LW at fixed prototypes); 95' + BS + '% intervals in the text.}' + BS + 'label{tab:attrib}',
         BS + 'resizebox{' + BS + 'textwidth}{!}{%', BS + 'begin{tabular}{lrrrrrrrrr}', BS + 'toprule',
         ' & loc/LW & loc/iso & fus/LW & fus/iso & local LR & fusion|LW & fusion|iso & cov.|local & cov.|fused'
         + BS + BS, BS + 'midrule']
    for name, m, e in rows:
        L.append(f"{name} & {m['loc_lw']:.3f} & {m['loc_iso']:.3f} & {m['fus_lw']:.3f} & {m['fus_iso']:.3f} & "
                 f"{m['lr']:.3f} & {e['FusLW'][0]:+.3f} & {e['FusIso'][0]:+.3f} & {e['CovLoc'][0]:+.3f} & "
                 f"{e['CovFus'][0]:+.3f}" + BS + BS)
    L += [BS + 'bottomrule', BS + 'end{tabular}}', BS + 'end{table}']
    (OUT / 'table_attribution.tex').write_text('\n'.join(L), encoding='utf-8')
    (OUT / 'numbers_v8.tex').write_text('\n'.join(M) + '\n', encoding='utf-8')
    (OUT / 'v8_attribution.json').write_text(json.dumps(S, indent=1))
    for k, v in S.items():
        print(k, {a: round(b, 3) for a, b in v['means'].items()},
              {a: [round(x, 3) for x in b] for a, b in v['effects'].items()}, 'v6>LR', v['v6_vs_lr_npos'], '/', v['sites'])


if __name__ == '__main__':
    main()
