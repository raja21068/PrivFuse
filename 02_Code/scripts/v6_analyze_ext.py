"""Analysis of Deviation-4 extension runs; writes tables, numbers_ext.tex and ext_summary.json."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ORDER = ['16', '32', '64', '128', '256', 'all']
LAB = {'local_lr': 'Local LR', 'local_lda': 'Local LDA', 'anchored_lr_local': 'Anchored LR (local LDA prior)',
       'privfuse_oc': 'PrivFuse (LDA)', 'anchored_lr_privfuse': 'Anchored LR (PrivFuse prior)',
       'dp_global_lda': 'Global DP prototypes', 'dppl_cosine': 'DPPL-style cosine',
       'dpfedavg_global': 'DP-FedAvg (global head)', 'dpfedavg_ft': 'DP-FedAvg + local fine-tuning'}
MAIN = list(LAB)
EXT = Path('../04_Outputs/results/v6/ext/test')
OUT = Path('../04_Outputs/results/v6/analysis')


def esc(s):
    return s.replace('_', '\\_').replace('%', '\\%')


def tex(df, path, caption, label, fmt='{:.3f}', resize=False):
    cols = list(df.columns)
    L = ['\\begin{table}[t]', '\\centering\\scriptsize', f'\\caption{{{caption}}}\\label{{{label}}}',
         '\\resizebox{\\textwidth}{!}{%' if resize else '{%', '\\begin{tabular}{l' + 'r' * len(cols) + '}',
         '\\toprule', ' & '.join([''] + [esc(str(c)) for c in cols]) + '\\\\', '\\midrule']
    for i, row in df.iterrows():
        L.append(' & '.join([esc(str(i))] + [('--' if not np.isfinite(v) else fmt.format(v)) for v in row.astype(float)]) + '\\\\')
    L += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
    Path(path).write_text('\n'.join(L), encoding='utf-8')


def main():
    S, M = {}, []
    put = lambda k, v, f='{:+.3f}': M.append(f'\\newcommand{{\\num{k}}}{{{f.format(v)}}}')
    for enc, fn, ref in (('B', 'main_biomedclip.csv', 'biomedclip_d64.csv'), ('L', 'main_clipl14.csv', 'clipl14_d64.csv')):
        d = pd.read_csv(EXT / fn)
        d['budget_label'] = d.budget_label.astype(str)
        r = pd.read_csv(Path('../04_Outputs/results/v6/final') / ref)
        r['budget_label'] = r.budget_label.astype(str)
        k = ['center', 'rep', 'eps', 'budget_label', 'method']
        mm = d.merge(r, on=k, suffixes=('', '_ref'))
        S[f'{enc}_repro_max_abs_diff'] = float((mm.bacc - mm.bacc_ref).abs().max())
        S[f'{enc}_repro_rows'] = int(len(mm))
        # clinical table at primary setting
        p = d[(d.eps == 1.0) & (d.budget_label == '64')]
        cols = ['bacc', 'macro_f1', 'macro_auroc', 'ece', 'mel_sens', 'mel_spec']
        t = p.groupby(['method', 'center'])[cols].mean().groupby('method').mean().reindex([m for m in MAIN if m in p.method.unique()])
        t.index = [LAB[m] for m in t.index]
        t.columns = ['bAcc', 'macro-F1', 'macro-AUROC', 'ECE', 'MEL sens.', 'MEL spec.']
        t.round(4).to_csv(OUT / f'table_clinical_{enc}.csv')
        if enc == 'B':
            tex(t, OUT / 'table_clinical.tex',
                'Secondary and clinical metrics at the primary setting (BiomedCLIP, $d=64$, $\\varepsilon=1$, $n_b=64$; '
                'center-unweighted means over six centers and 20 repetitions). MEL: melanoma one-vs-rest sensitivity '
                'and specificity of the arg-max prediction. ECE: 15-bin expected calibration error (not defined for the '
                'cosine rule). DP-FedAvg uses 30 rounds at the same per-site $(\\varepsilon,\\delta)$ (zCDP accounting).',
                'tab:clinical')
            for m, lab in (('local_lr', 'LR'), ('privfuse_oc', 'PF'), ('anchored_lr_privfuse', 'APF'),
                           ('anchored_lr_local', 'ALoc'), ('dpfedavg_ft', 'DPFL')):
                for c_, nm in (('bacc', 'Bacc'), ('macro_auroc', 'Auroc'), ('ece', 'Ece'), ('mel_sens', 'Mel')):
                    put(f'Clin{lab}{nm}', float(t.loc[LAB[m], {'bacc': 'bAcc', 'macro_auroc': 'macro-AUROC', 'ece': 'ECE',
                                                                   'mel_sens': 'MEL sens.'}[c_]]), '{:.3f}')
        # grids
        cm = d.groupby(['eps', 'budget_label', 'center', 'method']).bacc.mean().unstack()
        for a_, b_, tag in (('anchored_lr_privfuse', 'anchored_lr_local', 'AnchVsCtrl'),
                            ('anchored_lr_privfuse', 'local_lr', 'AnchVsLR'),
                            ('dpfedavg_ft', 'local_lr', 'DPFLVsLR'),
                            ('anchored_lr_privfuse', 'dpfedavg_ft', 'AnchVsDPFL'),
                            ('privfuse_oc', 'dpfedavg_ft', 'PFVsDPFL')):
            diff = cm[a_] - cm[b_]
            g = diff.groupby(['eps', 'budget_label']).mean().unstack()[ORDER]
            n = (diff > 0).groupby(['eps', 'budget_label']).sum().unstack()[ORDER]
            g.round(4).to_csv(OUT / f'ext_{enc}_{tag}.csv')
            n.to_csv(OUT / f'ext_{enc}_{tag}_npos.csv')
            for e, et in ((1.0, 'One'), (4.0, 'Four'), (float('inf'), 'Inf')):
                for b, bt in (('16', 'Sixteen'), ('64', 'SixtyFour'), ('256', 'TwoFiveSix'), ('all', 'All')):
                    put(f'{enc}{tag}{et}{bt}', float(g.loc[e, b]))
                    put(f'{enc}{tag}{et}{bt}N', int(n.loc[e, b]), '{:d}')
        if enc == 'B':
            G = {}
            for tag in ('AnchVsCtrl', 'AnchVsLR', 'DPFLVsLR', 'AnchVsDPFL'):
                G[tag] = pd.read_csv(OUT / f'ext_B_{tag}.csv', index_col=0)
            rows = []
            for tag, lab in (('AnchVsCtrl', 'Anchored LR: PrivFuse prior $-$ local prior'),
                             ('AnchVsLR', 'Anchored LR (PrivFuse prior) $-$ local LR'),
                             ('DPFLVsLR', 'DP-FedAvg+FT $-$ local LR'),
                             ('AnchVsDPFL', 'Anchored LR (PrivFuse prior) $-$ DP-FedAvg+FT')):
                for e in (1.0, 4.0):
                    rows.append(pd.Series(G[tag].loc[e].values, index=G[tag].columns, name=f'{lab}, $\\varepsilon$={e:g}'))
            tg = pd.DataFrame(rows)[ORDER]
            tg.columns = [f'$n_b$={c}' for c in ORDER]
            L = ['\\begin{table}[t]', '\\centering\\scriptsize',
                 '\\caption{Discriminative extensions (post hoc, Deviation~4): differences in center-mean balanced accuracy '
                 '(BiomedCLIP, $d=64$, official test, 20 repetitions). DP-FedAvg+FT is a privacy-matched 30-round baseline '
                 'followed by local fine-tuning; it needs 30 communication rounds instead of one release.}\\label{tab:ext}',
                 '\\resizebox{\\textwidth}{!}{%', '\\begin{tabular}{l' + 'r' * 6 + '}', '\\toprule',
                 ' & '.join(['Contrast'] + list(tg.columns)) + '\\\\', '\\midrule']
            for i, row in tg.iterrows():
                L.append(i + ' & ' + ' & '.join(f'{v:+.3f}' for v in row) + '\\\\')
            L += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
            (OUT / 'table_ext.tex').write_text('\n'.join(L), encoding='utf-8')
            # mixed model at the primary setting
            pr = d[(d.eps == 1.0) & (d.budget_label == '64')].pivot_table(index=['center', 'rep'], columns='method',
                                                                            values='bacc').reset_index()
            mix = {}
            for a_, b_, tag in (('privfuse_oc', 'local_lda', 'PFvsLDA'), ('privfuse_oc', 'local_lr', 'PFvsLR'),
                                ('anchored_lr_privfuse', 'anchored_lr_local', 'AnchVsCtrl'),
                                ('dpfedavg_ft', 'local_lr', 'DPFLvsLR'), ('privfuse_oc', 'dp_global_lda', 'PFvsGDP')):
                pr['diff'] = pr[a_] - pr[b_]
                fit = smf.mixedlm('diff ~ 1', pr, groups=pr['center']).fit(reml=True)
                est, (lo, hi) = float(fit.params['Intercept']), fit.conf_int().loc['Intercept'].tolist()
                mix[tag] = dict(estimate=est, ci_low=float(lo), ci_high=float(hi),
                                between_center_sd=float(math.sqrt(max(fit.cov_re.iloc[0, 0], 0.0))))
                put(f'Mix{tag}', est); put(f'Mix{tag}Lo', float(lo)); put(f'Mix{tag}Hi', float(hi))
            S['mixed_model_primary'] = mix
            # cost
            sec = d[(d.eps == 1.0)].groupby(['method', 'budget_label']).sec.median().unstack()[ORDER]
            sec.round(4).to_csv(OUT / 'table_cost_seconds.csv')
            S['median_seconds_n64'] = sec['64'].dropna().round(4).to_dict()
            for m, lab in (('privfuse_oc', 'PF'), ('local_lr', 'LR'), ('anchored_lr_privfuse', 'APF'), ('dpfedavg_ft', 'DPFL')):
                put(f'Sec{lab}', 1000 * float(sec.loc[m, '64']), '{:.1f}')
    # communication (bytes, float64)
    d_, K_, T_ = 64, 8, 30
    S['bytes'] = {'privfuse_packet_upload': K_ * (d_ + 1) * 8, 'privfuse_download_peer_bank': 5 * K_ * (d_ + 1) * 8,
                  'dpfedavg_per_site_total': 2 * T_ * K_ * (d_ + 1) * 8}
    put('BytesPacket', S['bytes']['privfuse_packet_upload'] / 1024, '{:.1f}')
    put('BytesDPFL', S['bytes']['dpfedavg_per_site_total'] / 1024, '{:.0f}')
    # sensitivity
    s = pd.read_csv(EXT / 'sens_biomedclip.csv')
    s['budget_label'] = s.budget_label.astype(str)
    st = s.groupby(['eps', 'budget_label', 'method', 'variant', 'center']).bacc.mean().groupby(
        ['method', 'variant', 'eps', 'budget_label']).mean().unstack(['eps', 'budget_label'])
    st = st[[(1.0, '16'), (1.0, '64'), (4.0, '16'), (4.0, '64')]]
    st.columns = [f'$\\varepsilon$={e:g}, $n_b$={b}' for e, b in st.columns]
    st.index = [f'{LAB.get(m, m)}: {v}' for m, v in st.index]
    st.round(4).to_csv(OUT / 'table_sensitivity.csv')
    tex(st, OUT / 'table_sensitivity.tex',
        'Sensitivity analyses (post hoc; BiomedCLIP, $d=64$, official test, 20 repetitions, center-mean balanced '
        'accuracy). Default settings: LW covariance, absent-class prior 0.05, $\\delta=10^{-5}$, five peers, $C=1$. '
        'The isotropic-covariance result was not anticipated; on the development split it helped for '
        '$n_b\\le64$ and hurt for $n_b=256$, so it is reported as a hypothesis, not adopted.', 'tab:sens')
    for (m, v), nm in ((('privfuse_oc', 'cov=iso'), 'PFiso'), (('privfuse_oc', 'cov=lw'), 'PFlw'),
                       (('local_lda', 'cov=iso'), 'LDAiso'), (('local_lr', 'C=innerCV'), 'LRcv'),
                       (('privfuse_oc', 'peers=1'), 'PFpeerOne'), (('privfuse_oc', 'delta=1e-08'), 'PFdeltaEight')):
        put(f'Sens{nm}', float(st.loc[f'{LAB.get(m, m)}: {v}', '$\\varepsilon$=1, $n_b$=64']), '{:.3f}')
        put(f'Sens{nm}Four', float(st.loc[f'{LAB.get(m, m)}: {v}', '$\\varepsilon$=4, $n_b$=16']), '{:.3f}')
    # CSPRNG vs seeded
    q = pd.read_csv(EXT / 'secure_biomedclip.csv'); q['budget_label'] = q.budget_label.astype(str)
    f = pd.read_csv('../04_Outputs/results/v6/final/biomedclip_d64.csv'); f['budget_label'] = f.budget_label.astype(str)
    a = q.groupby(['eps', 'budget_label', 'method', 'center']).bacc.mean().groupby(['eps', 'budget_label', 'method']).mean()
    b = f.groupby(['eps', 'budget_label', 'method', 'center']).bacc.mean().groupby(['eps', 'budget_label', 'method']).mean()
    cmp_ = pd.concat([a.rename('csprng'), b.rename('seeded')], axis=1, join='inner')
    S['csprng_max_abs_diff_privfuse'] = float((cmp_.csprng - cmp_.seeded).xs('privfuse_oc', level='method').abs().max())
    put('CsprngMaxDiff', S['csprng_max_abs_diff_privfuse'], '{:.3f}')
    # second-order check: N/sqrt(V) for usable classes in the final run
    cd = pd.read_csv('../04_Outputs/results/v6/final/biomedclip_d64_classdiag.csv')
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from trustfed_v6.fusion import analytic_gaussian_sigma
    cd = cd[(cd.usable == True) & np.isfinite(cd.eps)]  # noqa: E712
    cd = cd[np.isfinite(cd.eps)]
    sig = {e: analytic_gaussian_sigma(float(e), 1e-5) for e in cd.eps.unique() if np.isfinite(e)}
    cd = cd[cd.eps.isin(list(sig))]
    ratio = cd.n_peer_tilde / np.sqrt(5 * cd.eps.map(sig) ** 2)
    factor = (1 - 3 / ratio) ** -2   # worst-case inflation of v_DP on the |z|<=3 sqrt(V) event
    S['second_order'] = {'median_N_over_sqrtV': float(ratio.median()), 'p10_N_over_sqrtV': float(ratio.quantile(.1)),
                         'frac_factor_below_1.5': float((factor < 1.5).mean()),
                         'median_factor': float(factor.median())}
    put('SecOrdMedRatio', float(ratio.median()), '{:.0f}')
    put('SecOrdPTenRatio', float(ratio.quantile(.1)), '{:.0f}')
    put('SecOrdFracOk', 100 * float((factor < 1.5).mean()), '{:.0f}')
    mia = json.loads((OUT / 'mia_summary.json').read_text())
    for w in mia['worst_case']:
        tag = {0.25: 'Quarter', 0.5: 'Half', 1: 'One', 2: 'Two', 4: 'Four', 8: 'Eight'}[w['eps']]
        put(f'MiaAuc{tag}', w['auc'], '{:.3f}'); put(f'MiaAucTh{tag}', w['auc_theory'], '{:.3f}')
    for w in mia['realistic']:
        tag = 'Inf' if w['eps'] == float('inf') else {0.25: 'Quarter', 1: 'One', 4: 'Four'}[w['eps']]
        put(f'MiaReal{tag}', w['auc_mean'], '{:.3f}'); put(f'MiaRealMax{tag}', w['auc_max'], '{:.3f}')
    (OUT / 'numbers_ext.tex').write_text('\n'.join(M) + '\n', encoding='utf-8')
    (OUT / 'ext_summary.json').write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))


if __name__ == '__main__':
    main()
