"""Institution-level negative-transfer analysis (journal revision; criteria chosen after the test results were
known, hence exploratory). Unit of analysis: the institution. For method m and institution c,
    Delta_c = mean over the 20 runs of [BACC_m,c - BACC_LocalLR,c]   (runs are NOT treated as independent).
Institutions: Fed-ISIC2019 (6), Camelyon17 (5), TCGA-CRC-DX sites with both test classes (10); 21 in total.
Per method and local size: share of institutions harmed (Delta_c < 0), 10th percentile of Delta_c, mean loss given
harm, worst institution, mean Delta. 95% intervals: bootstrap over institutions, stratified by dataset (5,000 draws).
Patients within an institution are not resampled (patient identifiers are not available for Fed-ISIC2019)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('t', HERE.parent / 'kbs_tables_mcc.py')
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
OUT = Path('../04_Outputs/tables')
B = chr(92)
M = Path('../04_Outputs/results/kbs/mcc')
NAMES = {m: n for m, n, _ in T.METHODS}
NAMES.update({'eb_shrink': 'EB-Shrink', 'eb_shrink_oc': 'EB-Shrink+OC'})
# computation order fixes the bootstrap random stream (do not change); DISPLAY sets the table order
SHARE = ['dppl_cosine', 'count_fusion', 'dp_global_lda', 'scalar_eb', 'peer_sim', 'eb_shrink', 'eb_shrink_oc',
         'dpfedavg_ft', 'privfuse_oc']
DISPLAY = ['dppl_cosine', 'count_fusion', 'dp_global_lda', 'dpfedavg_ft', 'scalar_eb', 'peer_sim', 'eb_shrink',
           'eb_shrink_oc', 'privfuse_oc']
PERS = ('scalar_eb', 'peer_sim', 'eb_shrink', 'eb_shrink_oc', 'privfuse_oc')
OURS = ('eb_shrink', 'eb_shrink_oc', 'privfuse_oc')
TAG = {'dppl_cosine': 'DPPL', 'count_fusion': 'Proto', 'dp_global_lda': 'Glob', 'scalar_eb': 'Shrink', 'peer_sim': 'Peer',
       'eb_shrink': 'EB', 'eb_shrink_oc': 'EBOC', 'dpfedavg_ft': 'DPFL', 'privfuse_oc': 'PF'}


def load_all():
    two = T.two_class_sites('../02_Code/features/tcga_biomedclip.npz')
    parts = []
    for key, eb in (('FI', 'eb_fi.csv'), ('CA', 'eb_ca.csv'), ('TC', 'eb_tc.csv')):
        d, _ = T.load(key)
        e = pd.read_csv(M / eb); e['budget_label'] = e.budget_label.astype(str)
        e = e[(e.eps == 1.0)][T.KEY + ['method', 'bacc', 'mcc']]
        d = pd.concat([d, e])
        if key == 'TC':
            d = d[d.center.isin(two)]
        d['dataset'] = key
        parts.append(d)
    return pd.concat(parts)


def summarize(delta):
    harm = delta < 0
    return dict(share=harm.mean() * 100, p10=np.percentile(delta, 10), cond=delta[harm].mean() if harm.any() else 0.0,
                worst=delta.min(), mean=delta.mean())


def main():
    d = load_all()
    rng = np.random.default_rng(2026)
    rows = []
    for b in ('16', '64'):
        s = d[d.budget_label == b]
        inst = s.groupby(['dataset', 'center', 'method']).bacc.mean().unstack('method') * 100
        for m in SHARE:
            delta = (inst[m] - inst['local_lr'])
            est = summarize(delta.values)
            boots = {k: [] for k in est}
            groups = [g.values for _, g in delta.groupby(level='dataset')]
            for _ in range(5000):
                sample = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
                for k, v in summarize(sample).items():
                    boots[k].append(v)
            row = dict(budget=b, method=m, n_inst=len(delta))
            for k, v in est.items():
                row[k] = v
                row[k + '_lo'], row[k + '_hi'] = np.percentile(boots[k], [2.5, 97.5])
            rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(M / 'negtransfer.csv', index=False)
    print(res[['budget', 'method', 'share', 'share_lo', 'share_hi', 'p10', 'cond', 'worst', 'mean', 'mean_lo', 'mean_hi']]
          .round(1).to_string())
    L = [B + 'begin{table*}[t]', B + 'centering',
         B + 'caption{Institution-level negative transfer relative to Local LR ($' + B + 'varepsilon=1$; 21 institutions: '
         'Fed-ISIC2019, Camelyon17 and the TCGA-CRC-DX institutions with both test classes). $' + B + 'Delta_c$ is the '
         'difference in BACC (percentage points) to Local LR at institution $c$, averaged over the 20 runs. Harmed: share of '
         'institutions with $' + B + 'Delta_c<0$; P10: 10th percentile of $' + B + 'Delta_c$; Worst: lowest $' + B + 'Delta_c$. 95' + B + '% intervals from a bootstrap over institutions, stratified '
         'by dataset. Best value in each column in bold; best among the personalized fusion methods (last block) underlined; our estimators shaded. These criteria were defined after the test results were known and are exploratory.}'
         + B + 'label{tab:negtransfer}',
         B + 'footnotesize', B + 'setlength{' + B + 'tabcolsep}{3.5pt}',
         B + 'begin{tabular}{lcccccccc}', B + 'toprule',
         ' & ' + B + 'multicolumn{4}{c}{$n_b=16$} & ' + B + 'multicolumn{4}{c}{$n_b=64$}' + B + B,
         B + 'cmidrule(lr){2-5}' + B + 'cmidrule(lr){6-9}',
         'Methods & Mean $' + B + 'Delta_c$ & Harmed (' + B + '%) & P10 & Worst & Mean $' + B + 'Delta_c$ & Harmed (' + B
         + '%) & P10 & Worst' + B + B, B + 'midrule']
    f = lambda v: f'${v:.1f}$'
    # compare on displayed (rounded) values; harmed share: lower is better, the others: higher is better
    disp = {('mean', 1): 1, ('share', 0): -1, ('p10', 1): 1, ('worst', 1): 1}
    best, bestp = {}, {}
    for b in ('16', '64'):
        q = res[res.budget == b].set_index('method')
        for (k, nd), sign in disp.items():
            v = q[k].round(nd) * sign
            best[(b, k)] = v.max(); bestp[(b, k)] = v.loc[list(PERS)].max()
    def mark(txt, b, k, nd, v, m):
        sign = disp[(k, nd)]
        x = round(v, nd) * sign
        if m in PERS and x == bestp[(b, k)]:
            txt = B + 'underline{' + txt + '}'
        if x == best[(b, k)]:
            txt = B + 'textbf{' + B + 'boldmath ' + txt + '}'
        return txt
    for m in DISPLAY:
        cells = []
        for b in ('16', '64'):
            r = res[(res.budget == b) & (res.method == m)].iloc[0]
            cells += [mark(f(r['mean']), b, 'mean', 1, r['mean'], m) + f" [{f(r['mean_lo'])}, {f(r['mean_hi'])}]",
                      mark(f"{r['share']:.0f}", b, 'share', 0, r['share'], m) + f" [{r['share_lo']:.0f}, {r['share_hi']:.0f}]",
                      mark(f(r['p10']), b, 'p10', 1, r['p10'], m), mark(f(r['worst']), b, 'worst', 1, r['worst'], m)]
        L.append((B + 'rowcolor{oursbg}' + NAMES[m] + ' (ours)' if m in OURS else NAMES[m]) + ' & ' + ' & '.join(cells) + B + B)
        if m in ('dp_global_lda', 'dpfedavg_ft'):
            L.append(B + 'midrule')
    L += [B + 'bottomrule', B + 'end{tabular}', B + 'end{table*}']
    (OUT / 'tab_negtransfer.tex').write_text('\n'.join(L), encoding='utf-8')
    mac = []
    for _, r in res.iterrows():
        bt = {'16': 'Sixteen', '64': 'SixtyFour'}[r['budget']]
        t = TAG[r['method']]
        for k, fmt in (('share', '{:.0f}'), ('share_lo', '{:.0f}'), ('share_hi', '{:.0f}'), ('mean', '{:.1f}'),
                       ('mean_lo', '{:.1f}'), ('mean_hi', '{:.1f}'), ('worst', '{:.1f}'), ('p10', '{:.1f}'),
                       ('cond', '{:.1f}')):
            name = 'NT' + t + bt + k.replace('_lo', 'Lo').replace('_hi', 'Hi').replace('share', 'Harm').replace(
                'mean', 'Mean').replace('worst', 'Worst').replace('p10', 'Pten').replace('cond', 'Cond')
            mac.append(f'{B}newcommand{{{B}k{name}}}{{{fmt.format(r[k])}}}')
    (OUT / 'numbers_negtransfer.tex').write_text('\n'.join(mac) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
