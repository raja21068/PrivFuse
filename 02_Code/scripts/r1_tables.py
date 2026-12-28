"""Revised main tables and macros (R1). Run from 02_Code/ after r1_loo_report.py.
Sources: results/kbs/mcc (stored main runs), results/r1/{main,loo_main,...}.csv, results/r1/{paired,loo_paired,claims}.csv, results/v7/test, results/v11.
Writes generated/{tab_summary,tab_paired,tab_stadmain,tab_config}.tex, generated/numbers_r1.tex and results/r1/{table_main,table_paired}.csv."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve()


def mod(n):
    s = importlib.util.spec_from_file_location(n, HERE.parent / f'{n}.py'); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


L, N = mod('r1_loo_report'), mod('kbs_negtransfer')
O, OUT, B = L.O, Path('../04_Outputs/tables'), chr(92)
KEEP = ['ds', 'center', 'rep', 'budget_label', 'method', 'bacc', 'mcc']
old = N.load_all(); old['ds'] = old.dataset.str.lower()
old = old[old.method.isin(['scalar_eb', 'peer_sim', 'dpfedavg_ft'])]; old['budget_label'] = old.budget_label.astype(int)
D = pd.concat([L.load('main_eps1', k) for k in ('fi', 'ca', 'tc', 'st')] + [old[KEEP]])[KEEP]
v11 = pd.read_csv('../04_Outputs/results/v11/v6.csv'); v7 = [f for f in Path('../04_Outputs/results/v11').glob('*.csv')]
for f in v7:   # peer weighting, scalar shrinkage and DP-FedAvg on TCGA-STAD
    q = pd.read_csv(f)
    if {'eps', 'bacc', 'method', 'center'} <= set(q):
        q = q[(q.eps == 1.0) & q.method.isin(['scalar_eb', 'peer_sim', 'dpfedavg_ft']) & q.budget_label.astype(str).isin(['16', '64']) & q.center.isin(L.TWO['st'])]
        have = set(D[D.ds == 'st'].method); q = q[~q.method.isin(have)]
        if len(q):
            q = q.assign(ds='st', budget_label=q.budget_label.astype(int), mcc=q['mcc'] if 'mcc' in q else np.nan); D = pd.concat([D, q[KEEP]])
D = D.reset_index(drop=True)
assert not D.duplicated(['ds', 'center', 'rep', 'budget_label', 'method']).any()
ROWS = [('local_lr', 'Local LR'), ('local_lda', 'Local LDA'), None,
        ('dppl_loo', 'DPPL'), ('glda_loo', 'Global-DP'), ('dpgh_loo', 'DP Gaussian head'), ('dpfedpft_loo', 'DP-FedPFT'), ('count_fusion', 'FedProto-style'), None,
        ('dppl_all', 'DPPL'), ('glda_all', 'Global-DP'), ('dpgh_all', 'DP Gaussian head'), ('dpfedpft', 'DP-FedPFT'), None,
        ('dpfedavg_ft', 'DP-FedAvg+FT'), ('scalar_eb', 'Scalar-Shrink'), ('peer_sim', 'FedFomo-style'), ('eb_shrink', 'EB-Shrink (ours)'), ('eb_shrink_oc', 'EB-Shrink+OC (ours)'), ('privfuse_oc', 'PrivFuse (ours)')]
HEAD = ['No sharing', 'Private pooling, peer packets only', "Private pooling, all packets including the target's own", 'Personalized methods, peers and local samples']
METH = [r[0] for r in ROWS if r]; OURS = {'eb_shrink', 'eb_shrink_oc', 'privfuse_oc'}; FAIR = [m for m in METH if not m.endswith('_all') and m != 'dpfedpft']
site = D.groupby(['ds', 'budget_label', 'method', 'center'])[['bacc', 'mcc']].mean()
run = D.groupby(['ds', 'budget_label', 'method', 'rep']).bacc.mean().groupby(['ds', 'budget_label', 'method']).std() * 100
mean = site.groupby(['ds', 'budget_label', 'method']).mean(); mean['bacc'] *= 100
mean['sd'] = run; mean.to_csv(O / 'table_main.csv')
cols = [(k, b) for k in ('fi', 'ca', 'tc') for b in (16, 64)]
nz = lambda v, n=1: f'{round(v, n) + 0.0:.{n}f}'   # no negative zero
f = lambda v, n=1: f'${nz(v, n)}$'
civ = lambda c: f'{f(c[0])} [{f(c[1])}, {f(c[2])}]'


def body(cell, ncol, bold):
    out, h = [f'{B}multicolumn{{{ncol}}}{{l}}{{{B}emph{{{HEAD[0]}}}}}{B}{B}'], 0
    for r in ROWS:
        if r is None:
            h += 1; out += [B + 'midrule', f'{B}multicolumn{{{ncol}}}{{l}}{{{B}emph{{{HEAD[h]}}}}}{B}{B}']; continue
        m, n = r
        out.append((B + 'rowcolor{oursbg}' if m in OURS else '') + n + ' & ' + ' & '.join(cell(m)) + B + B)
    return out


def table(name, caption, label, spec, head, rows, size='footnotesize', sep='3pt'):
    t = [B + 'begin{table*}[t]', B + 'centering', f'{B}caption{{{caption}}}{B}label{{{label}}}', B + size, f'{B}setlength{{{B}tabcolsep}}{{{sep}}}',
         f'{B}resizebox{{{B}ifdim{B}width>{B}textwidth{B}textwidth{B}else{B}width{B}fi}}{{!}}{{%', f'{B}begin{{tabular}}{{{spec}}}', B + 'toprule', *head, B + 'midrule', *rows, B + 'bottomrule', B + 'end{tabular}}', B + 'end{table*}']
    (OUT / name).write_text('\n'.join(t) + '\n', encoding='utf-8')


# Table: main results
best = {c: round(max(mean.loc[(*c, m), 'bacc'] for m in FAIR), 2) for c in cols}
def cell(m):
    o = []
    for c in cols:
        r = mean.loc[(*c, m)]; v = f'{r.bacc:.2f}'
        if m in FAIR and round(r.bacc, 2) == best[c]:
            v = f'{B}textbf{{{v}}}'
        o.append(f'{v} ({r.sd:.2f}) [{r.mcc:.2f}]')
    return o
hd = [' & ' + ' & '.join(f'{B}multicolumn{{2}}{{c}}{{{t}}}' for t in ('Fed-ISIC2019 (6 sites)', 'Camelyon17 (5 sites)', 'TCGA-CRC-DX (10 sites)')) + B + B,
      ''.join(f'{B}cmidrule(lr){{{a}-{a + 1}}}' for a in (2, 4, 6)), 'Method & ' + ' & '.join(['$n_b=16$', '$n_b=64$'] * 3) + B + B]
table('tab_summary.tex', f'Classification performance ({B}(\\varepsilon=1{B}), {B}(\\delta=10^{{-5}}{B})): BACC in {B}% with its standard deviation over 20 runs in parentheses and MCC in brackets, averaged over institutions. '
      "Methods in the first, second and fourth blocks use the same information: the peers and, except for DPPL, the DP Gaussian head and DP-FedPFT, the $n_b$ local samples. Methods in the third block also use a contribution computed from the target institution's full training set. "
      'The best BACC among methods with the same information is in bold; our estimators are shaded. TCGA-CRC-DX: the 10 institutions whose test set contains both classes.', 'tab:summary', 'lcccccc', hd, body(cell, 7, None))

# Table: paired gains
def paired(ds, m, ref, b):
    i = site.bacc.unstack('method').loc[[(k, b) for k in ds]] if False else pd.concat({k: site.bacc.loc[(k, b)].unstack('method') for k in ds}) * 100
    return i[m] - i[ref]
DEV = ('fi', 'ca', 'tc'); PR = []
for s, ds in (('dev', DEV), ('st', ('st',))):
    for b in (16, 64):
        for m in METH:
            for ref in ('local_lda', 'local_lr'):
                if m == ref or m not in set(D[D.ds == ds[0]].method):
                    continue
                x = paired(ds, m, ref, b); c = L.ci(x)
                PR.append(dict(set=s, n_b=b, method=m, ref=ref, mean=c[0], lo=c[1], hi=c[2], pos=c[3], n=c[4], harmed=100 * (x < 0).mean(), p10=np.percentile(x, 10), worst=x.min()))
PR = pd.DataFrame(PR); PR.to_csv(O / 'table_paired.csv', index=False)
P = PR.set_index(['set', 'n_b', 'method', 'ref'])
def pcell(m):
    o = []
    for b in (16, 64):
        for ref in ('local_lda', 'local_lr'):
            if m == ref:
                o.append('--')
            else:
                r = P.loc[('dev', b, m, ref)]; o.append(civ((r['mean'], r.lo, r.hi)))
        if m == 'local_lr':
            o += ['--', '--']
        else:
            r = P.loc[('dev', b, m, 'local_lr')]; o += [f'{r.harmed:.0f}', f(r.worst)]
    return o
hd = [f' & {B}multicolumn{{4}}{{c}}{{$n_b=16$}} & {B}multicolumn{{4}}{{c}}{{$n_b=64$}}{B}{B}', f'{B}cmidrule(lr){{2-5}}{B}cmidrule(lr){{6-9}}',
      'Method' + (' & Gain over Local LDA & Gain over Local LR & Harmed (' + B + '%) & Worst') * 2 + B + B]
table('tab_paired.tex', f'Paired gains over local learning at the 21 development institutions ($\\varepsilon=1$). Gain: mean paired difference in BACC (points), averaged over 20 runs per institution, with a 95{B}% bootstrap interval over institutions, stratified by dataset. '
      'Local LDA uses the same classifier and covariance estimate as the fusion methods, so the gain over it measures the effect of sharing. Harmed: share of institutions with lower BACC than Local LR; Worst: lowest institution-level difference to Local LR. Exploratory; no correction for multiple comparisons.',
      'tab:negtransfer', 'lcccccccc', hd, body(pcell, 9, None))

# Table: STAD
def scell(m):
    if ('st', 16, m) not in mean.index:
        return ['--'] * 8
    o = []
    for b in (16, 64):
        r = mean.loc[('st', b, m)]
        o += [f'{r.bacc:.2f} ({r.sd:.2f})', '--' if np.isnan(r.mcc) else f'{r.mcc:.2f}']
        o.append('--' if m == 'local_lda' else civ(tuple(P.loc[('st', b, m, 'local_lda')][['mean', 'lo', 'hi']])))
        o.append('--' if m == 'local_lr' else str(int(round(P.loc[('st', b, m, 'local_lr')].harmed / 20))))
    return o
hd = [f' & {B}multicolumn{{4}}{{c}}{{$n_b=16$}} & {B}multicolumn{{4}}{{c}}{{$n_b=64$}}{B}{B}', f'{B}cmidrule(lr){{2-5}}{B}cmidrule(lr){{6-9}}',
      'Method' + ' & BACC & MCC & Gain over Local LDA & Harmed' * 2 + B + B]
table('tab_stadmain.tex', f'External cohort TCGA-STAD ($\\varepsilon=1$), at the five institutions whose test set contains both classes: BACC in {B}% (standard deviation over 20 runs), MCC, paired gain in BACC over Local LDA (points) with its 95{B}% bootstrap interval over institutions, and number of institutions with lower BACC than Local LR. '
      'The hypotheses H1--H4 were tested with the frozen plan; the DP Gaussian head, DP-FedPFT, the peer-only versions and the comparison with Local LDA were added during revision.', 'tab:stad', 'lcccccccc', hd, body(scell, 9, None))

# Table: configurations
PA = pd.concat([pd.read_csv(O / 'paired.csv'), pd.read_csv(O / 'loo_paired.csv')]).drop_duplicates(['conf', 'ds', 'n_b', 'a', 'b']).set_index(['conf', 'ds', 'n_b', 'a', 'b'])
CC = [('dev', 16, 'eb_shrink_oc', 'local_lda'), ('dev', 64, 'eb_shrink_oc', 'local_lda'), ('dev', 16, 'privfuse_oc', 'eb_shrink_oc'), ('dev', 64, 'privfuse_oc', 'eb_shrink_oc'),
      ('fi', 64, 'glda_loo', 'local_lda'), ('ca', 64, 'glda_loo', 'local_lda'), ('fi', 64, 'eb_shrink_oc', 'dpgh_loo'), ('tc', 64, 'eb_shrink_oc', 'dpgh_loo')]
NM = {'main_eps1': 'BiomedCLIP, $d=64$ (main)', 'd16': 'BiomedCLIP, $d=16$', 'd32': 'BiomedCLIP, $d=32$', 'd128': 'BiomedCLIP, $d=128$', 'clip': 'CLIP ViT-L/14, $d=64$'}
rows = []
for i, c in enumerate(L.CONF):
    v = []
    for k in CC:
        r = PA.loc[(c, *k)]; v.append(f(r['mean']) + ('$^{*}$' if r.lo > 0 or r.hi < 0 else ''))
    rows.append(NM.get(c, f'Projection seed {i + 1}') + ' & ' + ' & '.join(v) + B + B)
rows = [rows[0]] + [B + 'midrule'] + rows[1:6] + [B + 'midrule'] + rows[6:9] + [B + 'midrule', rows[9]]
hd = [f' & {B}multicolumn{{2}}{{c}}{{EB-Shrink+OC $-$ Local LDA}} & {B}multicolumn{{2}}{{c}}{{PrivFuse $-$ EB-Shrink+OC}} & {B}multicolumn{{2}}{{c}}{{Global-DP $-$ Local LDA}} & {B}multicolumn{{2}}{{c}}{{EB-Shrink+OC $-$ DP Gaussian head}}{B}{B}',
      ''.join(f'{B}cmidrule(lr){{{a}-{a + 1}}}' for a in (2, 4, 6, 8)),
      ' & ' + ' & '.join(f'{B}multicolumn{{2}}{{c}}{{{t}}}' for t in ('21 institutions', '21 institutions', '$n_b=64$', '$n_b=64$')) + B + B,
      'Configuration & $n_b=16$ & $n_b=64$ & $n_b=16$ & $n_b=64$ & Fed-ISIC2019 & Camelyon17 & Fed-ISIC2019 & TCGA-CRC-DX' + B + B]
table('tab_config.tex', f'Stability of the main comparisons over projection seeds, feature dimensions and encoders ($\\varepsilon=1$). Entries are mean paired differences in BACC (points) over institutions; an asterisk marks a 95{B}% bootstrap interval over institutions that excludes zero. Global-DP and the DP Gaussian head use peer packets only.',
      'tab:config', 'lcccccccc', hd, rows)

# Macros
mac = {}
W = {16: 'Sixteen', 64: 'SixtyFour'}
T = {'local_lr': 'LR', 'local_lda': 'LDA', 'dppl_loo': 'DPPLp', 'glda_loo': 'GDp', 'dpgh_loo': 'GHp', 'dpfedpft_loo': 'PFTp', 'count_fusion': 'Proto', 'dppl_all': 'DPPL', 'glda_all': 'GD',
     'dpgh_all': 'GH', 'dpfedpft': 'PFT', 'dpfedavg_ft': 'FedAvg', 'scalar_eb': 'Scalar', 'peer_sim': 'Peer', 'eb_shrink': 'EB', 'eb_shrink_oc': 'EBOC', 'privfuse_oc': 'PF', 'eb_maha_oc': 'Maha',
     'dppl_cosine': 'DPPL', 'dp_global_lda': 'GD', 'dpgh_g0.5': 'GH', 'vpp_dppl': 'VPP', 'vppfree_dppl': 'VPPfree'}
DS = {'fi': 'FI', 'ca': 'CA', 'tc': 'TC', 'st': 'ST', 'dev': 'Dev'}
def trip(k, r):
    mac[k] = nz(r['mean']); mac[k + 'Lo'] = nz(r.lo); mac[k + 'Hi'] = nz(r.hi); mac[k + 'Pos'] = str(int(r.pos)); mac[k + 'N'] = str(int(r.n))
for (k, b, m), r in mean.iterrows():
    if m in T:
        mac[f'M{DS[k]}{T[m]}{W[b]}'] = f'{r.bacc:.1f}'
for (s, b, m, ref), r in P.iterrows():
    k = f'G{DS[s]}{T[m]}v{T[ref]}{W[b]}'; trip(k, r); mac[k + 'Harm'] = f'{r.harmed:.0f}'; mac[k + 'Worst'] = f'{r.worst:.1f}'
for (c, s, b, x, y), r in PA.iterrows():
    if c in ('main_eps1', 'main_eps4') and x in T and y in T and x != y:
        trip(f"D{'Four' if c.endswith('4') else ''}{DS[s]}{T[x]}v{T[y]}{W[b]}", r)
C10 = [c for c in L.CONF]
for i, k in enumerate(CC):
    v = [PA.loc[(c, *k)] for c in C10]; t = ['EBLDAs', 'EBLDAl', 'PFEBs', 'PFEBl', 'GDFI', 'GDCA', 'GHFI', 'GHTC'][i]
    mac[f'C{t}Min'] = nz(min(x['mean'] for x in v)); mac[f'C{t}Max'] = nz(max(x['mean'] for x in v))
    mac[f'C{t}Pos'] = str(sum(x['mean'] > 0 for x in v)); mac[f'C{t}Neg'] = str(sum(x['mean'] < 0 for x in v)); mac[f'C{t}Sig'] = str(sum(x.lo > 0 or x.hi < 0 for x in v))
allp = [PA.loc[(c, 'dev', b, 'privfuse_oc', 'eb_shrink_oc')] for c in C10 for b in (16, 64)]
mac['CPFEBHiMax'] = f'{max(x.hi for x in allp):.1f}'; mac['CN'] = str(len(C10))
mah = [PA.loc[(c, 'dev', b, 'eb_maha_oc', 'eb_shrink_oc')] for c in C10 for b in (16, 64)]
mac['CMahaMin'] = f"{min(x['mean'] for x in mah):.1f}"; mac['CMahaMax'] = f"{max(x['mean'] for x in mah):.1f}"
m64 = mah[1::2]; mac['CMahaSig'] = str(sum(x.lo > 0 for x in m64)); mac['CMahaHiMax'] = f'{max(x.hi for x in mah):.1f}'
for k, t in (('fi', 'FI'), ('ca', 'CA'), ('tc', 'TC'), ('st', 'ST')):
    for b in (16, 64):
        i = mean.loc[(k, b)].bacc; g = max(i[m] for m in FAIR); mac[f'Gap{t}EBOC{W[b]}'] = f'{g - i["eb_shrink_oc"]:.1f}'
# full grid against Local LDA and Local LR; EB-Shrink+OC against PrivFuse on the stored privacy grid
R = Path('../04_Outputs/results'); tot = {'LDA': [0, 0, 0], 'LR': [0, 0, 0]}
for key, fn, eb in (('fi', 'fedisic_biomedclip.csv', 'eb_fi.csv'), ('ca', 'camelyon.csv', 'eb_ca.csv'), ('tc', 'tcga.csv', 'eb_tc.csv')):
    d = pd.read_csv(R / 'v7/test' / fn); e = pd.read_csv(R / 'kbs/mcc' / eb)
    if key == 'tc':
        d, e = d[d.center.isin(L.TWO['tc'])], e[e.center.isin(L.TWO['tc'])]
    d['budget_label'] = d.budget_label.astype(str); e['budget_label'] = e.budget_label.astype(str)
    g = d.groupby(['eps', 'budget_label', 'method', 'center']).bacc.mean().groupby(['eps', 'budget_label', 'method']).mean().unstack() * 100
    h = e[e.method == 'eb_shrink_oc'].groupby(['eps', 'budget_label', 'center']).bacc.mean().groupby(['eps', 'budget_label']).mean() * 100
    q = (g['pf_lw_prop'].reindex(h.index) - h); mac.setdefault('_pe', []).extend(q.values)
    for ref, t in (('local_lda', 'LDA'), ('local_lr', 'LR')):
        x = g['pf_lw_prop'] - g[ref.replace('lda', 'lda_lw')]; w = [int((x > .05).sum()), int((x.abs() <= .05).sum()), int((x < -.05).sum())]
        tot[t] = [a + z for a, z in zip(tot[t], w)]
    q = (h - g['local_lda_lw'].reindex(h.index)); mac.setdefault('_el', []).extend(q.values)
for t, w in tot.items():
    mac[f'Grid{t}Win'], mac[f'Grid{t}Tie'], mac[f'Grid{t}Loss'] = map(str, w); mac['GridCells'] = str(sum(w))
pe, el = np.array(mac.pop('_pe')), np.array(mac.pop('_el'))
mac['GridPEMax'] = f'{np.abs(pe).max():.1f}'; mac['GridPEMean'] = f'{pe.mean():.1f}'; mac['GridPEN'] = str(len(pe)); mac['GridELWin'] = str(int((el > .05).sum()))
(OUT / 'numbers_r1.tex').write_text('\n'.join(f'{B}newcommand{{{B}r{k}}}{{{B}ensuremath{{{v}}}}}' for k, v in mac.items()) + '\n', encoding='utf-8')
if __name__ == '__main__':
    print(len(mac), 'macros'); print({k: v for k, v in mac.items() if k[:2] in ('Gr', 'Ga') and len(k) < 20 or k[0] == 'C'})
    print(sorted(set(METH) - set(D[D.ds == 'st'].method)), 'missing on STAD')
