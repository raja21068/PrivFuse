"""Manuscript table and macros for the V11 external validation (reads results/v11/analysis/v11_results.json only)."""
import json
from pathlib import Path

r = json.loads(Path('../04_Outputs/results/v11/analysis/v11_results.json').read_text())
OUT = Path('../04_Outputs/tables')
B = chr(92)
NAMES = [('local_lr', 'Local LR'), ('local_lda', 'Local LDA'), ('dppl_cosine', 'DPPL'), ('count_fusion', 'FedProto-DP'),
         ('dp_global_lda', 'Global-DP'), ('scalar_eb', 'Scalar-Shrink'), ('peer_sim', 'Peer-Weight'),
         ('dpfedavg_ft', 'DP-FedAvg+FT'), ('eb_shrink', 'EB-Shrink (ours)'), ('eb_shrink_oc', 'EB-Shrink+OC (ours)'),
         ('privfuse_oc', 'PrivFuse (ours)')]
t = r['table']
L = [B + 'begin{table*}[t]', B + 'centering',
     B + 'caption{External validation on the untouched TCGA-STAD cohort (gastric cancer, MSIMUT vs MSS; $' + B
     + 'varepsilon=1$), analysed with a plan frozen before any tile was read. BACC (' + B + '%) and MCC on the '
     + str(r['n_two_class_sites']) + ' institutions whose test set contains both classes (primary endpoint; standard '
     'deviation over 20 runs in parentheses), BACC over all ' + str(r['n_sites']) + ' institutions, and the share of the '
     + str(r['n_two_class_sites']) + ' institutions harmed relative to Local LR. The best result in each column is in bold.}'
     + B + 'label{tab:stad}',
     B + 'footnotesize', B + 'setlength{' + B + 'tabcolsep}{4pt}',
     B + 'begin{tabular}{lcccccccc}', B + 'toprule',
     ' & ' + B + 'multicolumn{4}{c}{$n_b=16$} & ' + B + 'multicolumn{4}{c}{$n_b=64$}' + B + B,
     B + 'cmidrule(lr){2-5}' + B + 'cmidrule(lr){6-9}',
     'Methods & BACC & MCC & BACC (all) & Harmed & BACC & MCC & BACC (all) & Harmed' + B + B, B + 'midrule']
best = {}
for b in ('16', '64'):
    best[(b, 'b')] = max(t[f'primary_{b}_bacc'][m] for m, _ in NAMES)
    best[(b, 'm')] = max(t[f'primary_{b}_mcc'][m] for m, _ in NAMES)
    best[(b, 'a')] = max(t[f'all_sites_{b}_bacc'][m] for m, _ in NAMES)
bold = lambda s, flag: B + 'textbf{' + s + '}' if flag else s
for m, name in NAMES:
    cells = []
    for b in ('16', '64'):
        vb, sd = t[f'primary_{b}_bacc'][m], t[f'primary_{b}_bacc_sd'][m]
        vm, va = t[f'primary_{b}_mcc'][m], t[f'all_sites_{b}_bacc'][m]
        cells += [bold(f'{vb:.2f} ({sd:.2f})', abs(vb - best[(b, 'b')]) < 1e-9), bold(f'{vm:.2f}', abs(vm - best[(b, 'm')]) < 1e-9),
                  bold(f'{va:.2f}', abs(va - best[(b, 'a')]) < 1e-9),
                  '--' if m in ('local_lr', 'local_lda') else f"{t[f'negtransfer_{b}'][m]['harmed']:.0f}" + B + '%']
    L.append((B + 'rowcolor{oursbg}' if m in ('eb_shrink', 'eb_shrink_oc', 'privfuse_oc') else '') + name + ' & ' + ' & '.join(cells) + B + B)
L += [B + 'bottomrule', B + 'end{tabular}', B + 'end{table*}']
(OUT / 'tab_stad.tex').write_text('\n'.join(L), encoding='utf-8')

mac = []
put = lambda k, v, f: mac.append(f'{B}newcommand{{{B}k{k}}}{{{f.format(v)}}}')
put('SSites', r['n_sites'], '{:d}'); put('STwo', r['n_two_class_sites'], '{:d}')
H = r['hypotheses']
for h, tag in (('H1', 'HOne'), ('H2', 'HTwo')):
    put(f'S{tag}Mean', H[h]['mean'], '{:.2f}'); put(f'S{tag}Lo', H[h]['ci'][0], '{:.2f}'); put(f'S{tag}Hi', H[h]['ci'][1], '{:.2f}')
    put(f'S{tag}P', H[h]['p'], '{:.3f}'); put(f'S{tag}PH', H[h]['p_holm'], '{:.3f}'); put(f'S{tag}Pos', H[h]['n_pos'], '{:d}')
for h, tag in (('H3_16', 'HThreeSixteen'), ('H3_64', 'HThreeSixtyFour'), ('H4_16', 'HFourSixteen'), ('H4_64', 'HFourSixtyFour')):
    put(f'S{tag}Mean', H[h]['mean'], '{:.2f}'); put(f'S{tag}Lo', H[h]['ci'][0], '{:.2f}'); put(f'S{tag}Hi', H[h]['ci'][1], '{:.2f}')
for b, bt in (('16', 'Sixteen'), ('64', 'SixtyFour')):
    for m, tag in (('privfuse_oc', 'PF'), ('local_lr', 'LR'), ('dppl_cosine', 'DPPL'), ('eb_shrink_oc', 'EBOC'), ('eb_shrink', 'EB')):
        put(f'S{tag}{bt}', t[f'primary_{b}_bacc'][m], '{:.2f}')
    pl = r['patient_level'][b]
    put(f'SPat{bt}PFLR', pl['pf_minus_lr']['mean'], '{:.1f}')
    put(f'SPat{bt}Lo', pl['pf_minus_lr']['ci'][0], '{:.1f}'); put(f'SPat{bt}Hi', pl['pf_minus_lr']['ci'][1], '{:.1f}')
    put(f'SPatDPPL{bt}', pl['bacc']['dppl_cosine'], '{:.1f}')
put('SPatMedian', r['patient_level']['16']['n_patients_per_site_median'], '{:.0f}')
nc = r['nc_effect']
put('SNCQuarter', nc['64_0.25'][0], '{:.2f}'); put('SNCQuarterSE', nc['64_0.25'][1], '{:.2f}')
put('SNCOne', nc['64_1.0'][0], '{:.2f}'); put('SNCOneSE', nc['64_1.0'][1], '{:.2f}')
(OUT / 'numbers_stad.tex').write_text('\n'.join(mac) + '\n', encoding='utf-8')
print('\n'.join(mac))
