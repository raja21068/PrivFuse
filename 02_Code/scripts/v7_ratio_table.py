"""Table of the exact truncated-ratio risk (Lemma ratio) vs the delta-method value."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from trustfed_v6.theory import truncated_ratio_moments  # noqa: E402

BS = '\\'


def main(out='../04_Outputs/results/v7/analysis/table_ratio.tex', d=64, m2=0.85):
    rows = []
    for r in (4, 6, 10, 20, 50, 100):
        V = 1.0
        res = truncated_ratio_moments(r * math.sqrt(V), V, d, m2, 3 * math.sqrt(V))
        rows.append((r, res['prob_pass'], res['mse'] / res['mse_delta'], res['bias_coef']))
    L = [BS + 'begin{table}[t]', BS + 'centering' + BS + 'scriptsize',
         BS + 'caption{Exact conditional risk of the truncated ratio estimator (Lemma~' + BS + 'ref{lem:ratio}; $d=64$, '
         '$' + BS + '|m' + BS + '|^2=0.85$, threshold $' + BS + 'tau=3' + BS + 'sqrt V$) relative to the delta-method value '
         '$V(d+' + BS + '|m' + BS + '|^2)/N^2$, the probability of passing the threshold, and the selection-bias coefficient '
         'multiplying $m$.}' + BS + 'label{tab:ratio}',
         BS + 'begin{tabular}{rrrr}', BS + 'toprule',
         '$N/' + BS + 'sqrt V$ & pass probability & exact / delta-method risk & bias coefficient' + BS + BS, BS + 'midrule']
    for r, p, q, b in rows:
        L.append(f'{r} & {p:.3f} & {q:.3f} & {b:+.4f}' + BS + BS)
    L += [BS + 'bottomrule', BS + 'end{tabular}', BS + 'end{table}']
    Path(out).write_text('\n'.join(L), encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
