"""Create a manuscript-ready TABLE from actual JSON outputs, never fake values.

Summary displays only metrics for methods that were actually evaluated. Results
are LOCAL by default and must not be published without privacy-governance review.
"""
import argparse,json,csv
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--out-csv',required=True)
    p.add_argument('--out-tex',required=True);a=p.parse_args()
    result=json.loads(Path(a.input).read_text());rows=result['metrics'];groups={}
    for row in rows:
        groups.setdefault(row['method'],[]).append(row)
    fields=['method','centers','accuracy_mean_center','balanced_accuracy_mean_center','macro_f1_mean_center','log_loss_mean_center']
    vals=[]
    for mode,subset in sorted(groups.items()):
        rec={'method':mode,'centers':len(subset)}
        for name in ['accuracy','balanced_accuracy','macro_f1','log_loss']:
            rec[name+'_mean_center']=float(np.mean([r[name] for r in subset]))
        vals.append(rec)
    out=Path(a.out_csv);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() or Path(a.out_tex).exists():raise FileExistsError('Refuse to overwrite reporting outputs')
    with out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(vals)
    esc=lambda s:s.replace('_',r'\_')
    latex=['\\begin{tabular}{lrrrr}','\\toprule','Method & Centers & Accuracy & Balanced accuracy & Macro F1 \\\\','\\midrule']
    for v in vals:
        latex.append(f"{esc(v['method'])} & {v['centers']} & {v['accuracy_mean_center']:.3f} & {v['balanced_accuracy_mean_center']:.3f} & {v['macro_f1_mean_center']:.3f} \\\\")
    latex+=['\\bottomrule','\\end{tabular}']
    Path(a.out_tex).write_text('\n'.join(latex))
    print('Wrote',a.out_csv,'and',a.out_tex,'from',a.input)
if __name__=='__main__':main()
