"""Robust center-level evaluation. All metrics are from observed predictions only."""
from collections import defaultdict
from itertools import product
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score

def metrics_for_head(head, x, y, classes):
    from scipy.special import softmax
    from .method import l2_normalize
    scores=softmax(l2_normalize(x) @ head.T,axis=1)
    pred=np.argmax(scores,axis=1)
    labels=np.arange(classes)
    out={'n':int(len(y)),'accuracy':float(accuracy_score(y,pred)),
         'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
         'macro_f1':float(f1_score(y,pred,labels=labels,average='macro',zero_division=0)),
         'log_loss':float(log_loss(y,scores,labels=labels))}
    present=np.unique(y)
    if len(present)==classes:
        try:
            out['macro_auroc']=float(roc_auc_score(np.eye(classes)[y],scores,average='macro',multi_class='ovr'))
        except ValueError: out['macro_auroc']=None
    else:out['macro_auroc']=None
    return out

def paired_center(rows, method, baseline='local', metric='balanced_accuracy'):
    by_site=defaultdict(dict)
    for row in rows:
        if row['method'] in (method,baseline):
            key=row['site']
            if row['method'] in by_site[key]: raise ValueError('Duplicate site/method')
            by_site[key][row['method']]=row.get(metric)
    if len(by_site)<2:raise ValueError('At least two sites required')
    contrasts={}
    for site,rec in by_site.items():
        if rec.get(method) is None or rec.get(baseline) is None:
            raise ValueError('Missing metric or unmatched site')
        contrasts[site]=float(rec[method]-rec[baseline])
    vals=np.array(list(contrasts.values()))
    all_flips=np.array([np.mean(vals*np.array(signs)) for signs in product((-1,1),repeat=len(vals))]) if len(vals)<=14 else None
    p=None if all_flips is None else float(np.mean(np.abs(all_flips)>=abs(vals.mean())-1e-12))
    return {'method':method,'baseline':baseline,'metric':metric,'n_centers':len(vals),
            'site_differences':contrasts,'center_unweighted_mean_difference':float(np.mean(vals)),
            'center_median_difference':float(np.median(vals)),'exact_sign_flip_p_exploratory':p,
            'caveat':'Only six nonrandom centers; sign-flip requires exchangeable symmetric site effects and is exploratory.'}
