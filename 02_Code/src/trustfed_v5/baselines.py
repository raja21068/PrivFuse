"""Nonprivate FedAvg and FedProx fixed-feature softmax baselines.

Only linear-head model weights are exchanged; NOT privacy matched and NOT DP.
Uses deterministic full-batch steps so low-memory CPU execution is possible.
"""
import numpy as np
from .method import l2_normalize,softmax_loss_grad

def fed_head(sites, classes, *, mode='fedavg', rounds=15, steps=3, lr=.1,
             ridge=.035, prox_mu=.2):
    if mode not in ('fedavg','fedprox') or rounds<1 or steps<1 or lr<=0:raise ValueError('Bad baseline parameters')
    names=sorted(sites)
    dims={sites[s]['train'].x.shape[1] for s in names}
    if len(dims)!=1:raise ValueError('Dim mismatch')
    d=next(iter(dims));global_w=np.zeros((classes,d),dtype=float)
    train={s:(l2_normalize(sites[s]['train'].x),sites[s]['train'].y) for s in names}
    for _ in range(rounds):
        weights=[]
        for s in names:
            x,y=train[s];local=global_w.copy()
            for _ in range(steps):
                _,grad=softmax_loss_grad(local,x,y,ridge)
                if mode=='fedprox':grad+=prox_mu*(local-global_w)
                local-=lr*grad
            weights.append((len(y),local))
        global_w=sum(n*w for n,w in weights)/sum(n for n,_ in weights)
    return global_w
