"""Noise-calibrated, locally budgeted transfer for fixed-feature multiclass heads.

All methods are research hypotheses. Formal bounds require:
 * independent Gaussian class sum/count packet noise with public variance
 * clipped empirical class centroids in the unit Euclidean ball
 * candidate features inside the unit ball
 * privacy packet's radius bound holds for all included classes
 * local smoothness for regularized softmax classification
 * a fixed one-step parameter update; no unauthorized information releases

The deterministic training-loss guard is NOT a generalization guarantee.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize


def l2_normalize(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] == 0 or not np.isfinite(x).all():
        raise ValueError('Expected nonempty finite 2D matrix')
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def softmax_loss_grad(w, x, y, ridge=0.0):
    """Mean multinomial log loss and full-batch gradient in W[K,D] form."""
    w = np.asarray(w, float)
    x = np.asarray(x, float)
    y = np.asarray(y, int)
    if x.ndim != 2 or w.ndim != 2 or w.shape[1] != x.shape[1] or len(y) != len(x) or len(y) < 1:
        raise ValueError('Incompatible arrays')
    if np.min(y) < 0 or np.max(y) >= w.shape[0]:
        raise ValueError('Labels outside class vocabulary')
    logits = x @ w.T
    logdenom = logsumexp(logits, axis=1)
    exp_shift = np.exp(logits - logdenom[:, None])
    exp_shift[np.arange(len(y)), y] -= 1.0
    loss = float(np.mean(logdenom-logits[np.arange(len(y)), y]) + (ridge/2.0)*np.sum(w*w))
    grad = exp_shift.T @ x / len(x) + ridge*w
    return loss, grad


def fit_local(x, y, classes, ridge=0.035, maxiter=180):
    x=l2_normalize(x)
    y=np.asarray(y, int)
    if len(y) != len(x) or np.any((y < 0) | (y >= classes)):
        raise ValueError('Invalid labels')
    shape=(classes, x.shape[1])
    def f(flat):
        loss,grad=softmax_loss_grad(flat.reshape(shape),x,y,ridge)
        return loss, grad.reshape(-1)
    result=minimize(f,np.zeros(np.prod(shape)),jac=True,method='L-BFGS-B',options={'maxiter':maxiter,'ftol':1e-11})
    if not result.success and not np.isfinite(result.fun):
        raise RuntimeError(f'Optimization failed: {result.message}')
    return result.x.reshape(shape)


def predict(w,x):
    x=l2_normalize(x)
    return (x@w.T).argmax(1)


def mean_accuracy(w,x,y):
    return float(np.mean(predict(w,x)==np.asarray(y)))


@dataclass(frozen=True)
class PacketCentroid:
    estimate: np.ndarray
    radius: float
    valid: bool
    clipped_noisy_count: float


def certify_centroid(noisy_sum, noisy_count, variance, classes, beta=0.05):
    """Simultaneous DP-noise radius; proof in docs/THEORY.md.

    Covers privacy-noise distortion versus CLIPPED empirical centroid only.
    For all classes, Gaussian coordinate variance equals `variance`.
    Not DP itself: inputs must already be appropriately privatized.
    """
    v=np.asarray(noisy_sum,dtype=float)
    if v.ndim!=1 or len(v)==0 or not np.isfinite(v).all() or not np.isfinite(noisy_count):
        raise ValueError('Invalid vector or count')
    if variance < 0 or not np.isfinite(variance) or classes<1 or not 0<beta<1:
        raise ValueError('Invalid noise settings')
    sd=math.sqrt(variance)
    # Conservative union bound. Count and vector events each <=beta/(2K).
    b_vec=sd*(math.sqrt(len(v))+math.sqrt(2*math.log(2*classes/beta)))
    b_count=sd*math.sqrt(2*math.log(4*classes/beta))
    if noisy_count <= b_count:
        return PacketCentroid(np.zeros_like(v),math.inf,False,float(noisy_count))
    raw=v / float(noisy_count)
    # True centroid has norm <=1. Projection onto convex unit ball is 1-Lipschitz.
    proj=raw / max(float(np.linalg.norm(raw)),1.0)
    rad=(b_vec+b_count)/float(noisy_count)
    return PacketCentroid(proj,float(rad),True,float(noisy_count))


def peer_candidates_from_packet(packets, held_out, classes, feature_dim, variance_per_site, beta=.05):
    """Aggregate only peer DP packets, never own. No unnoised class counts used."""
    peers=[v for site,v in packets.items() if site!=held_out]
    if not peers: raise ValueError('At least one peer needed')
    for packet in peers:
        if np.asarray(packet).shape != (classes,feature_dim+1):
            raise ValueError('Incorrect packet dimensions')
    aggregate=np.sum(peers,axis=0)
    variance=(len(peers)*variance_per_site)
    out=[]
    for k in range(classes):
        out.append(certify_centroid(aggregate[k,:-1],aggregate[k,-1],variance,classes,beta))
    return out


def pseudo_gradient(w, centroids, weights=None):
    """Gradient of class-conditional pseudo-cross-entropy at point estimates."""
    arr=np.vstack([c.estimate for c in centroids if c.valid]) if any(c.valid for c in centroids) else None
    inds=np.array([k for k,c in enumerate(centroids) if c.valid],dtype=int)
    if arr is None:
        return np.zeros_like(w),math.inf,0
    if weights is None:
        weights=np.ones(len(inds),float)/len(inds)
    else:
        weights=np.asarray(weights,float)
        if weights.shape != (len(inds),) or np.any(weights<0) or weights.sum()<=0:
            raise ValueError('Invalid weights')
        weights=weights/weights.sum()
    g=np.zeros_like(w)
    # gradient CE(W x,k)=(softmax(Wx)-onehot_k) outer x
    for p,x,k in zip(weights,arr,inds):
        logits=w@x
        probs=np.exp(logits-logsumexp(logits))
        probs[k]-=1
        g+=p*np.outer(probs,x)
    # For ||x||, ||xhat||<=1, ||grad(x)-grad(xhat)||F
    # <= (sqrt(2)+0.5||W||_op) ||x-xhat||.
    lipschitz=math.sqrt(2)+0.5*float(np.linalg.norm(w,ord=2))
    err=lipschitz*sum(float(p)*centroids[int(k)].radius for p,k in zip(weights,inds))
    return g,err,len(inds)


@dataclass(frozen=True)
class StepCertificate:
    applied: bool
    estimated_gradient_norm: float
    uncertainty_penalty: float
    step: float
    local_risk_budget: float
    predicted_local_upper_increase: float
    guaranteed_joint_objective_decrease: float
    certified_class_count: int
    reason: str


def risk_coupled_update(w0, x_train, y_train, centroids, *, lam=0.7,
                        ridge=0.035, tau=0.01):
    """One-step minimax peer gradient shrinkage + LOCAL TRAINING LOSS guard.

    Local noninferiority means regularized *training* loss <= baseline + tau,
    not target-population or clinical noninferiority.
    """
    if lam < 0 or ridge < 0 or tau < 0 or any(not np.isfinite(z) for z in (lam,ridge,tau)):
        raise ValueError('Invalid lambda/ridge/tau')
    x=l2_normalize(x_train)
    y=np.asarray(y_train,dtype=int)
    local_loss,g_local=softmax_loss_grad(w0,x,y,ridge)
    g_peer,err,nclasses=pseudo_gradient(w0,centroids)
    if nclasses==0 or not np.isfinite(err):
        return w0.copy(),StepCertificate(False,0,math.inf,0,tau,0,0,nclasses,'NO_CERTIFIED_CLASS')
    ghat=g_local+lam*g_peer
    norm=float(np.linalg.norm(ghat))
    unc=lam*float(err)
    robust_gain=norm-unc
    if robust_gain<=0 or norm<=1e-12:
        return w0.copy(),StepCertificate(False,norm,unc,0,tau,0,0,nclasses,'PRIVACY_UNCERTAINTY_DOMINATES')
    direction=ghat/norm
    # For |x|<=1, softmax CE is 1/2 smooth in Frobenius norm of W.
    beta_local=0.5+ridge
    beta_joint=0.5*(1+lam)+ridge
    desired_step=robust_gain/beta_joint
    a=float(np.sum(g_local*direction))
    # Solve -s*a + beta_local*s^2/2 <= tau (positive root).
    step_cap=(a+math.sqrt(a*a+2*beta_local*tau))/beta_local
    step=max(0.0,min(desired_step,step_cap))
    proposal=w0-step*direction
    local_ub=-step*a+0.5*beta_local*step*step
    joint_decrease_lb=step*robust_gain-0.5*beta_joint*step*step
    if step>0:
        observed_loss,_=softmax_loss_grad(proposal,x,y,ridge)
        if observed_loss>local_loss+tau+1e-9:
            raise AssertionError('Local smoothness guard unexpectedly failed')
    return proposal,StepCertificate(step>0,norm,unc,step,tau,float(local_ub),float(joint_decrease_lb),nclasses,
                                    'APPLIED' if step>0 else 'LOCAL_GUARD_ABSTAINS')


def naive_private_pseudo_head(w0, x_train, y_train, centroids, *, lam=.7,ridge=.035,maxiter=120):
    """Matched simple DP-prototype+validation COMPOSITION PROXY, not DPPL code."""
    x=l2_normalize(x_train);y=np.asarray(y_train,dtype=int)
    accepted=[(k,c.estimate) for k,c in enumerate(centroids) if c.valid]
    if not accepted: return w0.copy()
    px=np.vstack([t[1] for t in accepted]);py=np.array([t[0] for t in accepted])
    shape=w0.shape
    def f(flat):
        w=flat.reshape(shape)
        a,ga=softmax_loss_grad(w,x,y,ridge)
        b,gb=softmax_loss_grad(w,px,py,0.0)
        return a+lam*b,(ga+lam*gb).ravel()
    opt=minimize(f,w0.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':maxiter})
    if not np.isfinite(opt.fun):raise RuntimeError('Optimizer returned nonfinite')
    return opt.x.reshape(shape)


def paired_accept(y_audit, pred_local, pred_candidate, *,alpha=.05, comparisons=1):
    """Single predeclared one-sided exact paired test; audit disjoint from training."""
    from scipy.stats import binomtest
    y=np.asarray(y_audit)
    a=np.asarray(pred_local);b=np.asarray(pred_candidate)
    if y.ndim!=1 or y.shape!=a.shape or y.shape!=b.shape or len(y)==0:
        raise ValueError('Mismatched audit predictions')
    if comparisons<1 or not 0<alpha<1: raise ValueError('Invalid test settings')
    wins=int(((a!=y)&(b==y)).sum())
    losses=int(((a==y)&(b!=y)).sum())
    n=wins+losses
    p=float(binomtest(wins,n,0.5,alternative='greater').pvalue) if n else 1.0
    accepted=bool(wins>losses and p<=alpha/comparisons)
    return {'accepted':accepted,'wins':wins,'losses':losses,'pvalue':p,
            'test_threshold':alpha/comparisons,'audit_n':len(y)}


def risk_coupled_subset_search(w0,x_train,y_train,centroids, *,
                               lam=.7,ridge=.035,tau=.01,max_classes=8):
    """Exhaustive certified-gain subset search (research hypothesis).

    Conditional on the simultaneous all-class noise-radius event, choosing
    a subset AFTER inspecting private noisy packets does not invalidate the
    deterministic one-step bound. Uses TRAIN data only. Subset choice must
    remain inside site; releasing unnoised audit or selection is not protected.
    Complexity O(2^K), limited to 8 classes; larger class banks need a
    predeclared approximation, not post-hoc pruning.
    """
    import itertools
    k=len(centroids)
    if k<1 or k>max_classes:
        raise ValueError(f'Exhaustive class subset search requires 1..{max_classes} classes')
    eligible=[j for j,c in enumerate(centroids) if c.valid]
    if not eligible:
        return risk_coupled_update(w0,x_train,y_train,centroids,lam=lam,ridge=ridge,tau=tau)+((),)
    best_w=w0.copy()
    best_cert=None
    best_subset=()
    best_score=-1
    for size in range(1,len(eligible)+1):
        for subset in itertools.combinations(eligible,size):
            bank=[c if j in subset else PacketCentroid(np.zeros_like(c.estimate),math.inf,False,0.)
                  for j,c in enumerate(centroids)]
            candidate,certificate=risk_coupled_update(w0,x_train,y_train,bank,lam=lam,ridge=ridge,tau=tau)
            # Certified worst-case decrease in the subset-specific PEER surrogate,
            # not directly comparable to target population gains. This limitation
            # is why full test/AUDIT comparisons are required.
            value=certificate.guaranteed_joint_objective_decrease
            if certificate.applied and value>best_score+1e-12:
                best_w,best_cert,best_subset,best_score=candidate,certificate,subset,value
    if best_cert is None:
        return w0.copy(),StepCertificate(False,0,math.inf,0,tau,0,0,0,'ALL_SUBSETS_ABSTAIN'),()
    return best_w,best_cert,best_subset
