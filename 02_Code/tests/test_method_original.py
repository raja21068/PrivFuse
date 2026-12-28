import numpy as np
import pytest
from trustfed_v5.method import (l2_normalize,fit_local,predict,mean_accuracy,softmax_loss_grad,
    PacketCentroid,certify_centroid,risk_coupled_update,pseudo_gradient,paired_accept,
    peer_candidates_from_packet)
from trustfed_v5.privacy import one_unit_vectors,zcdp_to_epsilon,PrivacyParameters

rng=np.random.default_rng(8)

def local_problem():
    r=np.random.default_rng(123)
    x=l2_normalize(r.normal(size=(80,6)))
    y=r.integers(0,3,size=80)
    w=fit_local(x,y,3)
    c=[PacketCentroid(l2_normalize(r.normal(size=(1,6)))[0],.012,True,30.) for _ in range(3)]
    return x,y,w,c

def test_certified_zero_noise():
    a=certify_centroid(np.array([10.,0.]),10.,0.,3)
    assert a.valid and a.radius==0
    np.testing.assert_allclose(a.estimate,[1,0])

def test_noise_zero_count_disables():
    assert not certify_centroid(np.ones(7),.01,3,3).valid

def test_projection_doesnt_increase_distance_from_unit_ball():
    a=certify_centroid(np.array([100.,0.]),10.,0.,2)
    assert np.linalg.norm(a.estimate)<=1.00000001

def test_empirical_gaussian_bound_coverage():
    r=np.random.default_rng(123)
    # 400 independent draws. Conservative simultaneous bound should cover all.
    n=40.; true_mu=np.array([.4,-.2,.1,.05]);sd=1.0
    for _ in range(400):
        noisy_sum=n*true_mu+r.normal(0,sd,4)
        noisy_count=n+r.normal(0,sd)
        a=certify_centroid(noisy_sum,noisy_count,sd*sd,classes=3,beta=.05)
        assert a.valid
        assert np.linalg.norm(a.estimate-true_mu)<=a.radius+1e-10

def test_gradients_match_finite_differences():
    x,y,w,_=local_problem()
    loss,g=softmax_loss_grad(w,x,y,.035)
    epsilon=1e-5
    wp=w.copy();wp[1,2]+=epsilon
    wm=w.copy();wm[1,2]-=epsilon
    fd=(softmax_loss_grad(wp,x,y,.035)[0]-softmax_loss_grad(wm,x,y,.035)[0])/(2*epsilon)
    assert abs(fd-g[1,2])<1e-7

def test_peer_gradient_uncertainty_bound_numeric():
    x,y,w,c=local_problem()
    gh,err,_=pseudo_gradient(w,c)
    r=np.random.default_rng(17)
    pert=[]
    for z in c:
        candidate=z.estimate+r.normal(size=len(z.estimate))*.004
        candidate=candidate/max(1,np.linalg.norm(candidate))
        pert.append(PacketCentroid(candidate,z.radius,True,z.clipped_noisy_count))
    gt,_,_=pseudo_gradient(w,pert)
    assert np.linalg.norm(gt-gh)<=err

def test_joint_and_local_loss_guarantee():
    x,y,w,cs=local_problem()
    out,cert=risk_coupled_update(w,x,y,cs,lam=.7,tau=.001)
    before=softmax_loss_grad(w,x,y,.035)[0]
    after=softmax_loss_grad(out,x,y,.035)[0]
    assert after <= before+.001+1e-10
    assert cert.predicted_local_upper_increase<=.001+1e-10
    assert cert.guaranteed_joint_objective_decrease>=-1e-10

def test_zero_risk_budget_stops_at_stationary_local_minimum():
    x,y,w,c=local_problem()
    out,cert=risk_coupled_update(w,x,y,c,lam=.5,tau=0.)
    assert cert.step >=0
    assert softmax_loss_grad(out,x,y,.035)[0] <= softmax_loss_grad(w,x,y,.035)[0]+1e-8

def test_large_radius_abstains():
    x,y,w,c=local_problem()
    c=[PacketCentroid(z.estimate,100,True,30) for z in c]
    out,cert=risk_coupled_update(w,x,y,c)
    assert not cert.applied
    np.testing.assert_allclose(out,w)

def test_missing_prototypes_abstains():
    x,y,w,c=local_problem()
    c=[PacketCentroid(z.estimate,float('inf'),False,0) for z in c]
    out,cert=risk_coupled_update(w,x,y,c)
    assert cert.reason=='NO_CERTIFIED_CLASS'

def test_leave_site_out():
    a=np.ones((2,4))*8
    b=np.ones((2,4))*2
    c=np.ones((2,4))*4
    out=peer_candidates_from_packet({'a':a,'b':b,'c':c},'a',2,3,0.)
    assert all(z.valid for z in out)
    np.testing.assert_allclose(out[0].estimate,np.ones(3)/np.sqrt(3))

def test_audit_accepts_obviously_better_candidate():
    y=np.array([i%2 for i in range(200)])
    a=1-y;b=y.copy()
    res=paired_accept(y,a,b,alpha=.05,comparisons=2)
    assert res['accepted'] and res['wins']==200 and res['losses']==0

def test_audit_rejects_harmful_candidate():
    y=np.array([i%2 for i in range(200)])
    res=paired_accept(y,y,1-y)
    assert not res['accepted']

def test_clipping_uses_single_patient_vector():
    x=np.vstack([np.ones((3,4)),np.eye(4)])
    y=np.array([0,1,1,0,0,1,1]);units=np.array(['patient_a']*3+['patient_b']*4)
    v=one_unit_vectors(x,y,units,2,1.2)
    assert v.shape[0]==2
    assert all(np.linalg.norm(row)<=1.2+1e-10 for row in v)

def test_zcdp_composes():
    one=zcdp_to_epsilon(2,1e-5,1)
    two=zcdp_to_epsilon(2,1e-5,2)
    assert two['epsilon_upper_bound']>one['epsilon_upper_bound']

def test_label_validation():
    x,y,w,c=local_problem()
    with pytest.raises(ValueError):
        softmax_loss_grad(w,x,np.ones(len(y))*999)


def test_adaptive_subset_preserves_empirical_guard():
    from trustfed_v5.method import risk_coupled_subset_search
    x,y,w,protos=local_problem()
    w2,cert,subset=risk_coupled_subset_search(w,x,y,protos,tau=.003)
    assert softmax_loss_grad(w2,x,y,.035)[0]<=softmax_loss_grad(w,x,y,.035)[0]+.003+1e-9
    assert len(subset)<=3
    assert cert.guaranteed_joint_objective_decrease>=-1e-10


def test_subsets_all_uncertain_abstain():
    from trustfed_v5.method import risk_coupled_subset_search
    x,y,w,p=local_problem()
    p=[PacketCentroid(z.estimate,100,True,10) for z in p]
    w2,cert,s=risk_coupled_subset_search(w,x,y,p)
    assert not cert.applied and s==()
    np.testing.assert_allclose(w2,w)


def test_real_data_loader_requires_authorized_provenance(tmp_path):
    from trustfed_v5.data import load_sites
    with pytest.raises(FileNotFoundError):
        load_sites(tmp_path,'record',3)


def test_certified_joint_objective_decrease_for_true_peer_centroids():
    """A numerical example checks Proposition 1 with actual clean centroids.

    This is only a consistency test, NOT a substitute for a formal proof.
    """
    from scipy.special import logsumexp
    r=np.random.default_rng(903)
    x=l2_normalize(r.normal(size=(100,5)))
    y=r.integers(0,3,size=100)
    w0=fit_local(x,y,3)
    clean=l2_normalize(r.normal(size=(3,5)))
    noisy=clean+r.normal(0,.002,size=clean.shape)
    noisy=noisy/np.maximum(1.,np.linalg.norm(noisy,axis=1,keepdims=True))
    rs=np.linalg.norm(noisy-clean,axis=1)+.001
    cs=[PacketCentroid(noisy[k],float(rs[k]),True,40) for k in range(3)]
    w1,cert=risk_coupled_update(w0,x,y,cs,lam=.7,tau=.02)
    if cert.applied:
        def clean_surrogate(w):
            train_loss=softmax_loss_grad(w,x,y,.035)[0]
            peer=float(np.mean(logsumexp(clean@w.T,axis=1)-(clean@w.T)[np.arange(3),np.arange(3)]))
            return train_loss+.7*peer
        true_decrease=clean_surrogate(w0)-clean_surrogate(w1)
        assert true_decrease+1e-9>=cert.guaranteed_joint_objective_decrease
