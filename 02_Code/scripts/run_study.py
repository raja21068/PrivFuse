"""Run matched fixed-feature experiments on a SINGLE immutable DP packet bank.

--phase development uses DEV outcome only and NEVER accesses audit/final test.
--phase final uses independent audit for the three predeclared candidate tests,
then evaluates the frozen model choices exactly once on official test.
Local outputs NOT DP protected: do not publish without governance review.
"""
import argparse,sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from trustfed_v5.data import load_sites
from trustfed_v5.method import (fit_local,predict,peer_candidates_from_packet,
        naive_private_pseudo_head,risk_coupled_update,risk_coupled_subset_search,paired_accept)
from trustfed_v5.metrics import metrics_for_head,paired_center
from trustfed_v5.baselines import fed_head
from trustfed_v5.receipt import sha256_file,write_new_json
from trustfed_v5.protocol import verify_lock


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--packets',required=True);p.add_argument('--out',required=True)
    p.add_argument('--phase',choices=['development','final'],required=True)
    p.add_argument('--lock-file',default=None,help='Mandatory for final phase')
    p.add_argument('--classes',type=int,required=True);p.add_argument('--unit',choices=['record','patient'],required=True)
    p.add_argument('--lambda-transfer',type=float,default=.6);p.add_argument('--tau',type=float,default=.012)
    p.add_argument('--ridge',type=float,default=.035);p.add_argument('--beta-radius',type=float,default=.05)
    p.add_argument('--alpha-audit',type=float,default=.05);p.add_argument('--protocol-id',required=True)
    p.add_argument('--synthetic-demo',action='store_true');p.add_argument('--include-nonprivate-fedavg',action='store_true')
    a=p.parse_args()
    if a.classes>8 or a.classes<2:p.error('Class subset exhaustive search requires 2..8 classes')
    if not a.protocol_id.strip():p.error('Protocol required')
    if not (0<a.beta_radius<1 and 0<a.alpha_audit<1):p.error('Invalid alpha/beta')
    if a.phase=='final':
        if a.lock_file is None:p.error('Final phase requires --lock-file')
        locked_params={'lambda_transfer':a.lambda_transfer,'tau':a.tau,'ridge':a.ridge,
           'beta_radius':a.beta_radius,'alpha_audit':a.alpha_audit,
           'include_nonprivate_fedavg':a.include_nonprivate_fedavg}
        verify_lock(a.lock_file,a.protocol_id,a.data,a.packets,locked_params)
    sites,prov=load_sites(a.data,a.unit,a.classes,require_test=a.phase=='final',allow_synthetic=a.synthetic_demo)
    root=Path(a.packets);rpath=root/'RELEASE_RECEIPT.json'
    receipt=json.loads(rpath.read_text())
    if receipt['protocol_id']!=a.protocol_id:raise ValueError('Protocol mismatch between release and experiments')
    if receipt['unit']!=a.unit or receipt['classes']!=a.classes or set(receipt['site_names'])!=set(sites):
        raise ValueError('Packet shape/scope mismatch')
    if receipt['provenance_sha256']!=sha256_file(Path(a.data)/'PROVENANCE.json'):
        raise ValueError('Provenance changed since packet release')
    for s in sites:
        if receipt['train_sha256'][s]!=sha256_file(Path(a.data)/s/'train.npz'):
            raise ValueError('Source training data changed since packet release')
    dim=next(iter(sites.values()))['train'].x.shape[1]
    packets={}
    for s in sites:
        path=root/(s+'.npz')
        if sha256_file(path)!=receipt['packet_sha256'][s]:raise ValueError('DP packet changed')
        with np.load(path,allow_pickle=False) as archive:
            packets[s]=archive['packet']
        if packets[s].shape!=(a.classes,dim+1):raise ValueError('Unexpected packet shape')
    variance=(receipt['clip_norm']*receipt['sigma'])**2
    rows=[];audits=[];certificates=[]
    all_methods=['local','dp_prototype_proxy','riskcoupled','riskcoupled_subset']
    global_w=None
    if a.include_nonprivate_fedavg:
        global_w=fed_head(sites,a.classes,mode='fedavg',rounds=15,steps=3,lr=.1,ridge=a.ridge)
        all_methods+=['fedavg_nonprivate']
    for site,parts in sorted(sites.items()):
        tr=parts['train']
        w_local=fit_local(tr.x,tr.y,a.classes,ridge=a.ridge)
        peer=peer_candidates_from_packet(packets,site,a.classes,dim,variance,beta=a.beta_radius)
        w_proxy=naive_private_pseudo_head(w_local,tr.x,tr.y,peer,lam=a.lambda_transfer,ridge=a.ridge)
        w_coupled,cert=risk_coupled_update(w_local,tr.x,tr.y,peer,lam=a.lambda_transfer,ridge=a.ridge,tau=a.tau)
        w_subset,cert_sub,selected_classes=risk_coupled_subset_search(w_local,tr.x,tr.y,peer,lam=a.lambda_transfer,ridge=a.ridge,tau=a.tau)
        candidates={'local':w_local,'dp_prototype_proxy':w_proxy,'riskcoupled':w_coupled,'riskcoupled_subset':w_subset}
        if global_w is not None:candidates['fedavg_nonprivate']=global_w
        certificates.append({'site':site,'radius_usable_classes':sum(c.valid for c in peer),
               'riskcoupled':vars(cert),'riskcoupled_subset':vars(cert_sub),'chosen_classes':list(selected_classes)})
        if a.phase=='final':
            aud=parts['audit'];local_pred=predict(w_local,aud.x)
            corrected=a.alpha_audit/(len(sites)*3)
            for mode in ('dp_prototype_proxy','riskcoupled','riskcoupled_subset'):
                res=paired_accept(aud.y,local_pred,predict(candidates[mode],aud.x),
                                  alpha=a.alpha_audit,comparisons=len(sites)*3)
                audits.append({'site':site,'method':mode,**res})
                candidates[mode+'_LTT']=candidates[mode] if res['accepted'] else w_local
            evalu=parts['test'];split='official_test'
        else:
            evalu=parts['dev'];split='dev_tuning_only'
        for mode,head in candidates.items():
            rows.append({'site':site,'method':mode,'split':split,'protocol_id':a.protocol_id,
                         **metrics_for_head(head,evalu.x,evalu.y,a.classes)})
    comparisons=[]
    for m in ['dp_prototype_proxy','riskcoupled','riskcoupled_subset']:
        comparisons.append(paired_center(rows,m))
        if a.phase=='final':comparisons.append(paired_center(rows,m+'_LTT'))
    result={'metadata':{'study':'TrustFed RiskCoupled v5 research runner',
        'evidence':'SYNTHETIC SOFTWARE TEST' if a.synthetic_demo else 'REAL CACHED MEDICAL FEATURES / UNVALIDATED',
        'phase':a.phase,'unit':a.unit,'classes':a.classes,'protocol_id':a.protocol_id,
        'packet_release_hash':sha256_file(rpath),'declared_packet_epsilon':receipt['epsilon_total_bound'],
        'nonprivate_outputs':True,'baseline_warning':'dp_prototype_proxy is NOT official DPPL; fedavg uses unprotected parameter exchange',
        'parameters':{'lambda_transfer':a.lambda_transfer,'tau':a.tau,'ridge':a.ridge,
                      'beta_radius':a.beta_radius,'alpha_audit':a.alpha_audit},
        'audit_policy':'three fixed candidates x number of centers, no audit tuning; final test only for reporting'},
        'metrics':rows,'audit_decisions':audits,'certificates':certificates,'center_comparisons':comparisons}
    write_new_json(a.out,result)
    print('Saved local, NON-DP model metrics:',a.out,'; phase:',a.phase)
if __name__=='__main__':main()
