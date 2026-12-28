"""ONE OS-entropy Gaussian release per client. Reuse generated packet directory.

IMPORTANT: local metadata, individual heads, predictions, and site metrics are
not included in DP claim; composition with all prior releases is a user duty.
"""
import argparse, json, sys, os, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from trustfed_v5.data import load_sites
from trustfed_v5.privacy import release_packet,PrivacyParameters
from trustfed_v5.receipt import sha256_file


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--classes',type=int,required=True);p.add_argument('--unit',choices=['record','patient'],required=True)
    p.add_argument('--sigma',type=float,required=True);p.add_argument('--clip',type=float,default=1.5)
    p.add_argument('--delta',type=float,default=1e-5);p.add_argument('--prior-rho',type=float,required=True)
    p.add_argument('--protocol-id',required=True);p.add_argument('--synthetic-demo',action='store_true')
    a=p.parse_args()
    if a.prior_rho<0 or not np.isfinite(a.prior_rho):p.error('Previous rho must be finite >=0')
    if not a.protocol_id.strip() or a.protocol_id.upper() in ('CHANGE_ME','UNREGISTERED'):p.error('Lock protocol ID')
    params=PrivacyParameters(a.clip,a.sigma,a.delta,a.unit);params.validate()
    out=Path(a.out)
    if out.exists():raise FileExistsError('Output exists. Never overwrite or regenerate a private release.')
    sites,provenance=load_sites(a.data,a.unit,a.classes,require_test=False,allow_synthetic=a.synthetic_demo)
    if provenance.get('synthetic') is True and not a.synthetic_demo:raise ValueError('Explicit synthetic mode required')
    if provenance.get('synthetic') is False and a.synthetic_demo:raise ValueError('Cannot mark real data synthetic')
    # Separate metadata receipt remains LOCAL. Individual packets may still be privacy sensitive
    # if assumptions about noise, privacy unit, previous releases, or side channels fail.
    rho_new=1/(2*a.sigma**2)
    rho_all=a.prior_rho+rho_new
    eps=rho_all+2*np.sqrt(rho_all*np.log(1/a.delta))
    out.mkdir(parents=True,exist_ok=False)
    packet_hashes={}
    for site,parts in sites.items():
        tr=parts['train']
        packet=release_packet(tr.x,tr.y,tr.unit_id,a.classes,params)
        path=out/f'{site}.npz'
        np.savez_compressed(path,packet=packet)
        packet_hashes[site]=sha256_file(path)
    provenance_sha=sha256_file(Path(a.data)/'PROVENANCE.json')
    train_hashes={s:sha256_file(Path(a.data)/s/'train.npz') for s in sites}
    receipt={'protocol_id':a.protocol_id,'evidence_type':'SYNTHETIC QA' if a.synthetic_demo else 'REAL DATA / NOT CLINICALLY VALIDATED',
             'unit':a.unit,'classes':a.classes,'feature_dim':next(iter(sites.values()))['train'].x.shape[1],
             'site_names':list(sorted(sites)),'clip_norm':a.clip,'sigma':a.sigma,'delta':a.delta,
             'privacy_accountant':'Gaussian add-remove unit-level zCDP upper conversion (no subsampling)',
             'rho_new':rho_new,'prior_rho_declared':a.prior_rho,'rho_total_declared':rho_all,
             'epsilon_total_bound':float(eps),'provenance_sha256':provenance_sha,
             'train_sha256':train_hashes,'packet_sha256':packet_hashes,
             'warning':'Packet-only guarantee under stated assumptions; no secure aggregation, no protection for local models/metrics or published selection decisions; never disclose individual records.',
             'composition_warning':'Operator must include all other releases from the same privacy units, across trials and copies; this tool cannot discover external releases.',
             'rng':'OS entropy/CSPRNG via secrets, not reproducibly seeded'}
    (out/'RELEASE_RECEIPT.json').write_text(json.dumps(receipt,indent=2,sort_keys=True),encoding='utf8')
    print('Saved new DP packet set:',out,'\nDeclared composed epsilon upper:',round(eps,4))
    print('IMPORTANT: same packets should be reused across model comparisons.')
if __name__=='__main__':main()
