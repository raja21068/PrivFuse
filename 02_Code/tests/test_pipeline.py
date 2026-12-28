import json
from pathlib import Path
import numpy as np
import pytest
from trustfed_v5.data import save_split,load_sites
from trustfed_v5.metrics import paired_center,metrics_for_head
from trustfed_v5.baselines import fed_head
from trustfed_v5.receipt import write_new_json
from trustfed_v5.privacy import release_packet,PrivacyParameters


def mk_source(tmp_path,*,patient=False,synthetic=False,overlap=False,test=True):
    rng=np.random.default_rng(12)
    k=3
    for site in range(2):
        for split in ('train','dev','audit','test') if test else ('train','dev','audit'):
            x=rng.normal(size=(18,6));y=rng.integers(0,k,size=18)
            ids=np.array([f'{site}-{split}-{i}' for i in range(18)], dtype=object)
            if overlap and site==1 and split=='dev':ids[0]='0-train-0'
            if patient and site==0 and split=='train':ids[:3]='patient-0'
            save_split(tmp_path/f'client_{site}'/f'{split}.npz',x,y,ids,'patient' if patient else 'record')
    (tmp_path/'PROVENANCE.json').write_text(json.dumps({'unit_type':'patient' if patient else 'record',
        'patient_grouping_verified':patient,'classes':k,'synthetic':synthetic,'test_extracted':test}))


def test_four_way_split_ok(tmp_path):
    mk_source(tmp_path)
    sites,_=load_sites(tmp_path,'record',3,require_test=True)
    assert len(sites)==2 and all(len(x)==4 for x in sites.values())


def test_no_test_not_final(tmp_path):
    mk_source(tmp_path,test=False)
    load_sites(tmp_path,'record',3,require_test=False)
    with pytest.raises(ValueError):load_sites(tmp_path,'record',3,require_test=True)


def test_patient_grouping_guard(tmp_path):
    mk_source(tmp_path,patient=True)
    load_sites(tmp_path,'patient',3)
    obj=json.loads((tmp_path/'PROVENANCE.json').read_text())
    obj['patient_grouping_verified']=False
    (tmp_path/'PROVENANCE.json').write_text(json.dumps(obj))
    with pytest.raises(ValueError,match='verified patient'):
        load_sites(tmp_path,'patient',3)


def test_reject_overlap(tmp_path):
    mk_source(tmp_path,overlap=True)
    with pytest.raises(ValueError,match='overlap'):
        load_sites(tmp_path,'record',3)


def test_reject_synthetic_by_default(tmp_path):
    mk_source(tmp_path,synthetic=True)
    with pytest.raises(ValueError,match='synthetic'):load_sites(tmp_path,'record',3)


def test_reject_bad_label(tmp_path):
    mk_source(tmp_path)
    p=tmp_path/'client_0'/'train.npz'
    with np.load(p) as f:data={k:f[k] for k in f.files}
    data['y'][0]=99
    p.unlink();np.savez_compressed(p,**data)
    with pytest.raises(ValueError):load_sites(tmp_path,'record',3)


def test_guard_records_grouped_once():
    rng=np.random.default_rng(2)
    x=rng.normal(size=(5,3));y=np.array([0,1,0,1,0]);ids=['p1']*3+['p2']*2
    packet=release_packet(x,y,ids,2,PrivacyParameters(1.1,2.1,1e-5,'patient'),unsafe_demo_seed=1)
    assert packet.shape==(2,4) and np.isfinite(packet).all()


def test_metrics_missing_class_safe():
    w=np.eye(3,4);x=np.array([[1,0,0,0],[0,1,0,0],[1,1,0,0]],float);y=np.array([0,1,0])
    m=metrics_for_head(w,x,y,3)
    assert m['macro_auroc'] is None and 0<=m['balanced_accuracy']<=1


def test_fedavg_and_fedprox(tmp_path):
    mk_source(tmp_path)
    clients,_=load_sites(tmp_path,'record',3)
    for mode in ('fedavg','fedprox'):
        w=fed_head(clients,3,mode=mode,rounds=2,steps=2)
        assert w.shape==(3,6) and np.isfinite(w).all()


def test_center_comparison_refuses_unpaired():
    with pytest.raises(ValueError):paired_center([{'site':'a','method':'local','balanced_accuracy':.5},
                                                  {'site':'b','method':'riskcoupled','balanced_accuracy':.7}],
                                                  'riskcoupled')


def test_receipts_no_clobber(tmp_path):
    p=tmp_path/'receipt.json'
    write_new_json(p,{'a':1})
    with pytest.raises(FileExistsError):write_new_json(p,{'a':2})
    assert json.loads(p.read_text())=={'a':1}


def test_final_protocol_lock(tmp_path):
    from trustfed_v5.protocol import make_lock,verify_lock
    import json
    folder=tmp_path/'features';folder.mkdir()
    packets=tmp_path/'packets';packets.mkdir()
    (folder/'PROVENANCE.json').write_text('{}')
    (packets/'RELEASE_RECEIPT.json').write_text('{}')
    params={'lambda_transfer':.6,'tau':.012,'ridge':.035,'beta_radius':.05,
            'alpha_audit':.05,'include_nonprivate_fedavg':False}
    lock=tmp_path/'lock.json'
    make_lock('research',folder,packets,params,lock)
    verify_lock(lock,'research',folder,packets,params)
    with pytest.raises(ValueError,match='Parameters'):
        verify_lock(lock,'research',folder,packets,{**params,'tau':.02})
    (folder/'PROVENANCE.json').write_text('{"changed":true}')
    with pytest.raises(ValueError,match='provenance'):
        verify_lock(lock,'research',folder,packets,params)
