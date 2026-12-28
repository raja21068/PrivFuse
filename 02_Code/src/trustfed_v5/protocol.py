"""Read-only final protocol binding: frozen model parameters and input receipts."""
import json
from pathlib import Path
from .receipt import sha256_file,write_new_json

METHOD_ARGS=('lambda_transfer','tau','ridge','beta_radius','alpha_audit','include_nonprivate_fedavg')

def make_lock(protocol_id,data,packets,params,out):
    if set(params)!=set(METHOD_ARGS):raise ValueError('Missing or extra protocol parameters')
    data=Path(data);packets=Path(packets)
    obj={'protocol_id':protocol_id,'data_provenance_sha256':sha256_file(data/'PROVENANCE.json'),
         'packet_receipt_sha256':sha256_file(packets/'RELEASE_RECEIPT.json'),
         'parameters':params,'status':'LOCKED BEFORE FINAL OUTCOME ANALYSIS',
         'caveat':'A file lock is a reproducibility control, not IRB approval or statistical preregistration.'}
    write_new_json(out,obj)
    return obj

def verify_lock(lock,protocol_id,data,packets,params):
    obj=json.loads(Path(lock).read_text(encoding='utf8'))
    if obj['protocol_id']!=protocol_id or obj['parameters']!=params:
        raise ValueError('Parameters or protocol differ from final lock')
    if obj['data_provenance_sha256']!=sha256_file(Path(data)/'PROVENANCE.json'):
        raise ValueError('Data provenance differs from final lock')
    if obj['packet_receipt_sha256']!=sha256_file(Path(packets)/'RELEASE_RECEIPT.json'):
        raise ValueError('Packet receipt differs from final lock')
    return obj
