"""Atomic local receipts + file hashing; not a differential-privacy mechanism."""
import hashlib, json, os, tempfile, math
import numpy as np
from pathlib import Path

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def _safe_json(obj):
    """Represent undefined/nonfinite statistics as null rather than invalid JSON."""
    if isinstance(obj,dict):return {str(k):_safe_json(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):return [_safe_json(v) for v in obj]
    if isinstance(obj,np.ndarray):return _safe_json(obj.tolist())
    if isinstance(obj,(np.integer,)):return int(obj)
    if isinstance(obj,(np.floating,float)):
        value=float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj,(np.bool_,)):return bool(obj)
    return obj

def write_new_json(path,object_data):
    """Fail without overwrite. Use exclusive creation on Windows, Linux and macOS."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(_safe_json(object_data),indent=2,sort_keys=True,allow_nan=False)
    with path.open('x',encoding='utf8') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
