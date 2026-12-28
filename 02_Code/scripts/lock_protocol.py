"""Freeze a final configuration without inspecting audit or test labels."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from trustfed_v5.protocol import make_lock

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--packets',required=True)
    p.add_argument('--out',required=True);p.add_argument('--protocol-id',required=True)
    p.add_argument('--lambda-transfer',type=float,default=.6);p.add_argument('--tau',type=float,default=.012)
    p.add_argument('--ridge',type=float,default=.035);p.add_argument('--beta-radius',type=float,default=.05)
    p.add_argument('--alpha-audit',type=float,default=.05);p.add_argument('--include-nonprivate-fedavg',action='store_true')
    a=p.parse_args()
    params={'lambda_transfer':a.lambda_transfer,'tau':a.tau,'ridge':a.ridge,
            'beta_radius':a.beta_radius,'alpha_audit':a.alpha_audit,
            'include_nonprivate_fedavg':a.include_nonprivate_fedavg}
    make_lock(a.protocol_id,a.data,a.packets,params,a.out)
    print('Final protocol locked:',a.out)
if __name__=='__main__':main()
