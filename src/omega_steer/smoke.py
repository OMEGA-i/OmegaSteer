"""Fail-closed full-body feature roundtrip before any training."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from omega_steer.source import activate


def main():
    p=argparse.ArgumentParser()
    for key in ('xml','motion','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--embodiment',default='g1')
    a=p.parse_args();activate(None)
    from .representation import make_representation,full_body_motion,features
    torch.set_num_threads(2)
    rep=make_representation(a.xml,embodiment=a.embodiment)
    with np.load(a.motion,allow_pickle=False) as d:
        state=d['state'];names=d['joint_names'].tolist()
    # Geometry roundtrip uses original frame times; no training samples produced.
    pos,rot=full_body_motion(a.xml,state[:128],names)
    x=features(rep.dual_rep,pos,rot)
    decoded=rep.dual_rep.inverse(x,is_normalized=False)['posed_joints']
    # Both inversions share MotionBricks' canonical initial heading.
    target=rep.dual_rep.inverse(x,is_normalized=False,joint_positions_from='ric_data')['posed_joints']
    error=((decoded-decoded[...,:1,:])-(target-target[...,:1,:])).norm(dim=-1)
    result=dict(feature_dim=x.shape[-1],frames=len(x),body_count=pos.shape[1],max_fk_roundtrip_m=float(error.max()),mean_fk_roundtrip_m=float(error.mean()),finite=bool(torch.isfinite(x).all()))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(result)
    if not result['finite'] or result['max_fk_roundtrip_m']>1e-4:
        raise ValueError('feature roundtrip failed; training prohibited')

if __name__=='__main__':main()
