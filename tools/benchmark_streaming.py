"""Offline resident-inference QC; does not start or change any training process."""
import argparse
import json
from pathlib import Path
import numpy as np
from omega_steer.streaming import StreamManager

p=argparse.ArgumentParser()
p.add_argument('--runs',type=Path,required=True)
p.add_argument('--assets',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--robot',default='g1')
a=p.parse_args()
m=StreamManager(a.runs,a.assets)
token=None; chunks=[]; commands=[]
for command in [(0,0),(1,0),(0,1),(-.5,0),(0,0)]:
    for _ in range(8):
        d=m.request(a.robot,token,len(chunks),*command)
        token=d.pop('session'); chunks.append(d); commands.append(command)
positions=np.concatenate([np.asarray(d['positions'])[1:] for d in chunks])
assert np.isfinite(positions).all()
seams=[np.max(np.abs(np.asarray(chunks[i]['positions'])[0]-np.asarray(chunks[i-1]['positions'])[-1])) for i in range(1,len(chunks))]
vel=np.diff(positions,axis=0)*25
acc=np.linalg.norm(np.diff(vel,axis=0),axis=-1)*25
seam_acc=[acc[i*8-2].max() for i in range(1,len(chunks))]
ms=[d['inference_ms'] for d in chunks[1:]]
result=dict(robot=a.robot,chunks=len(chunks),finite=True,duplicate_boundary_max_m=float(max(seams)),warm_inference_ms_p50=float(np.median(ms)),warm_inference_ms_p95=float(np.percentile(ms,95)),all_joint_acceleration_p95=float(np.percentile(acc,95)),seam_max_joint_acceleration_p95=float(np.percentile(seam_acc,95)),note='Kinematic preview only; duplicate boundary continuity is exact, acceleration metrics are diagnostic, not physical acceptance.')
a.output.mkdir(parents=True,exist_ok=True)
(a.output/'metrics.json').write_text(json.dumps(result,indent=2))
np.savez_compressed(a.output/'motion.npz',positions=positions,commands=commands)
print(json.dumps(result),flush=True)
