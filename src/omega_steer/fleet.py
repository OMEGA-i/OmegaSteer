"""Dispatch four independent 25 FPS robot pipelines, one per verified GPU."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .selection import sha256


def main():
    p=argparse.ArgumentParser()
    for k in ('root','dataset','assets','split-reference','pretrained','key-file'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
    lock=(a.root/'fleet.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (a.root/'dispatch.json').exists():raise RuntimeError('Existing fleet: inspect each run before resuming')
    devices=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    if len(devices)!=4:raise ValueError('Expected the assigned four-GPU Pod')
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():raise RuntimeError('GPU workload exists; do not interfere')
    children=[];receipts=[]
    for gpu,name in enumerate(('g1','a3','sih2300')):
        base=a.root/name;base.mkdir(exist_ok=True)
        xml=a.assets/name/'robot.xml';selection=a.dataset/'selections/soma23-v1'/f'{name}.jsonl'
        log=(base/'pipeline.log').open('a')
        cmd=[sys.executable,'-u','-m','omega_steer.pipeline','--base',str(base),'--xml',str(xml),'--selection',str(selection),'--split-reference',str(a.split_reference),'--pretrained',str(a.pretrained),'--key-file',str(a.key_file),'--embodiment',name,'--gpu',str(gpu)]
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        children.append(proc);receipts.append(dict(embodiment=name,gpu=gpu,gpu_uuid=devices[gpu],pid=proc.pid,base=str(base)))
        (a.root/'dispatch.json').write_text(json.dumps(receipts,indent=2))
    while any(p.poll() is None for p in children):time.sleep(10)
    (a.root/'fleet_exit.json').write_text(json.dumps({r['embodiment']:p.returncode for r,p in zip(receipts,children)},indent=2))

if __name__=='__main__':main()
