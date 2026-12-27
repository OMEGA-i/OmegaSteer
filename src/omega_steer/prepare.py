"""Immutable, resumable BONES feature shards; never consume held-out test clips."""
import argparse
import fcntl
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import multiprocessing as mp
import numpy as np
from .coordinates import FRAMES, validate_coordinates

DEFAULT_SHARD_CLIPS = 1024
CTX = None


def initialize(upstream, xml, embodiment):
    global CTX
    import torch
    import mujoco as mj
    from omega_steer.source import activate
    activate(upstream)
    from .representation import make_representation
    torch.set_num_threads(1)
    model=mj.MjModel.from_xml_path(xml)
    CTX=(make_representation(xml, embodiment=embodiment),model,mj.MjData(model),hashlib.sha256(Path(xml).read_bytes()).hexdigest(),embodiment)


def convert(task):
    import torch
    import mujoco as mj
    from .representation import features
    from .resampling import downsample_training
    rep, model, data, xml_hash, embodiment=CTX
    index,rows,output,source_identity=task
    output=Path(output);receipt=output/f'shard_{index:05}.json';dest=output/f'shard_{index:05}.npy'
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved['source_identity']!=source_identity or not dest.exists():raise ValueError('Changed feature source')
        return saved
    arrays=[];records=[];offset=0;total=np.zeros(rep.dual_rep.motion_rep_dim,np.float64);square=total.copy();train_frames=0
    for row in rows:
        path=Path(row['motion']);meta=json.loads(path.with_name('metadata.json').read_text())
        validate_coordinates(embodiment, meta, xml_hash)
        raw=path.read_bytes()
        if meta['xml_sha256']!=xml_hash or meta['motion_sha256']!=hashlib.sha256(raw).hexdigest():raise ValueError(f'Source hash mismatch: {path}')
        if meta['quaternion']!='wxyz' or meta['velocity_frame']!='world':raise ValueError('Coordinate contract changed')
        import io
        with np.load(io.BytesIO(raw),allow_pickle=False) as d:
            state=d['state'];names=d['joint_names'].tolist();fps=int(d['fps'])
        if not np.isfinite(state).all() or fps!=50:raise ValueError('Invalid source state/fps')
        ids=[mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,n) for n in names]
        if len(set(ids))!=model.njnt-1 or min(ids)<1:raise ValueError('Joint schema mismatch')
        state=downsample_training(state,fps);pos=[];rot=[]
        for frame in state:
            data.qpos[:]=model.qpos0;data.qpos[:7]=frame[:7];data.qpos[model.jnt_qposadr[ids]]=frame[13:13+len(ids)]
            mj.mj_kinematics(model,data)
            pos.append(data.xpos[1:].copy());rot.append(data.xmat[1:].reshape(-1,3,3).copy())
        x=features(rep.dual_rep,torch.tensor(np.asarray(pos),dtype=torch.float32),torch.tensor(np.asarray(rot),dtype=torch.float32)).numpy()
        if not np.isfinite(x).all():raise ValueError('Nonfinite features')
        arrays.append(x)
        records.append(dict(motion_id=row['sequence'],split=row['planner_split'],frames=len(x),feature_file=dest.name,offset=offset,source_sha256=meta['motion_sha256']))
        offset+=len(x)
        if row['planner_split']=='train':
            xd=x.astype(np.float64);total+=xd.sum(0);square+=(xd*xd).sum(0);train_frames+=len(x)
    temp=dest.with_suffix('.tmp.npy');np.save(temp,np.concatenate(arrays));temp.replace(dest)
    saved=dict(source_identity=source_identity,records=records,total=total.tolist(),square=square.tolist(),train_frames=train_frames)
    tmp=receipt.with_suffix('.tmp');tmp.write_text(json.dumps(saved));tmp.replace(receipt)
    return saved


def group(sequence):
    # Keep source/mirror and actor-size variants of a capture together.
    stem=str(Path(sequence).with_suffix(''))
    return re.sub(r'__A\d+(?:_[MF])?$', '', stem)


def main():
    p=argparse.ArgumentParser()
    for key in ('xml','selection','output','split-reference'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--shard-clips',type=int,default=DEFAULT_SHARD_CLIPS)
    p.add_argument('--embodiment',choices=('g1','a3','h2','sih2300'),default='g1')
    a=p.parse_args()
    if a.shard_clips < 1 or a.workers < 1:p.error('shard-clips and workers must be positive')
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'preparation.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from .audit import digest
    identity=digest(a.selection)+':'+digest(a.xml)+':25fps:aligned-splits:'+digest(a.split_reference)+f':shard-clips={a.shard_clips}'
    plan=a.output/'preparation.json'
    if plan.exists() and json.loads(plan.read_text())['identity']!=identity:raise ValueError('Refusing changed split/source')
    aligned={}
    for line in a.split_reference.read_text().splitlines():
        r=json.loads(line);key=r['motion_id'].removeprefix('bones-seed/bvh/')
        if key in aligned:raise ValueError('Duplicate reference motion ID')
        aligned[key]=r['split']
    rows=[];excluded=Counter();seen=set()
    for line in a.selection.read_text().splitlines():
        row=json.loads(line);key=row['sequence']
        if key in seen:raise ValueError('Duplicate motion ID')
        seen.add(key)
        if row['split']!='train':excluded[row['split']]+=1;continue
        split=aligned.get(key)
        if split not in ('train','validation'):
            excluded['outside_aligned_train_validation']+=1;continue
        row['planner_split']=split;rows.append(row)
    rows.sort(key=lambda r:r['sequence'])
    plan.write_text(json.dumps(dict(identity=identity,shard_clips=a.shard_clips,counts=dict(Counter(r['planner_split'] for r in rows)),excluded=dict(excluded),split_policy='Exact reference23 motion-ID train/validation intersection; preserve exclusions and test holdouts',split_reference_sha256=digest(a.split_reference),xml=str(a.xml),selection=str(a.selection)),indent=2))
    tasks=[(i,rows[start:start+a.shard_clips],str(a.output),identity) for i,start in enumerate(range(0,len(rows),a.shard_clips))]
    records=[];total=square=None;frames=0
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(str(None),str(a.xml),a.embodiment)) as pool:
        for i,result in enumerate(pool.map(convert,tasks)):
            records+=result['records'];t=np.asarray(result['total']);s=np.asarray(result['square'])
            total=t if total is None else total+t;square=s if square is None else square+s;frames+=result['train_frames']
            progress=dict(shards_done=i+1,shards_total=len(tasks),clips_done=len(records),clips_total=len(rows))
            (a.output/'progress.json').write_text(json.dumps(progress));print(json.dumps(progress),flush=True)
    if len(records)!=len(rows) or frames==0:raise ValueError('Incomplete corpus')
    stats=a.output/'stats';stats.mkdir(exist_ok=True);mean=total/frames
    np.save(stats/'mean.npy',mean.astype(np.float32));np.save(stats/'std.npy',np.sqrt(np.maximum(0,square/frames-mean*mean)).astype(np.float32))
    catalog=a.output/'catalog.jsonl';catalog.write_text(''.join(json.dumps(r)+'\n' for r in records))
    manifest=dict(shard_clips=a.shard_clips,shard_count=len(tasks),planner_fps=25,tracker_policy_hz=50,complete=True,diagnostic=False,embodiment=a.embodiment,contract={'xml_sha256':digest(a.xml), **(FRAMES if a.embodiment=='sih2300' else {})},catalog_sha256=digest(catalog),stats_sha256={p.name:digest(p) for p in stats.iterdir()},counts=dict(Counter(r['split'] for r in records)),dual_feature_dim=len(total),stats_training_frames=frames,test_used=False,selection_sha256=digest(a.selection),preparation_identity=identity)
    temp=a.output/'manifest.tmp';temp.write_text(json.dumps(manifest,indent=2)+'\n');temp.replace(a.output/'manifest.json')

if __name__=='__main__':main()
