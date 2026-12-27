"""One exclusive GPU, one independent robot, preparation and three training stages."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def save(path, value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def training_command(base, run, xml, embodiment, stage, pretrained, *, diagnostic=False, features=None):
    target=run/('capacity' if diagnostic else '')/stage
    batch=4096 if stage=='tokenizer' else 2048
    cmd=[sys.executable,'-m','omega_steer.train','--features',str(features or base/'full_features'),
         '--xml',str(xml),'--embodiment',embodiment,'--stage',stage,'--output',str(target),
         '--pretrained',str(pretrained/f'{stage}.ckpt'),'--full-training','--preset','official',
         '--quantizer','fsq','--precision','32-true','--seed','7','--sampling','gpu-native',
         '--steps','200000','--schedule-steps','200000','--stop-at-step','100000',
         '--batch-size',str(batch),'--window-batch-size',str(batch*2),
         '--accumulate-grad-batches','1','--workers',('8' if stage=='tokenizer' else '4'),'--batches-per-epoch','1000',
         '--validation-every','5000','--condition-warmup-steps','20000']
    if stage=='tokenizer':cmd+=['--compute-reuse','--window-loading']
    if diagnostic:
        cmd[cmd.index('--steps')+1]='10';cmd[cmd.index('--stop-at-step')+1]='10'
        cmd+=['--diagnostic','--diagnostic-max-window','--diagnostic-validation','--validation-batches','1']
    if stage=='pose':cmd+=['--tokenizer',str(run/('capacity' if diagnostic else '')/'tokenizer/last.ckpt')]
    if (target/'last.ckpt').exists():cmd+=['--resume',str(target/'last.ckpt')]
    return cmd


def main():
    p=argparse.ArgumentParser()
    for key in ('base','xml','selection','split-reference','pretrained','key-file'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--embodiment',choices=('g1','a3','h2','sih2300'),required=True)
    p.add_argument('--gpu',required=True)
    p.add_argument('--features',type=Path,help='Existing immutable prepared dataset; skip export')
    a=p.parse_args();a.base.mkdir(parents=True,exist_ok=True)
    lock=(a.base/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run=a.base/'fsq100k_25fps';run.mkdir(exist_ok=True)
    if (run/'user_stopped.json').exists():raise RuntimeError('Run stopped by user')
    uuid=subprocess.check_output(['nvidia-smi','-i',a.gpu,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    os.environ['CUDA_VISIBLE_DEVICES']=uuid;os.environ.setdefault('PYTORCH_ALLOC_CONF','expandable_segments:True')
    import tempfile
    os.environ['TMPDIR']=tempfile.mkdtemp(prefix='omega-steer-',dir='/tmp')
    from .selection import sha256
    binding={'embodiment':a.embodiment,'xml_sha256':sha256(a.xml),'selection_sha256':sha256(a.selection),
             'split_reference_sha256':sha256(a.split_reference),'planner_fps':25,'tracker_hz':50,
             'features':str(a.features.resolve()) if a.features else None,
             'feature_manifest_sha256':sha256(a.features/'manifest.json') if a.features else None,
             'gpu_uuid':uuid,'stop_steps':100000,'scheduler_horizon':200000}
    if (run/'plan.json').exists() and json.loads((run/'plan.json').read_text())!=binding:raise ValueError('Run identity changed')
    save(run/'plan.json',binding)
    def status(phase,**extra):save(run/'status.json',dict(phase=phase,time=time.time(),**extra))
    def execute(cmd,logname):
        with (run/logname).open('a') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    def idle():
        clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        if any(row.split(',')[0].strip()==uuid for row in clients.splitlines()):raise RuntimeError('Assigned GPU occupied; do not interfere')
    try:
        status('source_checks')
        from .audit import inspect_clip
        import mujoco as mj
        model=mj.MjModel.from_xml_path(str(a.xml));samples={}
        for row in sorted(map(json.loads,a.selection.read_text().splitlines()),key=lambda r:r['sequence']):
            if row['split']=='train':samples.setdefault(row['sequence'].split('/')[0],Path(row['motion']))
        reports=[inspect_clip(x,model,binding['xml_sha256']) for x in list(samples.values())[:16]]
        save(run/'source_audit.json',reports)
        for i,path in enumerate(list(samples.values())[:3]):
            execute([sys.executable,'-m','omega_steer.smoke','--xml',str(a.xml),'--motion',str(path),'--output',str(run/f'roundtrip_{i}.json'),'--embodiment',a.embodiment],'preflight.log')
        if a.features is None:
            status('preparing_25fps_features')
            execute([sys.executable,'-u','-m','omega_steer.prepare','--xml',str(a.xml),'--selection',str(a.selection),
                 '--split-reference',str(a.split_reference),'--output',str(a.base/'full_features'),'--workers','6','--embodiment',a.embodiment],'preparation.log')
        def verify_initialization(stage):
            status('verifying_initialization',stage=stage)
            execute([sys.executable,'-m','omega_steer.fetch_pretrained','--output',str(a.pretrained),'--stage',stage],'pretrained.log')
        for stage in ('tokenizer','root','pose'):
            done=run/'capacity'/stage/'completed.json'
            if done.exists():
                if json.loads(done.read_text())['global_step']!=10:raise RuntimeError('Invalid capacity receipt')
                continue
            verify_initialization(stage)
            idle();status('capacity_check',stage=stage)
            execute(training_command(a.base,run,a.xml,a.embodiment,stage,a.pretrained,diagnostic=True,features=a.features),f'capacity_{stage}.log')
        save(run/'capacity_passed.json',{'updates_per_stage':10,'time':time.time()})
        for stage in ('tokenizer','root','pose'):
            dest=run/stage;done=dest/'completed.json'
            if not done.exists():
                if (dest/'failed.json').exists():raise RuntimeError('Diagnose previous stage failure before resume')
                verify_initialization(stage)
                idle();status('training',stage=stage)
                with (run/f'{stage}_swanlab.log').open('a') as cloud:
                    sync=subprocess.Popen([sys.executable,'-m','omega_steer.swanlab_sync','--run',str(dest),'--key-file',str(a.key_file),'--unlimited'],stdout=cloud,stderr=subprocess.STDOUT)
                    try:
                        time.sleep(3)
                        if sync.poll() is not None:raise RuntimeError('SwanLab login failed')
                        execute(training_command(a.base,run,a.xml,a.embodiment,stage,a.pretrained,features=a.features),f'{stage}.log')
                        if sync.wait(timeout=300):raise RuntimeError('Cloud sync failed')
                    finally:
                        if sync.poll() is None:sync.terminate();sync.wait(timeout=30)
            if json.loads(done.read_text())['global_step']!=100000:raise RuntimeError('Unexpected stage stop')
            if stage=='tokenizer':
                status('tokenizer_reconstruction_gate')
                # Gate resolves official initialization below the embodiment base.
                link=a.base/'pretrained'
                if not link.exists():link.symlink_to(a.pretrained.resolve())
                execute([sys.executable,'-m','omega_steer.fsq_gate','--base',str(a.base),'--xml',str(a.xml),
                         '--features',str(a.features or a.base/'full_features'),'--embodiment',a.embodiment,'--checkpoint',str(dest/'last.ckpt'),'--output',str(dest/'gate')],'gate.log')
                if not json.loads((dest/'gate/gate.json').read_text())['passed']:raise RuntimeError('Reconstruction gate failed')
        status('optimization_finished')
    except Exception as exc:
        status('failed',error=str(exc));raise

if __name__=='__main__':main()
