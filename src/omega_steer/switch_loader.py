"""Apply a tested input-only optimization at each run's first saved checkpoint."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path,required=True)
    a=p.parse_args()
    lock=(a.runs/'loader_switch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dispatch=json.loads((a.runs/'dispatch_fsq.json').read_text())
    pending=dispatch['processes'][:]
    while pending:
        for row in pending[:]:
            base=Path(row['base']);run=base/'fsq100k_25fps';stage=run/'tokenizer'
            receipt=stage/'loader_switch.json'
            if receipt.exists():pending.remove(row);continue
            ck=stage/'last.ckpt'
            if not ck.exists():continue
            stat=ck.stat()
            if time.time()-stat.st_mtime<10:continue
            import torch
            torch.set_num_threads(1)
            checkpoint=torch.load(ck,map_location='cpu',weights_only=False,mmap=True)
            step=checkpoint['global_step']
            if step<1000:continue
            def finite(v):
                if torch.is_tensor(v):return bool(torch.isfinite(v).all())
                if isinstance(v,dict):return all(finite(x) for x in v.values())
                if isinstance(v,(tuple,list)):return all(finite(x) for x in v)
                return True
            if not finite(checkpoint['state_dict']) or not finite(checkpoint['optimizer_states']):
                raise RuntimeError('Unhealthy checkpoint; do not restart')
            if ck.stat().st_mtime_ns!=stat.st_mtime_ns:continue
            del checkpoint
            pid=row['pid'];cmd=Path(f'/proc/{pid}/cmdline').read_bytes().decode().rstrip('\0').split('\0')
            if 'omega_steer.pipeline' not in cmd or str(base) not in cmd or os.getpgid(pid)!=pid:
                raise RuntimeError('Pipeline process identity changed')
            os.killpg(pid,signal.SIGTERM)
            for _ in range(100):
                active = False
                for stat_file in Path('/proc').glob('[0-9]*/stat'):
                    try:
                        fields = stat_file.read_text().rsplit(')', 1)[1].split()
                        if fields[0] != 'Z' and int(fields[2]) == pid:active = True
                    except (FileNotFoundError, PermissionError, ProcessLookupError):pass
                if not active:break
                time.sleep(.1)
            else:raise RuntimeError('Previous process group remains; do not duplicate')
            env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            with (base/'pipeline.log').open('a') as log:
                process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,env=env)
            receipt.write_text(json.dumps(dict(resumed_from_step=step,old_pid=pid,new_pid=process.pid,optimization='mmap cache128; tokenizer workers8',time=time.time()),indent=2))
            row['pid']=process.pid
            (a.runs/'dispatch_fsq.json').write_text(json.dumps(dispatch,indent=2))
            pending.remove(row)
            print(row['embodiment'],step,process.pid,flush=True)
        time.sleep(5)

if __name__=='__main__':main()
