"""Resume an existing stage on an idle GPU without changing its run identity."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from omega_steer.pipeline import save, training_command
from omega_steer.selection import sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--robot', required=True)
    p.add_argument('--run', type=Path, help='Existing run directory when its folder differs from embodiment')
    p.add_argument('--xml', type=Path, required=True)
    p.add_argument('--stage', choices=['root', 'pose'], required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--key-file', type=Path, required=True)
    a = p.parse_args()
    run = a.run or a.base / 'runs' / a.robot / 'fsq100k_25fps'
    dest = run / a.stage
    lock = (run.parent / 'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run / 'user_stopped.json').exists() or (dest / 'failed.json').exists():
        raise RuntimeError('Stopped/failed run requires diagnosis')
    if (dest / 'completed.json').exists():
        raise RuntimeError('Stage already completed')
    plan = json.loads((run / 'plan.json').read_text())
    if plan['embodiment'] != a.robot:
        raise ValueError('Run embodiment mismatch')
    xml = a.xml
    features = Path(plan['features'])
    assert sha256(xml) == plan['xml_sha256']
    assert sha256(features / 'manifest.json') == plan['feature_manifest_sha256']
    uuid = subprocess.check_output(['nvidia-smi', '-i', a.gpu, '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
    memory = int(subprocess.check_output(['nvidia-smi', '-i', uuid, '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
    clients = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True)
    if memory > 100 or uuid in clients:
        raise RuntimeError('GPU is occupied')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
    os.environ['TMPDIR'] = tempfile.mkdtemp(prefix='omega-steer-')
    import torch
    torch.set_num_threads(4)
    ckpt = dest / 'last.ckpt'
    before = ckpt.stat()
    checkpoint = torch.load(ckpt, map_location='cpu', weights_only=False, mmap=True)
    def finite(obj):
        if isinstance(obj, torch.Tensor):
            return not obj.is_floating_point() or bool(torch.isfinite(obj).all())
        if isinstance(obj, dict):
            return all(finite(v) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return all(finite(v) for v in obj)
        return True
    assert finite(checkpoint['state_dict']) and finite(checkpoint['optimizer_states'])
    assert 0 < checkpoint['global_step'] < 100000
    receipt = dict(time=time.time(), host=socket.gethostname(), gpu_uuid=uuid,
                   global_step=checkpoint['global_step'], checkpoint_sha256=sha256(ckpt),
                   swanlab=json.loads((dest / 'swanlab_sync.json').read_text()), finite=True)
    after = ckpt.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    del checkpoint
    save(dest / time.strftime('migration_%Y%m%dT%H%M%SZ.json', time.gmtime()), receipt)
    cmd = training_command(run.parent, run, xml, a.robot, a.stage, a.base / 'pretrained', features=features)
    print(json.dumps(dict(step=receipt['global_step'], command=cmd)), flush=True)
    with (run / f'{a.stage}_swanlab.log').open('a') as cloud, (run / f'{a.stage}.log').open('a') as log:
        sync = subprocess.Popen([sys.executable, '-m', 'omega_steer.swanlab_sync', '--run', str(dest), '--key-file', str(a.key_file), '--unlimited'], stdout=cloud, stderr=subprocess.STDOUT)
        try:
            time.sleep(3)
            if sync.poll() is not None:
                raise RuntimeError('Cloud sync exited')
            save(run / 'status.json', dict(phase='training', stage=a.stage, host=socket.gethostname(), time=time.time()))
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            if sync.wait(timeout=300):
                raise RuntimeError('Cloud sync failed')
            if all((run / s / 'completed.json').exists() for s in ['tokenizer', 'root', 'pose']):
                save(run / 'status.json', dict(phase='optimization_finished', time=time.time()))
        finally:
            if sync.poll() is None:
                sync.terminate()
                sync.wait(timeout=30)


if __name__ == '__main__':
    main()
