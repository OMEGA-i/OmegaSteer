"""Start Pose independently after the frozen tokenizer reconstruction gate."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from omega_steer.pipeline import save, training_command
from omega_steer.selection import sha256


def main():
    p = argparse.ArgumentParser()
    for key in ('base', 'xml', 'features', 'pretrained', 'key-file'):
        p.add_argument('--' + key, required=True, type=Path)
    a = p.parse_args()
    run = a.base / 'fsq100k_25fps'
    lock = (run / 'pose.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads((run / 'plan.json').read_text())
    assert sha256(a.xml) == plan['xml_sha256']
    assert sha256(a.features / 'manifest.json') == plan['feature_manifest_sha256']
    done = json.loads((run / 'tokenizer/completed.json').read_text())
    gate = json.loads((run / 'tokenizer/gate/gate.json').read_text())
    assert done['global_step'] == gate['step'] == 100000 and gate['passed']
    assert sha256(run / 'tokenizer/last.ckpt') == done['checkpoint_sha256']
    dest = run / 'pose'
    assert not (dest / 'completed.json').exists() and not (dest / 'failed.json').exists()
    assert not (run / 'user_stopped.json').exists()
    assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
    os.environ['TMPDIR'] = tempfile.mkdtemp(prefix='omega-steer-pose-')
    save(run / 'pose_dispatch.json', dict(host=os.uname().nodename, time=time.time(), tokenizer_sha256=done['checkpoint_sha256']))
    with (run / 'pose.log').open('a') as log, (run / 'pose_swanlab.log').open('a') as cloud:
        sync = subprocess.Popen([sys.executable, '-m', 'omega_steer.swanlab_sync', '--run', str(dest), '--key-file', str(a.key_file), '--unlimited'], stdout=cloud, stderr=subprocess.STDOUT)
        try:
            time.sleep(3)
            if sync.poll() is not None:
                raise RuntimeError('SwanLab startup failed')
            subprocess.run(training_command(a.base, run, a.xml, 'sih2300', 'pose', a.pretrained, features=a.features), stdout=log, stderr=subprocess.STDOUT, check=True)
            if sync.wait(timeout=300):
                raise RuntimeError('SwanLab completion failed')
        finally:
            if sync.poll() is None:
                sync.terminate()
                sync.wait(timeout=30)


if __name__ == '__main__':
    main()
