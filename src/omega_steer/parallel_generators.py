"""Run root and pose independently on two GPUs within an existing run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from .pipeline import save, training_command
from .selection import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'xml', 'features', 'pretrained', 'key-file'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--embodiment', required=True)
    p.add_argument('--root-gpu', required=True)
    p.add_argument('--pose-gpu', required=True)
    a = p.parse_args()
    lock = (a.base / 'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    run = a.base / 'fsq100k_25fps'
    if (run / 'user_stopped.json').exists():
        raise RuntimeError('Run stopped by user')
    plan = json.loads((run / 'plan.json').read_text())
    if (plan['embodiment'] != a.embodiment or plan['xml_sha256'] != sha256(a.xml)
            or plan['feature_manifest_sha256'] != sha256(a.features / 'manifest.json')):
        raise ValueError('Run data/model identity changed')
    done = json.loads((run / 'tokenizer/completed.json').read_text())
    gate = json.loads((run / 'tokenizer/gate/gate.json').read_text())
    if (done['global_step'] != 100000 or not gate['passed'] or gate['step'] != 100000
            or sha256(run / 'tokenizer/last.ckpt') != done['checkpoint_sha256']):
        raise ValueError('Final tokenizer and reconstruction gate required')
    uuids = {stage: subprocess.check_output(
        ['nvidia-smi', '-i', gpu, '--query-gpu=uuid', '--format=csv,noheader'],
        text=True).strip() for stage, gpu in [('root', a.root_gpu), ('pose', a.pose_gpu)]}
    if len(set(uuids.values())) != 2:
        raise ValueError('Root and pose require distinct GPUs')
    def idle(uuid):
        clients = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True)
        if uuid in clients.splitlines():
            raise RuntimeError('Assigned GPU occupied')
    for uuid in uuids.values():
        idle(uuid)
    save(run / 'parallel_dispatch.json', dict(host=os.uname().nodename, gpus=uuids,
         features=str(a.features), time=time.time(), tokenizer_sha256=done['checkpoint_sha256']))
    save(run / 'status.json', dict(phase='parallel_training', stages=['root', 'pose'], time=time.time()))

    def stage_run(stage):
        dest = run / stage
        receipt = dest / 'completed.json'
        if receipt.exists():
            if json.loads(receipt.read_text())['global_step'] != 100000:
                raise ValueError('Unexpected completed step')
            return
        if (dest / 'failed.json').exists():
            raise RuntimeError(f'Diagnose {stage} failure before resume')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuids[stage],
                   TMPDIR=tempfile.mkdtemp(prefix=f'omega-steer-{stage}-', dir='/tmp'))
        env.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
        with (run / f'{stage}.log').open('a') as log:
            subprocess.run([sys.executable, '-m', 'omega_steer.fetch_pretrained', '--output',
                            str(a.pretrained), '--stage', stage], env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
            idle(uuids[stage])
            with (run / f'{stage}_swanlab.log').open('a') as cloud:
                sync = subprocess.Popen([sys.executable, '-m', 'omega_steer.swanlab_sync',
                    '--run', str(dest), '--key-file', str(a.key_file), '--unlimited'],
                    env=env, stdout=cloud, stderr=subprocess.STDOUT)
                try:
                    time.sleep(3)
                    if sync.poll() is not None:
                        raise RuntimeError(f'{stage} cloud sync failed')
                    subprocess.run(training_command(a.base, run, a.xml, a.embodiment,
                        stage, a.pretrained, features=a.features), env=env,
                        stdout=log, stderr=subprocess.STDOUT, check=True)
                    if sync.wait(timeout=300):
                        raise RuntimeError(f'{stage} cloud completion failed')
                    if json.loads(receipt.read_text())['global_step'] != 100000:
                        raise ValueError('Unexpected stage stop')
                finally:
                    if sync.poll() is None:
                        sync.terminate()
                        sync.wait(timeout=30)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(stage_run, stage) for stage in ('root', 'pose')]
        errors = []
        for future in futures:
            try:
                future.result()
            except Exception as exc:
                errors.append(str(exc))
    save(run / 'status.json', dict(phase='failed' if errors else 'optimization_finished',
                                  errors=errors, time=time.time()))
    if errors:
        raise RuntimeError('; '.join(errors))


if __name__ == '__main__':
    main()
