"""Full-window, ten-update smoke for the three Joystick training stages."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .pipeline import training_command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('features', 'xml', 'pretrained', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--embodiment', required=True)
    p.add_argument('--gpu', default='0')
    a = p.parse_args()
    uuid = subprocess.check_output(['nvidia-smi', '-i', a.gpu, '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
    clients = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True)
    if uuid in clients:
        raise RuntimeError('Selected GPU occupied')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
    a.output.mkdir(parents=True, exist_ok=False)
    reports = {}
    for stage in ('tokenizer', 'root', 'pose'):
        cmd = training_command(a.features.parent, a.output, a.xml, a.embodiment, stage, a.pretrained, diagnostic=True)
        cmd[cmd.index('--features') + 1] = str(a.features)
        print('Starting', stage, flush=True)
        with (a.output / f'{stage}.log').open('w') as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{stage} failed: inspect {a.output / (stage + ".log")}')
        import torch
        dest = a.output / 'capacity' / stage
        checkpoint = torch.load(dest / 'last.ckpt', map_location='cpu', weights_only=False, mmap=True)
        def finite(value):
            if torch.is_tensor(value):
                return bool(torch.isfinite(value).all())
            if isinstance(value, dict):
                return all(finite(v) for v in value.values())
            if isinstance(value, (list, tuple)):
                return all(finite(v) for v in value)
            return True
        assert checkpoint['global_step'] == 10
        assert finite(checkpoint['state_dict']) and finite(checkpoint['optimizer_states'])
        reports[stage] = {'step': 10, 'model_optimizer_finite': True}
        (a.output / 'summary.json').write_text(json.dumps(reports, indent=2))
        del checkpoint
        print(stage, 'passed', flush=True)


if __name__ == '__main__':
    main()
