"""Wait for a fresh feature export, verify its local copy, then run training."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser()
    for name in ('source', 'local', 'base', 'xml', 'pretrained', 'key-file'):
        p.add_argument('--' + name, required=True, type=Path)
    a = p.parse_args()
    a.base.mkdir(parents=True, exist_ok=True)
    lock = (a.base / 'reexport_training.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def status(phase, **extra):
        (a.base / 'deployment.json').write_text(json.dumps(dict(phase=phase, time=time.time(), **extra), indent=2))
    status('waiting_for_export')
    while not (a.source / 'manifest.json').exists():
        time.sleep(30)
    manifest = json.loads((a.source / 'manifest.json').read_text())
    assert manifest['complete'] and manifest['planner_fps'] == 25
    assert manifest['contract']['xml_sha256'] == sha(a.xml)
    assert manifest['counts'] == {'train': 93109, 'validation': 11673}
    status('copying_and_verifying')
    a.local.mkdir(parents=True, exist_ok=True)
    files = [a.source / n for n in ('manifest.json', 'catalog.jsonl', 'selection.jsonl', 'split_reference.jsonl')]
    files += sorted(a.source.glob('shard_*.npy')) + sorted((a.source / 'stats').glob('*.npy'))
    assert len(list(a.source.glob('shard_*.npy'))) == manifest['shard_count']
    hashes = {}
    for source in files:
        rel = source.relative_to(a.source)
        dest = a.local / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        digest = sha(source)
        if not dest.exists() or sha(dest) != digest:
            tmp = dest.with_suffix(dest.suffix + '.copying')
            shutil.copyfile(source, tmp)
            assert sha(tmp) == digest
            tmp.replace(dest)
        hashes[str(rel)] = digest
    assert hashes['catalog.jsonl'] == manifest['catalog_sha256']
    for name, digest in manifest['stats_sha256'].items():
        assert hashes['stats/' + name] == digest
    (a.base / 'data_verified.json').write_text(json.dumps(hashes, indent=2))
    status('waiting_for_free_gpu')
    while subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip():
        time.sleep(30)
    cmd = [sys.executable, '-u', '-m', 'omega_steer.pipeline', '--base', str(a.base),
           '--xml', str(a.xml), '--selection', str(a.local / 'selection.jsonl'),
           '--split-reference', str(a.local / 'split_reference.jsonl'), '--features', str(a.local),
           '--pretrained', str(a.pretrained), '--key-file', str(a.key_file), '--embodiment', 'sih2300', '--gpu', '0']
    status('pipeline_running')
    result = subprocess.run(cmd)
    status('pipeline_finished' if result.returncode == 0 else 'pipeline_failed', exit_code=result.returncode)
    sys.exit(result.returncode)


if __name__ == '__main__':
    main()
