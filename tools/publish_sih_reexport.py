"""Publish a completed replacement without exposing partially written shards."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

p = argparse.ArgumentParser()
p.add_argument('--staging', type=Path, required=True)
p.add_argument('--target', type=Path, required=True)
p.add_argument('--export-pid', type=int, required=True)
a = p.parse_args()
from omega_steer.coordinates import SIH_XML, validate_coordinates

while not (a.staging / 'manifest.json').exists():
    if not Path(f'/proc/{a.export_pid}').exists():
        raise RuntimeError('Exporter exited without a complete manifest; old data retained')
    time.sleep(30)
m = json.loads((a.staging / 'manifest.json').read_text())
assert m['complete'] and not m['diagnostic']
validate_coordinates('sih2300', m['contract'], SIH_XML)
old = json.loads((a.target / 'manifest.json').read_text())
assert m['counts'] == old['counts']
for name, digest in m['stats_sha256'].items():
    assert hashlib.sha256((a.staging / 'stats' / name).read_bytes()).hexdigest() == digest
rows = [json.loads(x) for x in (a.staging / 'catalog.jsonl').read_text().splitlines()]
assert len(rows) == sum(m['counts'].values())
for row in rows:
    assert (a.staging / row['feature_file']).is_file()
for proc in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        cmd = proc.read_bytes()
    except OSError:
        continue
    if b'omega_steer.train' in cmd and str(a.target).encode() in cmd:
        raise RuntimeError('Training still consumes old target; refusing replacement')
backup = a.target.with_name(a.target.name + '-obsolete-replacing')
assert not backup.exists()
a.target.rename(backup)
try:
    a.staging.rename(a.target)
except BaseException:
    backup.rename(a.target)
    raise
receipt = dict(time=time.time(), old_manifest=old, new_manifest=m,
               reason='User requested replacement of obsolete SIH2300 25 FPS data')
(a.target.parent / 'sih2300_replacement_receipt.json').write_text(json.dumps(receipt, indent=2))
shutil.rmtree(backup)
print('Replacement complete; obsolete feature directory removed', flush=True)
