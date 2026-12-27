"""Generate a finite 25 FPS preview with the same adapter used for offline evaluation."""
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def category(vx, vy):
    if max(abs(vx), abs(vy)) < 0.025:
        return 'idle'
    if abs(vy) > abs(vx):
        return 'walk_left_medium' if vy > 0 else 'walk_right_medium'
    if vx < 0:
        return 'walk_backward_slow' if vx > -.5 else 'walk_backward_medium'
    if vx > 1.4:
        return 'jog_forward_medium'
    if abs(vy) > .2:
        return 'walk_forward_left_medium' if vy > 0 else 'walk_forward_right_medium'
    return 'walk_forward_slow' if vx < .5 else 'walk_forward_medium'


def generate(robot, vx, vy, runs, assets):
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation
    from .coordinates import FRAMES

    if not all(map(math.isfinite, (vx, vy))) or not (-2 <= vx <= 2 and -2 <= vy <= 2):
        raise ValueError('速度指令超出范围')
    base = runs.parent
    xml = json.loads((base/'datasets/bones-seed-25fps'/robot/'preparation.json').read_text())['xml']
    repo = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp)/'result'
        subprocess.run([sys.executable, str(repo/'tools/offline_generation.py'), '--robot', robot,
                        '--base', str(base), '--xml', xml, '--output', str(output), '--device', os.environ.get('OMEGA_STEER_DEVICE', 'cpu'),
                        '--condition-mode', 'sonic', '--category', category(vx, vy), '--command',
                        str(vx), str(vy), '--single-only', '--export-tracker-reference'],
                       cwd=repo, check=True, timeout=180, stdout=subprocess.DEVNULL)
        with np.load(output/'custom_single.npz') as f:
            positions = f['joints']
            rotations = f['world_body_rotations']
            names, parents = f['names'].tolist(), f['parents'].tolist()
            xml_hash = str(f['xml_sha256'])
    spec = next(name for name in json.loads((assets/'library.json').read_text())['assets'][robot]
                if 'appearance' in name and json.loads((assets/name).read_text())['xml_sha256'] == xml_hash)
    model = mujoco.MjModel.from_xml_path(xml)
    return pack_motion(robot, positions, rotations, names, parents, xml_hash, model, spec, f'vx {vx:g}, vy {vy:g}')

def pack_motion(robot, positions, rotations, names, parents, xml_hash, model, spec, label):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from .coordinates import FRAMES
    body_pos = np.zeros((len(positions), model.nbody, 3))
    body_rot = np.broadcast_to(np.eye(3), (*body_pos.shape[:2], 3, 3)).copy()
    for i in range(1, model.nbody):
        name = model.body(i).name
        if name in names:
            j = names.index(name)
            body_pos[:, i], body_rot[:, i] = positions[:, j], rotations[:, j]
        else:
            parent = model.body_parentid[i]
            body_pos[:, i] = body_pos[:, parent] + body_rot[:, parent] @ model.body_pos[i]
            body_rot[:, i] = body_rot[:, parent] @ Rotation.from_quat(model.body_quat[i][[1,2,3,0]]).as_matrix()
    quats = Rotation.from_matrix(body_rot.reshape(-1,3,3)).as_quat().reshape(*body_pos.shape[:2],4)[..., [3,0,1,2]]
    result = dict(robot=robot, fps=25, kind='generated', label=label, appearance=spec,
                  parents=parents, xml_sha256=xml_hash, positions=positions.round(6).tolist(),
                  body_positions=body_pos.round(6).tolist(), body_quaternions=quats.round(7).tolist())
    if robot == 'sih2300':
        result.update(FRAMES)
    return result
