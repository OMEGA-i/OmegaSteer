"""Publish a bounded 25 FPS source-motion preview using authoritative XML FK."""
import argparse
import json
from pathlib import Path
import hashlib
import mujoco as mj
import numpy as np
from .web_appearance import export_appearance, publish


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion', type=Path, required=True)
    p.add_argument('--xml', type=Path, required=True)
    p.add_argument('--robot', choices=['g1', 'a3', 'h2', 'sih2300'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--label', default='Source motion')
    p.add_argument('--start', type=int, default=0, help='Source frame offset')
    a = p.parse_args()
    model = mj.MjModel.from_xml_path(str(a.xml)); data = mj.MjData(model)
    with np.load(a.motion, allow_pickle=False) as source:
        if int(source['fps']) != 50:
            raise ValueError('Expected 50 Hz source')
        names = source['joint_names'].tolist()
        frames = source['state'][a.start:a.start+800:2].copy()
    if len(frames) < 2 or not np.isfinite(frames).all():
        raise ValueError('Invalid motion range')
    ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n) for n in names]
    if min(ids) < 1 or len(set(ids)) != model.njnt-1 or len(ids) != model.njnt-1:
        raise ValueError('Joint schema mismatch')
    meta = json.loads(a.motion.with_name('metadata.json').read_text())
    xml_hash = hashlib.sha256(a.xml.read_bytes()).hexdigest()
    if meta['xml_sha256'] != xml_hash or meta['quaternion'] != 'wxyz' or meta['velocity_frame'] != 'world':
        raise ValueError('Source/XML contract mismatch')
    from .coordinates import validate_coordinates, FRAMES
    validate_coordinates(a.robot, meta, xml_hash)
    if meta['motion_sha256'] != hashlib.sha256(a.motion.read_bytes()).hexdigest():
        raise ValueError('Source checksum mismatch')
    body_ids = sorted(set(int(x) for x in model.jnt_bodyid))
    parents = []
    for body in body_ids:
        parent = int(model.body_parentid[body])
        while parent and parent not in body_ids:
            parent = int(model.body_parentid[parent])
        parents.append(body_ids.index(parent) if parent else -1)
    positions = []; body_positions = []; body_quaternions = []
    for frame in frames:
        data.qpos[:] = model.qpos0; data.qpos[:7] = frame[:7]
        data.qpos[model.jnt_qposadr[ids]] = frame[13:13+len(ids)]
        mj.mj_kinematics(model, data)
        positions.append(data.xpos[body_ids].copy())
        body_positions.append(data.xpos.copy()); body_quaternions.append(data.xquat.copy())
    positions = np.asarray(positions)
    origin = positions[0, 0, :2].copy()
    positions[:, :, :2] -= origin
    body_positions = np.asarray(body_positions); body_positions[:, :, :2] -= origin
    a.output.mkdir(parents=True, exist_ok=True)
    key = a.robot+'-'+hashlib.sha256((str(a.motion)+str(a.start)).encode()).hexdigest()[:12]
    appearance, assets = export_appearance(model, a.robot, xml_hash, a.output)
    payload = dict(appearance=appearance, body_positions=body_positions.round(6).tolist(), body_quaternions=np.asarray(body_quaternions).round(7).tolist(), robot=a.robot, fps=25, kind='source', label=a.label, xml_sha256=xml_hash, parents=parents, positions=positions.round(6).tolist())
    if a.robot == 'sih2300':
        payload.update(FRAMES)
    publish(a.output / (key+'.json'), json.dumps(payload, separators=(',', ':')).encode())
    library_path = a.output/'library.json'
    library = json.loads(library_path.read_text()) if library_path.exists() else {'motions': []}
    existing = library.setdefault('assets', {}).get(a.robot, [])
    library['assets'][a.robot] = sorted(set(existing + assets))
    library['motions'] = [m for m in library['motions'] if m['id'] != key]
    library['motions'].append(dict(id=key, file=key+'.json', robot=a.robot, label=a.label, kind='source', frames=len(frames), fps=25))
    temp = library_path.with_suffix('.tmp'); temp.write_text(json.dumps(library, indent=2)); temp.replace(library_path)
    print(key)


if __name__ == '__main__':
    main()
