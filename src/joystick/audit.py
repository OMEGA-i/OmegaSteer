"""Read-only SuperMimicKit contract/FK audit; never launches training."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import mujoco as mj


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect_clip(path, model, xml_hash):
    meta = json.loads(path.with_name('metadata.json').read_text())
    if meta['xml_sha256'] != xml_hash or meta['quaternion'] != 'wxyz':
        raise ValueError(f'XML/quaternion contract mismatch: {path}')
    if digest(path) != meta['motion_sha256']:
        raise ValueError(f'Incomplete or changed publication: {path}')
    with np.load(path, allow_pickle=False) as clip:
        state = clip['state']
        names = clip['joint_names'].tolist()
        bodies = clip['body_names'].tolist()
        fps = int(clip['fps'])
    joints = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n) for n in names]
    bids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, n) for n in bodies]
    if min(joints + bids) < 0 or len(set(names)) != model.njnt-1:
        raise ValueError('Missing/duplicate names')
    if state.shape[1] != 13 + 2*len(names) + 13*len(bodies) or not np.isfinite(state).all():
        raise ValueError('Invalid exported states')
    data = mj.MjData(model)
    errors = []
    rot_errors = []
    for frame in sorted(set(np.linspace(0, len(state)-1, 9).astype(int))):
        row = state[frame]
        data.qpos[:] = model.qpos0
        data.qpos[:7] = row[:7]
        data.qpos[model.jnt_qposadr[joints]] = row[13:13+len(names)]
        mj.mj_forward(model, data)
        saved = row[13+2*len(names):].reshape(-1, 13)
        errors.append(float(np.max(np.linalg.norm(data.xpos[bids]-saved[:, :3], axis=-1))))
        rot_errors.append(float(np.max(1-np.abs(np.sum(data.xquat[bids]*saved[:, 3:7], axis=-1)))))
    if max(errors) > 1e-4 or max(rot_errors) > 1e-5:
        raise ValueError(f'FK contract failed: {path}: {errors}, {rot_errors}')
    return dict(path=str(path), frames=len(state), fps=fps, joint_names=names,
                body_names=bodies, max_fk_error_m=max(errors), max_quat_error=max(rot_errors))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--xml', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--samples', type=int, default=16)
    p.add_argument('--embodiment',choices=('g1','a3','h2','sih2300'),required=True)
    a = p.parse_args()
    manifest = json.loads((a.dataset/'manifest.json').read_text())
    model = mj.MjModel.from_xml_path(str(a.xml))
    # Bounded sample across source-date directories, avoiding a full FUSE scan.
    paths = []
    folders = sorted((a.dataset/'motions'/a.embodiment).iterdir())
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in folder.glob('*/motion.npz'):
            if path.with_name('metadata.json').exists():
                paths.append(path)
                break
        if len(paths) >= a.samples:
            break
    if not paths:
        raise ValueError('No atomically published samples')
    sha = digest(a.xml)
    results = [inspect_clip(path, model, sha) for path in paths]
    report = dict(xml=str(a.xml), xml_sha256=sha, nq=model.nq, nv=model.nv,
                  bodies=model.nbody-1, sample_count=len(results), samples=results,
                  dataset_status=manifest.get('status'), expected_per_robot=manifest.get('expected_per_robot'),
                  full_training_ready=False, training_blocker='Full immutable dataset/split and planner adapter not yet validated',
                  checks='Named joint reconstruction against exported tracked-body FK, including middle and final frames')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'samples'}))

if __name__ == '__main__':
    main()
