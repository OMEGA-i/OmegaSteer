"""Publish OmegaPlayground's authored SIH skins as standalone browser assets.

OmegaPlayground is an explicit export-time reference only, never a web runtime dependency.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from omega_steer.web_appearance import publish


def export(playground, xml, output):
    source = playground / 'src/omega_playground/viewer/soma_skin.py'
    spec = importlib.util.spec_from_file_location('reference_soma_skin', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = mujoco.MjModel.from_xml_path(str(xml))
    state = mujoco.MjData(model)
    mujoco.mj_kinematics(model, state)
    names = [model.body(i).name for i in range(model.nbody)]
    xml_hash = hashlib.sha256(xml.read_bytes()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    published, appearances = [], {}
    for label, folder in [('ue4', 'ue4_mannequin'), ('ue5', 'ue5_manny')]:
        root = playground / 'artifacts/skins/soma23' / folder
        sums = json.loads((root / 'SHA256SUMS.json').read_text())
        for name, digest in sums.items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Skin checksum mismatch: {name}')
        data = np.load(root / 'skin.npz', allow_pickle=False)
        adapter = module.Soma23Palette(data, names, xml)
        # Same anatomical frame adjustment as OmegaPlayground SkinRig. The
        # published SOMA rest frames are identity (the export contract).
        rest = dict(zip(data['soma_names'].tolist(), data['soma_rest']))
        lateral = state.xpos[names.index('LeftArm')] - state.xpos[names.index('RightArm')]
        authored = rest['LeftArm'] - rest['RightArm']
        basis = Rotation.from_euler('z', np.arctan2(lateral[1], lateral[0]) - np.arctan2(authored[1], authored[0])).as_matrix()
        for name in rest:
            a = rest[name] - rest['Hips']
            b = state.xpos[names.index(name)] - state.xpos[names.index('Hips')]
            if np.linalg.norm(b - basis @ a) > .03:
                raise ValueError(f'Skin rest skeleton differs: {name}')
        adjust = np.stack([state.xmat[i].reshape(3, 3).T @ basis for i in range(model.nbody)])
        prefix = f'sih2300-{label}-{xml_hash[:12]}'
        def write(name, content):
            publish(output / name, content)
            published.append(name)
            return name
        slots = []
        for slot in range(int(data['slots'])):
            attributes = {}
            for key in ('points', 'normals', 'joints', 'weights', 'indices', 'uv'):
                array = data[f's{slot}_{key}']
                if key in ('weights', 'joints'):
                    if array.shape[1] > 8:
                        raise ValueError('At most eight skin influences supported')
                    array = np.pad(array, ((0, 0), (0, 8-array.shape[1])))
                dtype = '<u4' if key in ('joints', 'indices') else '<f4'
                attributes[key] = {'file': write(f'{prefix}-{slot}-{key}.bin', array.astype(dtype).tobytes()), 'shape': list(array.shape)}
            texture = write(f'{prefix}-{slot}-basecolor.png', (root / f'basecolor_{slot}.png').read_bytes())
            slots.append({'attributes': attributes, 'texture': texture})
        sole = adapter.sole
        payload = dict(robot='sih2300', xml_sha256=xml_hash, body_count=model.nbody,
            bind=adapter.bind.tolist(), parents=adapter.parents.tolist(), calibration=adapter.calibration.tolist(),
            owners=[names.index(adapter.mapping[n]) if n in adapter.mapping else -1 for n in adapter.names],
            root=adapter.root, hips=names.index('Hips'), root_offset=adapter.root_offset.tolist(),
            adjust=adjust.tolist(), slots=slots,
            sole=dict(corners=sole.corners.tolist(), owners=sole.owners.tolist(),
                      joints=sole.joints.tolist(), weighted_points=sole.weighted_points.tolist()),
            provenance=dict(mapper_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), skin_sha256=sums['skin.npz']))
        appearances[label] = write(f'{prefix}.json', json.dumps(payload, allow_nan=False).encode())
    library_path = output / 'library.json'
    library = json.loads(library_path.read_text()) if library_path.exists() else {'motions': [], 'assets': {}}
    library.setdefault('assets', {}).setdefault('sih2300', []).extend(published)
    library['assets']['sih2300'] = sorted(set(library['assets']['sih2300']))
    library.setdefault('appearances', {})['sih2300'] = appearances
    publish(library_path, json.dumps(library, indent=2).encode())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('playground', 'xml', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    export(args.playground, args.xml, args.output)
