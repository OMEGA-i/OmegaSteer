"""Export MuJoCo-compiled robot visual geoms; mesh recentering stays in geom transforms."""
import gzip
import json
from pathlib import Path
import numpy as np
import mujoco as mj


def publish(path, content):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(content); tmp.replace(path)
    compressed = path.with_suffix(path.suffix + '.gz')
    tmp = compressed.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(content, mtime=0)); tmp.replace(compressed)


def export_appearance(model, robot, xml_hash, output):
    output = Path(output)
    visual = [i for i in range(model.ngeom) if model.geom_bodyid[i] > 0
              and model.geom_contype[i] == 0 and model.geom_conaffinity[i] == 0
              and model.geom_rgba[i, 3] > 0]
    # SIH has no separate visual layer: render its authoritative physical geometry.
    ids = visual or [i for i in range(model.ngeom) if model.geom_bodyid[i] > 0 and model.geom_rgba[i, 3] > 0]
    meshes = {}; geoms = []; files = []
    for i in ids:
        kind = int(model.geom_type[i]); mat = int(model.geom_matid[i])
        rgba = model.geom_rgba[i].copy()
        if mat >= 0 and np.allclose(rgba, [.5, .5, .5, 1]):
            rgba = model.mat_rgba[mat].copy()
        entry = dict(body=int(model.geom_bodyid[i]), type=kind,
                     position=model.geom_pos[i].tolist(), quaternion=model.geom_quat[i].tolist(),
                     size=model.geom_size[i].tolist(), rgba=rgba.tolist(),
                     specular=float(model.mat_specular[mat]) if mat >= 0 else .4,
                     shininess=float(model.mat_shininess[mat]) if mat >= 0 else .25)
        if kind == int(mj.mjtGeom.mjGEOM_MESH):
            mesh = int(model.geom_dataid[i]); key = str(mesh); entry['mesh'] = key
            if key not in meshes:
                va = int(model.mesh_vertadr[mesh]); vn = int(model.mesh_vertnum[mesh])
                fa = int(model.mesh_faceadr[mesh]); fn = int(model.mesh_facenum[mesh])
                vertices = model.mesh_vert[va:va+vn].astype('<f4')
                faces = model.mesh_face[fa:fa+fn].astype('<u4')
                if faces.max() >= vn:
                    raise ValueError('Mesh index outside vertex array')
                content = vertices.tobytes() + faces.tobytes()
                import hashlib
                name = f'{robot}-mesh-{hashlib.sha256(content).hexdigest()[:16]}.bin'
                if not (output/name).exists():
                    publish(output/name, content)
                files.append(name)
                meshes[key] = dict(file=name, vertices=vn, faces=fn)
        elif kind not in [2, 3, 4, 5, 6]:
            raise ValueError(f'Unsupported robot geom type {kind}')
        geoms.append(entry)
    result = dict(robot=robot, xml_sha256=xml_hash, body_count=model.nbody,
                  geoms=geoms, meshes=meshes, visual_layer=bool(visual))
    import hashlib
    content = json.dumps(result, separators=(',', ':')).encode()
    name = f'{robot}-appearance-{hashlib.sha256(content).hexdigest()[:16]}.json'
    publish(output/name, content)
    return name, files+[name]
