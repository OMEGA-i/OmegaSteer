import mujoco as mj
import numpy as np

from omega_steer.representation import _motion_model, full_body_motion


def test_cached_history_matches_forward_and_reloads_changed_xml(tmp_path):
    xml = tmp_path / "robot.xml"
    source = '''<mujoco><worldbody><body pos="0 0 1"><freejoint/>
    <geom type="sphere" size=".1"/><body pos="0 .2 0">
    <joint name="a" axis="1 0 0"/><geom type="capsule" size=".04 .2"/>
    <body pos=".1 0 -.3"><joint name="b" axis="0 1 0"/>
    <geom type="sphere" size=".07"/></body></body></body></worldbody></mujoco>'''
    xml.write_text(source)
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    states = np.zeros((12, 17))
    rng = np.random.default_rng(42)
    states[:, :3] = rng.normal(size=(12, 3))
    states[:, 3:7] = rng.normal(size=(12, 4))
    states[:, 3:7] /= np.linalg.norm(states[:, 3:7], axis=1, keepdims=True)
    states[:, 13:15] = rng.uniform(-1, 1, (12, 2))
    names = ["b", "a"]
    addresses = [model.joint(name).qposadr[0] for name in names]
    expected_pos, expected_rot = [], []
    for state in states:
        data.qpos[:] = model.qpos0
        data.qpos[:7] = state[:7]
        data.qpos[addresses] = state[13:15]
        mj.mj_forward(model, data)
        expected_pos.append(data.xpos[1:].copy())
        expected_rot.append(data.xmat[1:].reshape(-1, 3, 3).copy())
    _motion_model.cache_clear()
    positions, rotations = full_body_motion(xml, states, names)
    np.testing.assert_allclose(positions, expected_pos, atol=1e-7)
    np.testing.assert_allclose(rotations, expected_rot, atol=1e-7)
    again, _ = full_body_motion(xml, states, names)
    np.testing.assert_array_equal(again, positions)
    assert _motion_model.cache_info().misses == 1
    assert _motion_model.cache_info().hits == 1
    xml.write_text(source.replace('pos="0 .2 0"', 'pos="0 .4 0"'))
    changed, _ = full_body_motion(xml, states, names)
    assert _motion_model.cache_info().misses == 2
    assert not np.allclose(changed, positions)
