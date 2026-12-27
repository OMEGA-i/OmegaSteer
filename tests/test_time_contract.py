import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from omega_steer.resampling import downsample_training,sample_qpos

def test_exact_50_to_25_and_physical_time():
    source=np.arange(201)[:,None]*np.ones((1,8))
    np.testing.assert_array_equal(downsample_training(source,50),source[::2])
    t=np.arange(26)/25
    q=np.zeros((26,8));q[:,0]=2*t;q[:,7]=3*t
    q[:,3:7]=Rotation.from_euler('z',t[:,None]).as_quat()[:,[3,0,1,2]]
    out=sample_qpos(q,5+np.arange(51)/50,origin=5)
    np.testing.assert_allclose(out['qpos'][:,0],2*np.arange(51)/50,atol=1e-12)
    np.testing.assert_allclose(out['root_linear_velocity'][:,0],2,atol=1e-12)
    np.testing.assert_allclose(out['joint_velocity'],3,atol=1e-12)
    np.testing.assert_allclose(out['root_angular_velocity_world'][:,2],1,atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(out['qpos'][:,3:7],axis=1),1)

def test_reject_wrong_fps_and_outside_horizon():
    with pytest.raises(ValueError):downsample_training(np.zeros((10,8)),30)
    q=np.zeros((3,8));q[:,3]=1
    with pytest.raises(ValueError):sample_qpos(q,[0.2])

def test_quaternion_sign_is_not_rotation_jump():
    q=np.zeros((3,8));q[:,3]=[1,-1,1]
    out=sample_qpos(q,np.arange(5)/50)
    np.testing.assert_allclose(out['root_angular_velocity_world'],0,atol=1e-12)
