"""Time contract: 50 Hz source -> exact 25 FPS training -> 50 Hz policy reference."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

PLANNER_FPS = 25
POLICY_HZ = 50


def downsample_training(state, fps):
    if fps != POLICY_HZ or len(state) < 2 or not np.isfinite(state).all():
        raise ValueError('Expected finite 50 Hz source motion with at least 2 frames')
    return np.asarray(state)[::2].copy()


def sample_qpos(qpos, times, *, origin=0.0):
    """Sample [xyz,wxyz,hinges] on an absolute clock; velocities are SI units.

    No extrapolation, frame repetition, or per-segment clock reset. Caller owns
    rolling-plan continuity and tracker-specific FK/observation assembly.
    """
    qpos=np.asarray(qpos,dtype=np.float64);times=np.asarray(times,dtype=np.float64)
    if qpos.ndim!=2 or qpos.shape[1]<8 or len(qpos)<2 or not np.isfinite(qpos).all():
        raise ValueError('Invalid qpos sequence')
    if times.ndim!=1 or not np.isfinite(times).all():raise ValueError('Invalid timestamps')
    if not np.allclose(np.linalg.norm(qpos[:,3:7],axis=-1),1,atol=1e-4):raise ValueError('Non-unit root quaternion')
    clock=origin+np.arange(len(qpos))/PLANNER_FPS
    if np.any(times<clock[0]-1e-9) or np.any(times>clock[-1]+1e-9):raise ValueError('Outside reference horizon')
    times=np.clip(times,clock[0],clock[-1]);index=np.minimum(np.searchsorted(clock,times,side='right')-1,len(qpos)-2)
    alpha=(times-clock[index])*PLANNER_FPS
    output=(1-alpha[:,None])*qpos[index]+alpha[:,None]*qpos[index+1]
    rot=Rotation.from_quat(qpos[:,[4,5,6,3]])
    output[:,3:7]=Slerp(clock,rot)(times).as_quat()[:,[3,0,1,2]]
    derivative=(qpos[index+1]-qpos[index])*PLANNER_FPS
    angular=(rot[index+1]*rot[index].inv()).as_rotvec()*PLANNER_FPS
    return {'qpos':output,'root_linear_velocity':derivative[:,:3],
            'root_angular_velocity_world':angular,'joint_velocity':derivative[:,7:]}
