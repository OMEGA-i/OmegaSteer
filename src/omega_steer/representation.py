"""full-body representation; neutral body rotations are explicitly removed."""
import hashlib
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from motionbricks.motionlib.core.skeletons import SkeletonBase
from motionbricks.motionlib.core.motion_reps.dual_root_global_joints import GlobalRootGlobalJoints
from motionbricks.motionlib.core.utils.stats import Stats


class RobotSkeleton(SkeletonBase):
    name = 'g1'
    left_foot_joint_names = ['left_ankle_pitch_Link', 'left_ankle_roll_Link']
    right_foot_joint_names = ['right_ankle_pitch_Link', 'right_ankle_roll_Link']
    hip_joint_names = ['right_hip_roll_Link', 'left_hip_roll_Link']

    def __init__(self, xml, embodiment='g1'):
        self.name = embodiment
        model = mj.MjModel.from_xml_path(str(xml))
        if embodiment not in ('g1','a3','h2','sih2300'):
            raise ValueError('Unsupported embodiment: '+embodiment)
        if model.njnt < 2 or model.jnt_type[0] != 0 or not np.all(model.jnt_type[1:] == 3):
            raise ValueError('Expected free root and hinge joints')
        if not np.allclose(model.jnt_pos[1:], 0, atol=1e-8):
            raise ValueError('Nonzero hinge anchors require a pivot skeleton')
        def body(joint):
            jid=mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,joint)
            if jid < 0:raise ValueError('Missing anatomical joint: '+joint)
            return mj.mj_id2name(model,mj.mjtObj.mjOBJ_BODY,int(model.jnt_bodyid[jid]))
        if embodiment=='sih2300':
            self.left_foot_joint_names=['LeftFoot','LeftToeBase']
            self.right_foot_joint_names=['RightFoot','RightToeBase']
            self.hip_joint_names=['RightLeg','LeftLeg']
        else:
            self.left_foot_joint_names=[body('left_ankle_pitch_joint'),body('left_ankle_roll_joint')]
            self.right_foot_joint_names=[body('right_ankle_pitch_joint'),body('right_ankle_roll_joint')]
            self.hip_joint_names=[body('right_hip_roll_joint'),body('left_hip_roll_joint')]
        data = mj.MjData(model)
        data.qpos[:] = model.qpos0
        mj.mj_forward(model, data)
        names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)]
        # Fixed visual/finger bodies add no independent pose coordinates. Keep
        # each joint-carrying body; resolve parents through fixed body chains.
        body_ids=sorted(set(int(i) for i in model.jnt_bodyid))
        pairs=[]
        for i in body_ids:
            parent=int(model.body_parentid[i])
            while parent and parent not in body_ids:parent=int(model.body_parentid[parent])
            pairs.append((names[i],names[parent] if parent else None))
        self.bone_order_names_with_parents=pairs
        super().__init__(name=embodiment, load=False, t_pose=embodiment+'_native')
        basis = np.array([[0,1,0],[0,0,1],[1,0,0]], dtype=np.float32)
        neutral = (data.xpos[body_ids] - data.xpos[body_ids[0]]) @ basis.T
        self.register_buffer('body_indices',torch.tensor([i-1 for i in body_ids],dtype=torch.long),persistent=False)
        self.register_buffer('neutral_joints', torch.tensor(neutral, dtype=torch.float32), persistent=False)
        self.register_buffer('rest_global_rotations', torch.tensor(data.xmat[body_ids].reshape(-1,3,3).copy(), dtype=torch.float32), persistent=False)

    def get_skel_slice(self, skeleton):
        return [skeleton.bone_index[n] for n in self.bone_order_names]


def make_representation(xml, stats_folder=None, embodiment="g1"):
    return GlobalRootGlobalJoints(fps=25, skeleton=RobotSkeleton(xml, embodiment), name=embodiment+'_dual_root_global_joints', stats=Stats(folder=str(stats_folder)) if stats_folder else None)


@lru_cache(maxsize=8)
def _motion_model(xml_path, xml_sha256):
    # Released mesh/include assets are immutable for a worker's lifetime.
    # Root XML replacements create a new entry; callers own their writable MjData.
    return mj.MjModel.from_xml_path(xml_path)


def full_body_motion(xml, state, joint_names):
    """Reconstruct all bodies from named q; the 14 tracked bodies aren't a skeleton."""
    path = Path(xml).resolve()
    model = _motion_model(str(path), hashlib.sha256(path.read_bytes()).hexdigest())
    ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
    if len(ids) != model.njnt-1 or min(ids) < 1 or len(set(ids)) != model.njnt-1:
        raise ValueError('Invalid joint schema')
    data = mj.MjData(model)
    pos, rot = [], []
    for row in state:
        data.qpos[:] = model.qpos0
        data.qpos[:7] = row[:7]
        data.qpos[model.jnt_qposadr[ids]] = row[13:13+len(ids)]
        mj.mj_kinematics(model, data)
        pos.append(data.xpos[1:].copy())
        rot.append(data.xmat[1:].reshape(-1,3,3).copy())
    return torch.tensor(np.array(pos), dtype=torch.float32), torch.tensor(np.array(rot), dtype=torch.float32)


def features(rep, positions, rotations):
    positions=positions.index_select(-2,rep.skeleton.body_indices.to(positions.device))
    rotations=rotations.index_select(-3,rep.skeleton.body_indices.to(rotations.device))
    basis = positions.new_tensor([[0,1,0],[0,0,1],[1,0,0]])
    rotations = rotations @ rep.skeleton.rest_global_rotations.transpose(-1,-2)
    return rep({'posed_joints': positions @ basis.T, 'global_joint_rots': basis @ rotations @ basis.T}, to_normalize=False)
