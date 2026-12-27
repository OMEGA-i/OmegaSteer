"""Resident, serialized receding-horizon inference. Sessions own their motion context."""
import json
import os
import time
import secrets
from pathlib import Path

import numpy as np
import torch

from .evaluate import verify_contract
from .representation import make_representation
from .selection import sha256
from .source import activate
from .stable_geometry import install
from .train import build_model
from .primitive_conditions import align_target
from .web_generate import category

RELEASE = 8


class Resident:
    def __init__(self, robot, runs, assets):
        install()
        from motionbricks.motion_backbone.inference.motion_inference import motion_inference
        self.robot, self.assets = robot, assets
        self.device = os.environ.get('OMEGA_STEER_DEVICE', 'cpu')
        torch.set_num_threads(4)
        base = runs.parent
        features = base / 'datasets/bones-seed-25fps' / robot
        self.xml = Path(json.loads((features / 'preparation.json').read_text())['xml'])
        self.rep = make_representation(self.xml, features / 'stats', embodiment=robot)
        manifest = json.loads((features / 'manifest.json').read_text())
        run = runs / robot / 'fsq100k_25fps'
        tokenizer = run / 'tokenizer/last.ckpt'
        models = {}
        for stage in ('root', 'pose'):
            ck = torch.load(run / stage / 'best.ckpt', map_location='cpu', weights_only=False, mmap=True)
            audit = ck['joystick_audit']
            verify_contract(audit, manifest, features, self.xml, tokenizer)
            model, _ = build_model(activate(), stage, self.rep, audit['steps'], tokenizer=tokenizer if stage == 'pose' else None, preset='official', schedule_steps=audit['schedule_steps'])
            model.load_state_dict(ck['state_dict'], strict=True)
            model.eval().to(self.device)
            model.move_supporting_nets_to_device(self.device)
            models[stage] = model
        class Engine(motion_inference):
            def _decode_motions_from_predicted_root_and_pose_tokens(self, batch, config, info):
                local, glob = super()._decode_motions_from_predicted_root_and_pose_tokens(batch, dict(config, final_root_pred_mode='from_pose_module'), info)
                glob[..., self.global_motion_rep.indices['root']] = self.global_motion_rep.unnormalize(batch['pred_global_root_values'])
                local[..., self.local_motion_rep.indices['root']] = self.local_motion_rep.unnormalize(batch['pred_local_root_values'])
                return local, glob
            def _reapply_initial_root_info(self, batch):
                batch['pred_global_poses'][..., self.global_motion_rep.indices['global_root_pos_2d']] += batch['reference_start_root_global_offsets']
                return batch['pred_global_poses']
        self.engine = Engine(models, models['pose'].args, self.device)
        self.g, self.l = self.engine.global_motion_rep, self.engine.local_motion_rep
        self.dual = self.engine.motion_rep.dual_rep
        catalog = {r['motion_id']: r for r in map(json.loads, (features / 'catalog.jsonl').read_text().splitlines()) if r['split'] == 'train'}
        bank = json.loads((Path(__file__).resolve().parents[2] / 'configs/soma_primitives_25fps.json').read_text())['primitives']
        self.prompts = {}
        for key, entry in bank.items():
            row = catalog[entry['source_id']]
            shard = np.load(features / row['feature_file'], mmap_mode='r')
            phases = [p for p in entry['phases'] if p['name'] in ('left_support', 'right_support')] or entry['phases']
            values = []
            for phase in phases:
                offset = row['offset'] + phase['frame25']
                x = torch.tensor(shard[offset:offset+5].copy(), device=self.device)
                if len(x) != 5:
                    raise ValueError('Primitive incomplete')
                x = x[:, self.rep.dual_rep.indices['global_rep']][None]
                values.append(self.g.change_first_heading(x, 0., False, False))
            self.prompts[key] = values
        import mujoco
        self.model = mujoco.MjModel.from_xml_path(str(self.xml))
        self.names = self.rep.skeleton.bone_order_names
        self.parents = [self.names.index(p) if p else -1 for _, p in self.rep.skeleton.bone_order_names_with_parents]
        self.xml_hash = sha256(self.xml)
        self.appearance = next(n for n in json.loads((assets / 'library.json').read_text())['assets'][robot] if 'appearance' in n and json.loads((assets / n).read_text())['xml_sha256'] == self.xml_hash)

    def session(self):
        context = self.prompts['idle'][0][:, :4].clone()
        context[..., self.g.indices['global_root_pos_2d']] -= context[:, :1, self.g.indices['global_root_pos_2d']].clone()
        return dict(context=context, sequence=0, command=np.zeros(3), last=time.monotonic())

    @torch.inference_mode()
    def step(self, session, vx, vy, wz=0.):
        from motionbricks.helper.data_training_util import extract_feature_from_motion_rep as extract
        t0 = time.monotonic()
        # Acceleration limit affects the requested condition, not generated root output.
        desired = np.array([vx, vy, wz]); previous = session['command']
        command = previous + np.clip(desired-previous, -.5, .5)
        context = session['context']
        key = ('turn_left' if command[2]>0 else 'turn_right') if np.linalg.norm(command[:2])<.025 and abs(command[2])>.025 else category(*command[:2])
        prompts = self.prompts[key]
        prompt = prompts[(session['sequence'] // 2) % len(prompts)]
        goal, local_goal = align_target(self.g, self.dual, prompt, context[:, -1:, self.g.indices['global_root_pos']], torch.tensor(command[:2], device=self.device, dtype=context.dtype), 64, 25, start_heading=torch.atan2(context[:,-1,self.g.indices['global_root_heading']][:,1],context[:,-1,self.g.indices['global_root_heading']][:,0]), yaw_rate=float(command[2]), velocity_frame='heading_local', anchor_frame=3)
        local = self.dual.global_to_local(context, False, False, lengths=torch.tensor([4], device=self.device))
        boundary = torch.cat([context, goal], 1); local_boundary = torch.cat([local, local_goal], 1)
        mask = torch.ones((1, 8), dtype=torch.bool, device=self.device); local_mask = mask.clone(); local_mask[:, 3] = False
        out, n = self.engine.predict(extract(boundary, self.g, 'root'), mask, extract(local_boundary, self.l, 'root'), local_mask, extract(local_boundary, self.l, 'joint_positions_and_rotations'), mask, 16, config={'pose_token_sampling_use_argmax': True, 'num_inference_step': 4, 'final_root_pred_mode': 'from_root_module'}, info={})
        if not torch.isfinite(out).all() or int(n.item())*4 < 4+RELEASE:
            raise ValueError('Invalid prediction')
        future = out[:, 4:int(n.item())*4].clone()
        # Blend overlapping forecasts with a quintic weight (zero endpoint slope
        # and acceleration). Keep corrected feature history for the next replan.
        old = session.get('forecast')
        if old is not None:
            count = min(RELEASE, old.shape[1], future.shape[1])
            u = torch.linspace(0, 1, count, device=self.device)[None, :, None]
            weight = 6*u**5-15*u**4+10*u**3
            future[:, :count] = old[:, :count]*(1-weight)+future[:, :count]*weight
        release = future[:, :RELEASE]
        # Include the last committed frame for continuous interpolation in browser.
        shown = torch.cat([context[:, -1:], release], 1)
        inv = self.g.inverse(shown, is_normalized=False)
        positions = inv['posed_joints'][0, ..., [2, 0, 1]].cpu().numpy()
        delta = inv['global_joint_rots'][0]
        basis = delta.new_tensor([[0,1,0],[0,0,1],[1,0,0]])
        rotations = (basis.T @ delta @ basis @ self.rep.skeleton.rest_global_rotations.to(delta)).cpu().numpy()
        from .web_generate import pack_motion
        result = pack_motion(self.robot, positions, rotations, self.names, self.parents, self.xml_hash, self.model, self.appearance, f'流式 vx {command[0]:.2f}, vy {command[1]:.2f}')
        session.update(context=release[:, -4:].clone(), forecast=future[:, RELEASE:].clone(), sequence=session['sequence']+1, command=command, last=time.monotonic())
        result.update(sequence=session['sequence'], inference_ms=(time.monotonic()-t0)*1000, command=command.tolist())
        return result


class StreamManager:
    """Caller holds the server inference lock. Resident models are shared; motion histories are isolated per session."""
    def __init__(self, runs, assets):
        self.runs, self.assets = runs, assets
        self.resident = None
        self.residents = {}
        self.sessions = {}

    def request(self, robot, token, sequence, vx, vy, wz=0.):
        now = time.monotonic()
        self.sessions = {k:v for k,v in self.sessions.items() if now-v['last'] < 120}
        if token:
            if token not in self.sessions or robot != self.sessions[token]['robot']:
                raise ValueError('Session expired; restart streaming')
            session = self.sessions[token]
            if sequence != session['sequence']:
                raise ValueError('Out-of-order stream request')
        else:
            if len(self.sessions) >= 16:
                raise ValueError('Too many active sessions; close an unused page')
            if robot not in self.residents:
                self.residents[robot] = Resident(robot, self.runs, self.assets)
            token = secrets.token_urlsafe(24)
            session = self.residents[robot].session()
            session['robot'] = robot
        self.resident = self.residents[robot]
        result = self.resident.step(session, vx, vy, wz)
        self.sessions[token] = session
        result['session'] = token
        return result
