"""Seeded best-checkpoint Ω-Steer kinematic benchmark (no tracker/physics)."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from omega_steer.evaluate import verify_contract
from omega_steer.representation import make_representation
from omega_steer.selection import sha256
from omega_steer.source import activate
from omega_steer.stable_geometry import install
from omega_steer.train import build_model
from omega_steer.rolling import DEFAULT_HORIZON, goal_frame_indices, source_window_bounds

FPS = 25
COMMANDS = {'forward': (.5, 0), 'backward': (-.3, 0), 'left': (0, .3), 'right': (0, -.3)}


def xy_velocity(joints):
    return np.diff(joints[:, 0, :2], axis=0) * FPS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--robot', required=True)
    p.add_argument('--xml', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--primitive-report', type=Path)
    p.add_argument('--source-id')
    p.add_argument('--initial-source-id')
    p.add_argument('--source-offset', type=int, default=0)
    p.add_argument('--condition-mode', choices=['command','motion','coherent','sonic'], default='command')
    p.add_argument('--primitive-bank',type=Path,default=Path('configs/soma_primitives_25fps.json'))
    p.add_argument('--export-tracker-reference', action='store_true', help='Include world-space body rotations for downstream native-joint projection')
    p.add_argument('--single-only', action='store_true')
    p.add_argument('--horizon', type=int, default=DEFAULT_HORIZON)
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    p.add_argument('--command', nargs=2, type=float, metavar=('VX','VY'))
    p.add_argument('--category', default='walk_left_medium')
    a = p.parse_args()
    commands = COMMANDS if a.command is None else {'custom': tuple(a.command)}
    sonic_name = 'left' if a.command is None else 'custom'
    if a.command is not None and a.condition_mode != 'sonic':
        p.error('--command requires sonic conditions')
    goal_frame_indices(a.horizon)
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(7)
    np.random.seed(7)
    install()
    from motionbricks.motion_backbone.inference.motion_inference import motion_inference
    from motionbricks.helper.data_training_util import extract_feature_from_motion_rep as extract

    run = a.base / 'runs' / a.robot / 'fsq100k_25fps'
    features = a.base / 'datasets/bones-seed-25fps' / a.robot
    manifest = json.loads((features / 'manifest.json').read_text())
    rep = make_representation(a.xml, features / 'stats', embodiment=a.robot)
    tokenizer = run / 'tokenizer/last.ckpt'
    models, identities = {}, {}
    for stage in ['root', 'pose']:
        path = run / stage / 'best.ckpt'
        ck = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        audit = ck['joystick_audit']
        verify_contract(audit, manifest, features, a.xml, tokenizer)
        model, _ = build_model(activate(), stage, rep, audit['steps'], tokenizer=tokenizer if stage == 'pose' else None,
                               preset='official', schedule_steps=audit['schedule_steps'])
        model.load_state_dict(ck['state_dict'], strict=True)
        model.eval().to(a.device)
        model.move_supporting_nets_to_device(a.device)
        models[stage] = model
        identities[stage] = dict(step=ck['global_step'], sha256=sha256(path), path=str(path))
        del ck
    identities['tokenizer'] = dict(path=str(tokenizer), sha256=sha256(tokenizer), note='Exact frozen tokenizer bound to pose best; not independently swapped')

    class Engine(motion_inference):
        def _decode_motions_from_predicted_root_and_pose_tokens(self, batch, config, info):
            local, glob = super()._decode_motions_from_predicted_root_and_pose_tokens(batch, dict(config, final_root_pred_mode='from_pose_module'), info)
            self.raw_pose_root = glob[..., self.global_motion_rep.indices['global_root_pos']].clone()
            glob[..., self.global_motion_rep.indices['root']] = self.global_motion_rep.unnormalize(batch['pred_global_root_values'])
            local[..., self.local_motion_rep.indices['root']] = self.local_motion_rep.unnormalize(batch['pred_local_root_values'])
            return local, glob
        def _reapply_initial_root_info(self, batch):
            # from_root_module already carries absolute heading; only restore XY translation.
            batch['pred_global_poses'][..., self.global_motion_rep.indices['global_root_pos_2d']] += batch['reference_start_root_global_offsets']
            self.trace = batch
            return batch['pred_global_poses']

    engine = Engine(models, models['pose'].args, a.device)
    g, l = engine.global_motion_rep, engine.local_motion_rep
    dual = engine.motion_rep.dual_rep
    catalog = [json.loads(x) for x in (features / 'catalog.jsonl').read_text().splitlines()]
    # Use train-only real motion snippets as pose primitives; score measured velocity, not filename alone.
    words = ('walk', 'side', 'backward', 'strafe', 'idle', 'stand')
    def normal_gait(row):
        name = row['motion_id'].split('/')[-1].lower()
        return name.startswith(('walk_', 'walking_', 'side_walk', 'sidestep')) and not any(w in name for w in ('injur', 'inj_', 'pain', 'limp', 'kneel', 'crawl', 'all_fours', 'crouch', 'squat', 'drunk', 'sweep', 'stair', 'slope', 'carry', 'talk', 'turn', 'spin', 'circle', '360', 'arc', 'hands_on_back'))
    candidates = [x for x in catalog if x['split'] == 'train' and x['frames'] >= 65 and normal_gait(x)]
    # Bound the audit scan with seeded, keyword-stratified coverage.
    pool = {}
    rng = np.random.default_rng(7)
    for word in words:
        group = [r for r in candidates if word in r['motion_id'].lower()]
        if group:
            for i in rng.choice(len(group), min(256, len(group)), replace=False):
                pool[group[i]['motion_id']] = group[i]
    candidates = sorted(pool.values(), key=lambda r: (r['feature_file'], r['offset']))
    print('Primitive scan clips:', len(candidates), flush=True)
    cache = {}
    selected = {}
    def read(row, offset, anchor=None, count=65):
        filename = row['feature_file']
        if filename not in cache:
            cache.clear()
            cache[filename] = np.load(features / filename, mmap_mode='r')
        anchor = offset if anchor is None else anchor
        x = torch.tensor(cache[filename][row['offset']+anchor:row['offset']+offset+count].copy(), device=a.device)
        x = x[:, rep.dual_rep.indices['global_rep']][None]
        x = g.change_first_heading(x, 0., is_normalized=False, to_normalize=False)
        return x[:,offset-anchor:offset-anchor+count]
    with torch.inference_mode():
        bank_receipt = None
        if a.condition_mode == 'sonic':
            bank = json.loads(a.primitive_bank.read_text())
            bank_receipt = {}
            for category,entry in bank['primitives'].items():
                row = next(r for r in catalog if r['motion_id']==entry['source_id'] and r['split']=='train')
                for phase in entry['phases']:
                    if phase['frame25']+5 > row['frames']: raise ValueError('Primitive exceeds source: '+category)
                bank_receipt[category] = dict(entry,row=row)
            entry = bank_receipt[a.category]
            selected = {sonic_name:dict(row=entry['row'],offset=entry['window_start25'],tensor=read(entry['row'],entry['window_start25']))}
            candidates=[]
        elif a.source_id:
            row = next(r for r in catalog if r['motion_id']==a.source_id and r['split']=='train')
            if a.source_offset+65 > row['frames']: raise ValueError('Source window out of range')
            selected = {'left':dict(row=row,offset=a.source_offset,tensor=read(row,a.source_offset))}
            candidates = []
        elif a.primitive_report:
            old = json.loads(a.primitive_report.read_text())
            selected = {name:dict(z, tensor=read(z['row'],z['offset'])) for name,z in old['primitives'].items()}
            candidates = []
        for row in candidates:
            for offset in sorted(set([0, (row['frames']-65)//2, row['frames']-65])):
                x = read(row, offset)
                pos = x[0, :, g.indices['global_root_pos']][:, [2,0,1]]
                v = torch.diff(pos[:, :2], dim=0)*FPS
                heading = x[0, :, g.indices['global_root_heading']]
                turn = torch.atan2(heading[:,1], heading[:,0]).abs().mean().item()
                if turn > .35:
                    continue
                mean = v[-4:].mean(0).cpu().numpy()
                for name, cmd in commands.items():
                    score = float(np.linalg.norm(mean-cmd)) + .05*v[-4:].std(0).norm().item() + .02*v.std(0).norm().item()
                    if name not in selected or score < selected[name]['score']:
                        selected[name] = dict(score=score, row=row, offset=offset, velocity=mean.tolist(), velocity_measurement='terminal 4 intervals used by target local-root condition', tensor=x.clone())
        if len(selected) != (1 if a.source_id or a.condition_mode=='sonic' else 4):
            raise RuntimeError('Missing directional primitives')
        parents = rep.skeleton.bone_order_names_with_parents
        names = rep.skeleton.bone_order_names
        parent_ids = [names.index(parent) if parent is not None else -1 for _, parent in parents]
        report = dict(robot=a.robot, fps=FPS, checkpoints=identities, xml_sha256=sha256(a.xml),
                      protocol=f'25 FPS kinematic only; train-motion target primitives; {a.horizon}-frame horizon; argmax tokens; root-module trajectory; no smoothing or speed projection; 20-frame rolling release after 4-frame context',
                      primitives={}, cases=[], physical_quality_verified=False, condition_mode=a.condition_mode,primitive_bank=bank_receipt, initial_source_id=a.initial_source_id)
        for name, primitive in selected.items():
            x = primitive['tensor']
            report['primitives'][name] = {k:v for k,v in primitive.items() if k!='tensor'}
            for mode in (['single'] if a.single_only else ['single', 'rolling']):
                context = x[:, :4].clone()
                if a.initial_source_id:
                    initial_row = next(r for r in catalog if r['motion_id']==a.initial_source_id and r['split']=='train')
                    context = read(initial_row,0)[:,:4].clone()
                cmd = torch.tensor(commands[name], device=a.device)
                parts, seam_frames, traces = [], [], []
                count = 1 if mode == 'single' else 10
                for iteration in range(count):
                    input_context = context.clone()
                    phase = primitive['offset'] + iteration*20
                    if a.condition_mode == 'coherent':
                        phase, _ = source_window_bounds(primitive['offset'],iteration,primitive['row']['frames'],a.horizon)
                        phase_motion = read(primitive['row'],phase,anchor=primitive['offset'])
                    else:
                        phase_motion = x
                    # Keep real terminal pose and height, place its root at requested world-XY displacement.
                    goal = x[:, -5:-1].clone()
                    start_pos = context[:, :1, g.indices['global_root_pos']]
                    goal[:, :, g.indices['global_root_pos_2d']] = start_pos[..., [0,2]] + torch.as_tensor(goal_frame_indices(a.horizon),device=a.device)[None,:,None]/FPS*cmd[[1,0]]
                    if a.condition_mode == 'motion':
                        if a.horizon != 64: raise ValueError('Exact motion condition requires 64-frame horizon')
                        goal = x[:, -5:-1].clone()
                        goal[...,g.indices['global_root_pos_2d']] += (start_pos-x[:,:1,g.indices['global_root_pos']])[...,[0,2]]
                    if a.condition_mode == 'coherent':
                        if a.horizon != 64: raise ValueError('Coherent audit requires 64 frames')
                        goal5 = phase_motion[:,-5:].clone()
                        goal5[...,g.indices['global_root_pos_2d']] += (start_pos-phase_motion[:,:1,g.indices['global_root_pos']])[...,[0,2]]
                        goal = goal5[:,:4]
                    else:
                        goal5 = x[:,-5:]
                    boundary = torch.cat([context, goal], 1)
                    local_context = dual.global_to_local(context, is_normalized=False, to_normalize=False, lengths=torch.tensor([4],device=a.device))
                    local_goal = dual.global_to_local(goal5, is_normalized=False, to_normalize=False, lengths=torch.tensor([5],device=a.device))[:, :4]
                    if a.condition_mode == 'sonic':
                        from omega_steer.primitive_conditions import align_target
                        phases = [p for p in bank_receipt[a.category]['phases'] if p['name'] in ('left_support','right_support')]
                        phases = phases or bank_receipt[a.category]['phases']
                        selected_phase = phases[iteration % len(phases)]
                        phase = selected_phase['frame25']
                        prompt = read(primitive['row'],phase,count=5)
                        goal,local_goal = align_target(g,dual,prompt,start_pos,cmd,a.horizon,FPS)
                        boundary = torch.cat([context,goal],1)
                    local_boundary = torch.cat([local_context, local_goal], 1)
                    info = {}
                    local_mask = torch.ones((1,8),dtype=torch.bool,device=a.device)
                    if a.condition_mode == 'sonic':
                        # Four context poses only define three forward differences.
                        local_mask[:,3] = False
                    out, n = engine.predict(extract(boundary,g,'root'), torch.ones((1,8),dtype=torch.bool,device=a.device),
                        extract(local_boundary,l,'root'), local_mask,
                        extract(local_boundary,l,'joint_positions_and_rotations'), torch.ones((1,8),dtype=torch.bool,device=a.device),
                        a.horizon//4, config={'pose_token_sampling_use_argmax':True,'num_inference_step':4,'final_root_pred_mode':'from_root_module'}, info=info)
                    out = out[:, :int(n.item())*4]
                    assert torch.isfinite(out).all()
                    # Drop context and execute future frames; no duplicate boundary frames.
                    release = out[:,4:24] if mode == 'rolling' else out[:,4:]
                    if iteration:
                        seam_frames.append(sum(z.shape[1] for z in parts))
                    parts.append(release.clone())
                    context = release[:,-4:].clone()
                    def vel(pos):
                        return (torch.diff(pos,dim=1)*FPS)[0].mean(0).cpu().tolist()
                    root = g.unnormalize(engine.trace['pred_global_root_values'])[...,:3]
                    restored = out[...,g.indices['global_root_pos']]
                    traces.append(dict(iteration=iteration, source_phase=phase if a.condition_mode in ('coherent','sonic') else primitive['offset'], frames=int(n.item())*4,
                        context_vxy=vel(input_context[...,g.indices['global_root_pos']][...,[2,0]]),
                        condition_normalization_roundtrip_max_abs=float((g.unnormalize(g.normalize(extract(boundary,g,'root')))-extract(boundary,g,'root')).abs().max()),
                        primitive_target_local_root=extract(local_goal,l,'root')[0].cpu().tolist(),
                        goal_global_vxy=vel(goal[...,g.indices['global_root_pos']][...,[2,0]]),
                        root_full_vxy=vel(root[:,:a.horizon,[2,0]]),root_release_vxy=vel(root[:,4:24,[2,0]]),
                        root_start=root[0,0].cpu().tolist(),root_end=root[0,a.horizon-1].cpu().tolist(),
                        pose_decode_release_vxy=vel(engine.raw_pose_root[:,4:24,[2,0]]),
                        restored_release_vxy=vel(restored[:,4:24,[2,0]])))
                    np.savez_compressed(a.output/f'{name}_{mode}_segment{iteration:02d}.npz',
                        root=root[0].cpu().numpy(), pose_root=engine.raw_pose_root[0].cpu().numpy(),
                        global_condition=extract(boundary,g,'root')[0].cpu().numpy(),
                        local_condition=extract(local_boundary,l,'root')[0].cpu().numpy(),
                        restored_root=restored[0].cpu().numpy())
                reference = g.inverse(x[:,4:64],is_normalized=False)['posed_joints'][0,...,[2,0,1]].cpu().numpy()
                np.savez_compressed(a.output/f'{name}_reference.npz',joints=reference,parents=parent_ids,names=names)
                generated = torch.cat(parts,1)
                inv = g.inverse(generated,is_normalized=False)
                joints = inv['posed_joints'][0,...,[2,0,1]].cpu().numpy()
                # Keep native model outputs; anatomical positions from model's FK.
                velocity = xy_velocity(joints)
                error = velocity - np.asarray(commands[name])
                relative = joints - joints[:,:1]
                limb_ids = [i for i,n in enumerate(names) if any(w in n.lower() for w in ['foot','toe','ankle','wrist','hand'])]
                limb_speed = np.linalg.norm(np.diff(relative[:,limb_ids],axis=0)*FPS,axis=-1)
                seams = []
                for f in seam_frames:
                    seams.append(dict(frame=f, root_jump_m=float(np.linalg.norm(joints[f,0]-joints[f-1,0])),
                        limb_jump_m=float(np.linalg.norm(relative[f,limb_ids]-relative[f-1,limb_ids],axis=-1).max()),
                        limb_velocity_jump_mps=float(np.linalg.norm((relative[f+1,limb_ids]-relative[f,limb_ids] - (relative[f,limb_ids]-relative[f-1,limb_ids]))*FPS,axis=-1).max())))
                case=dict(name=name, mode=mode, command_vxy=list(commands[name]), frames=len(joints),
                          mean_vxy=velocity.mean(0).tolist(), velocity_rmse_mps=float(np.sqrt(np.mean(np.sum(error**2,axis=1)))),
                          endpoint_error_m=float(np.linalg.norm((joints[-1,0,:2]-joints[0,0,:2])-np.asarray(commands[name])*(len(joints)-1)/FPS)),
                          limb_relative_speed_p95=float(np.percentile(limb_speed,95)), seams=seams, stage_trace=traces)
                report['cases'].append(case)
                stem=name+'_'+mode
                tracker_fields = {}
                if a.export_tracker_reference:
                    # Undo the feature basis and neutral rotation exactly once.
                    delta = inv['global_joint_rots'][0]
                    basis = delta.new_tensor([[0,1,0], [0,0,1], [1,0,0]])
                    rest = rep.skeleton.rest_global_rotations.to(delta)
                    world_rotations = basis.T @ delta @ basis @ rest
                    tracker_fields = dict(world_body_rotations=world_rotations.cpu().numpy(),
                                          fps=FPS, embodiment=a.robot, xml_sha256=sha256(a.xml),
                                          timestamps=np.arange(len(joints), dtype=np.float64)/FPS)
                np.savez_compressed(a.output/(stem+'.npz'), joints=joints, velocity=velocity,
                                    command=commands[name], parents=parent_ids, names=names, **tracker_fields)
                (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
                print(json.dumps(case),flush=True)
    print('DONE',time.time(),flush=True)

if __name__=='__main__':
    main()
