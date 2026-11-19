"""Read-only, seeded held-out loss evaluation for all three Joystick stages.

This evaluates the training objective under checkpoint-age conditioning, not
closed-loop tracking. Reports live outside the training run and never update it.
"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from .selection import sha256


def verify_contract(audit, manifest, features, xml, tokenizer=None):
    if audit['planner_fps'] != 25 or manifest['planner_fps'] != 25:
        raise ValueError('Expected 25 FPS Joystick artifacts')
    if audit['embodiment'] != manifest['embodiment']:
        raise ValueError('Embodiment mismatch')
    if audit['feature_manifest_sha256'] != sha256(features / 'manifest.json'):
        raise ValueError('Checkpoint dataset mismatch')
    if manifest['contract']['xml_sha256'] != sha256(xml):
        raise ValueError('XML mismatch')
    from .coordinates import validate_coordinates
    validate_coordinates(manifest['embodiment'], manifest['contract'], sha256(xml))
    for name, digest in manifest['stats_sha256'].items():
        if sha256(features / 'stats' / name) != digest:
            raise ValueError('Normalization mismatch')
    if audit['stage'] == 'pose' and (tokenizer is None or sha256(tokenizer) != audit['tokenizer_sha256']):
        raise ValueError('Pose requires its exact frozen tokenizer')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'features', 'xml', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--tokenizer', type=Path)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--max-batches', type=int, help='Omit for full validation split')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--position', choices=('start', 'middle', 'end'), default='middle')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    a = p.parse_args()
    if a.batch_size < 1 or (a.max_batches is not None and a.max_batches < 1):
        p.error('Batch sizes and limits must be positive')
    if a.output.exists():
        raise FileExistsError('Use a fresh evaluation directory')
    from lightning.pytorch import seed_everything
    from torch.utils.data import DataLoader

    from motionbricks.data.synthetic_dataset import collate_batch

    from .data import FeatureDataset
    from .representation import make_representation
    from .sampling import install as install_sampling
    from .source import activate
    from .stable_geometry import install
    from .train import build_model

    install()
    seed_everything(a.seed, workers=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    audit = checkpoint['joystick_audit']
    manifest = json.loads((a.features / 'manifest.json').read_text())
    verify_contract(audit, manifest, a.features, a.xml, a.tokenizer)
    rep = make_representation(a.xml, a.features / 'stats', embodiment=audit['embodiment'])
    model, _ = build_model(activate(), audit['stage'], rep, audit['steps'],
                           tokenizer=a.tokenizer, quantizer='fsq',
                           preset=audit.get('preset', 'official'),
                           schedule_steps=audit['schedule_steps'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.args['keyframe_num_warmup_steps'] = audit['condition_warmup_steps']
    # Keep evaluation at the saved curriculum age; never reset it to step zero.
    model.trainer = SimpleNamespace(global_step=checkpoint['global_step'])
    model.args['batchsize_mul_factor'] = 2
    install_sampling(model, 65, None, False)
    dataset = FeatureDataset(a.features, rep, split='validation', max_frames=900,
                             evaluation_position=a.position)
    loader = DataLoader(dataset, batch_size=a.batch_size, collate_fn=collate_batch)
    model.to(a.device).eval()
    if hasattr(model, 'move_supporting_nets_to_device'):
        model.move_supporting_nets_to_device(a.device)
    totals, weights = {}, {}
    current_weight = 0

    def record(name, value, *args, **kwargs):
        value = float(value)
        if not math.isfinite(value):
            raise FloatingPointError(name)
        name = name.replace('train_', 'validation_')
        totals[name] = totals.get(name, 0.0) + value * current_weight
        weights[name] = weights.get(name, 0) + current_weight

    model.log = record
    clips = batches = 0
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            if a.max_batches is not None and index >= a.max_batches:
                break
            current_weight = batch['batch_size']
            clips += current_weight
            batches += 1
            batch = {k: v.to(a.device) if torch.is_tensor(v) else v for k, v in batch.items()}
            if audit['stage'] == 'tokenizer':
                model.training_step(batch, index)
            else:
                info = {}
                model.training_step(batch, index, use_outside_training=True, meta_info=info)
                for key, value in info['losses'].items():
                    record('loss/validation_' + key, value)
    metrics = {k: v / weights[k] for k, v in totals.items()}
    if 'loss/validation_loss' not in metrics:
        raise RuntimeError('Evaluation emitted no loss')
    report = {'stage': audit['stage'], 'embodiment': audit['embodiment'], 'fps': 25,
                  'checkpoint_sha256': sha256(a.checkpoint), 'step': checkpoint['global_step'],
                  'seed': a.seed, 'position': a.position, 'clips': clips, 'batches': batches,
                  'full_validation': clips == len(dataset), 'batch_size': a.batch_size,
                  'protocol': 'seeded training-objective evaluation; checkpoint-age curriculum',
                  'physical_quality_verified': False, 'metrics': metrics}
    a.output.mkdir(parents=True)
    (a.output / 'evaluation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
