from types import SimpleNamespace

import pytest
import torch

from motionbricks.motion_backbone.inference.motion_inference import motion_inference


@pytest.mark.parametrize('batch_size', [1, 4, 16])
def test_terminal_root_index_is_independent_per_batch_row(batch_size):
    lengths = torch.arange(1, batch_size+1)
    values = torch.arange(batch_size*batch_size*4*4, dtype=torch.float32).reshape(batch_size, batch_size*4, 4)

    class Backbone:
        def get_num_frames_per_token(self):
            return 4

        def __call__(self, *args, **kwargs):
            return dict(pred_num_tokens=lengths, pred_global_root_values=values)

    engine = SimpleNamespace(
        EXTERNAL_ROOT_FEATURE_MODE='root',
        INTERNAL_POSE_FEATURE_MODE='joint_positions_and_rotations_and_hip_height',
        _root_model=SimpleNamespace(backbone_net=Backbone(), args=dict(
            local_root_feature='root', global_root_feature='root',
            local_pose_feature='joint_positions_and_rotations_and_hip_height')),
        _pose_model=SimpleNamespace(backbone_net=Backbone()),
        motion_rep=SimpleNamespace(dual_rep=SimpleNamespace(global_to_local=lambda data, **kwargs: data.clone())),
        local_motion_rep=SimpleNamespace(indices={'root': list(range(4))}),
    )
    batch = {name: None for name in ['global_root_values','has_global_root_values','local_poses',
        'has_local_poses','num_tokens','text_embeddings','has_text_embeddings','allowed_pred_num_tokens']}
    batch.update(local_root_values=torch.full((batch_size,8,4),-42.),
                 has_local_root_values=torch.ones(batch_size,8,dtype=torch.bool))
    _, _, actual = motion_inference._predict_root_trajectories(engine, batch)
    expected = values.clone()
    for i in range(batch_size):
        expected[i, int(lengths[i])*4-1] = -42.
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('batch_size', [1, 4, 16])
def test_mask_sampling_keeps_each_world_length_and_padding(batch_size):
    import math
    heads, maximum = 2, 16
    engine = SimpleNamespace(_args={'max_tokens': maximum}, _device='cpu',
        _pose_model=SimpleNamespace(backbone_net=SimpleNamespace(
            get_num_heads=lambda: (heads,), POSE_MASK_ID=-1)))
    lengths = torch.arange(batch_size) % maximum + 1
    tokens = torch.zeros(batch_size, maximum, heads, dtype=torch.long)
    probability = torch.arange(maximum*heads, dtype=torch.float32).reshape(1,maximum,heads).expand(batch_size,-1,-1)
    actual = motion_inference._sample_tokens_with_highest_prob(engine, tokens, probability, lengths, 2, 4)
    for i, length in enumerate(lengths):
        expected = max(1, int(math.cos(math.pi/4)*int(length)*heads))
        assert int((actual[i] == -1).sum()) == expected
        assert not bool((actual[i, int(length):] == -1).any())
        assert bool((actual[i].reshape(-1)[:expected] == -1).all())
