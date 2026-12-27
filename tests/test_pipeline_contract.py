from pathlib import Path
from omega_steer.pipeline import training_command
from omega_steer.source import activate
from omegaconf import OmegaConf

def test_stages_keep_recipe_and_pose_freezes_own_tokenizer(tmp_path):
    for stage,batch in [('tokenizer',4096),('root',2048),('pose',2048)]:
        command=training_command(tmp_path,tmp_path/'run',Path('robot.xml'),'a3',stage,Path('weights'))
        assert command[command.index('--steps')+1]=='200000'
        assert command[command.index('--stop-at-step')+1]=='100000'
        assert command[command.index('--batch-size')+1]==str(batch)
        assert command[command.index('--window-batch-size')+1]==str(batch*2)
        assert command[command.index('--accumulate-grad-batches')+1]=='1'
        assert '--resume' not in command
        assert not any('protomotions' in x for x in command)
        if stage=='pose':assert command[command.index('--tokenizer')+1]==str(tmp_path/'run/tokenizer/last.ckpt')
        cfg=OmegaConf.load(activate()/'out'/f'motionbricks_{stage}'/'version_1/hparams.yaml')
        assert cfg.fps==25


def test_vq_is_rejected_before_model_construction():
    import pytest
    from omega_steer.train import build_model
    with pytest.raises(ValueError, match='FSQ only'):
        build_model(None, 'tokenizer', None, 10, quantizer='vq')
