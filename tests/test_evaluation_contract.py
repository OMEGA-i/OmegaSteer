import json

import numpy as np
import pytest

from omega_steer.data import FeatureDataset
from omega_steer.evaluate import verify_contract
from omega_steer.selection import sha256


class IdentityRepresentation:
    dual_rep = type('Dual', (), {'indices': {'global_rep': slice(None)}})()

    def normalize(self, value):
        return value


def corpus(tmp_path):
    (tmp_path / 'stats').mkdir()
    (tmp_path / 'stats' / 'mean.npy').write_bytes(b'bound-statistics')
    xml = tmp_path / 'robot.xml'
    xml.write_text('immutable XML')
    np.save(tmp_path / 'motion.npy', np.arange(100, dtype=np.float32)[:, None])
    row = dict(motion_id='long', split='validation', frames=100, offset=0,
               feature_file='motion.npy')
    (tmp_path / 'catalog.jsonl').write_text(json.dumps(row) + '\n')
    manifest = dict(complete=True, planner_fps=25, embodiment='g1',
                    contract={'xml_sha256': sha256(xml)},
                    stats_sha256={'mean.npy': sha256(tmp_path / 'stats/mean.npy')},
                    catalog_sha256=sha256(tmp_path / 'catalog.jsonl'))
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    audit = dict(stage='root', planner_fps=25, embodiment='g1',
                 feature_manifest_sha256=sha256(tmp_path / 'manifest.json'))
    return xml, manifest, audit


def test_evaluation_rejects_wrong_stats_xml_and_tokenizer(tmp_path):
    xml, manifest, audit = corpus(tmp_path)
    verify_contract(audit, manifest, tmp_path, xml)
    with pytest.raises(ValueError, match='25 FPS'):
        verify_contract({**audit, 'planner_fps': 30}, manifest, tmp_path, xml)
    with pytest.raises(ValueError, match='tokenizer'):
        verify_contract({**audit, 'stage': 'pose'}, manifest, tmp_path, xml)
    (tmp_path / 'stats/mean.npy').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Normalization'):
        verify_contract(audit, manifest, tmp_path, xml)
    xml.write_text('changed')
    with pytest.raises(ValueError, match='XML'):
        verify_contract(audit, manifest, tmp_path, xml)


def test_long_clip_evaluation_covers_middle_and_end(tmp_path):
    corpus(tmp_path)
    for position, start in [('start', 0), ('middle', 17), ('end', 35)]:
        ds = FeatureDataset(tmp_path, IdentityRepresentation(), split='validation',
                            max_frames=65, evaluation_position=position)
        motion = ds[0]['motion']
        assert len(motion) == 65
        assert motion[0, 0] == start
        assert motion[-1, 0] == start + 64
