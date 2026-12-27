from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import torch

from omega_steer.window_data import WindowFeatureDataset


def test_windows_exact_and_rng_unchanged(tmp_path):
    ds = WindowFeatureDataset.__new__(WindowFeatureDataset)
    ds.root, ds.cache, ds.cache_size = tmp_path, OrderedDict(), 2
    ds.rep = SimpleNamespace(dual_rep=SimpleNamespace(indices={'global_rep': [0, 2, 4]}),
                             normalize=lambda x: (x - 0.3) / 1.7)
    ds.rows = []
    for i in range(3):
        x = np.random.default_rng(i).normal(size=(500, 6)).astype('float32')
        np.save(tmp_path / f'{i}.npy', x)
        ds.rows.append({'feature_file': f'{i}.npy', 'offset': 5})
    descriptors = [{'keyid': i, 'crop_start': i * 7} for i in range(3)]
    ids = torch.arange(800) % 3
    starts = torch.arange(800) % 50
    expected = torch.stack([torch.from_numpy(np.load(tmp_path / f'{int(i)}.npy')[5 + int(i)*7 + int(s):5 + int(i)*7 + int(s)+65].copy())[:, [0, 2, 4]] for i,s in zip(ids,starts)])
    rng = torch.get_rng_state()
    actual = ds.materialize(descriptors, ids, starts, 64)
    assert torch.equal(actual, ds.rep.normalize(expected))
    assert torch.equal(rng, torch.get_rng_state())
