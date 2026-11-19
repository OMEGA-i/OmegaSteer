"""CPU-only comparison of scalar and grouped window reads on identical windows."""
import argparse
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from .representation import make_representation
from .window_data import WindowFeatureDataset, draw_windows


def scalar(ds, descriptors, ids, starts, frames):
    result = None
    for j, (i, start) in enumerate(zip(ids.tolist(), starts.tolist())):
        d = descriptors[i]; row = ds.rows[d['keyid']]; name = row['feature_file']
        if name not in ds.cache:
            ds.cache[name] = np.load(ds.root / name, mmap_mode='r')
            if len(ds.cache) > ds.cache_size:
                ds.cache.popitem(last=False)
        offset = row['offset'] + d['crop_start'] + start
        dual = torch.from_numpy(ds.cache[name][offset:offset + frames + 1].copy())
        window = dual[:, ds.rep.dual_rep.indices['global_rep']]
        if result is None:
            result = window.new_empty((len(ids), frames + 1, window.shape[-1]))
        result[j].copy_(window)
    return ds.rep.normalize(result)


def main():
    p=argparse.ArgumentParser()
    for key in ('features','xml','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--embodiment',default='g1')
    a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(7)
    ds=WindowFeatureDataset(a.features,make_representation(a.xml,a.features/'stats',embodiment=a.embodiment),max_frames=900)
    descriptors=[ds[int(i)] for i in torch.randperm(len(ds))[:4096]]
    lengths=torch.tensor([d['length'] for d in descriptors])
    reports=[]
    for frames in (4,32,64):
        ids,starts=draw_windows(lengths,frames,8192)
        baseline=None;result={'frames':frames}
        for label,cache_size,fn in [('scalar64',64,scalar),('scalar128',128,scalar),('grouped128',128,lambda d,*args:d.materialize(*args))]:
            ds.cache=OrderedDict();ds.cache_size=cache_size;times=[]
            for _ in range(3):
                begin=time.perf_counter();value=fn(ds,descriptors,ids,starts,frames);times.append(time.perf_counter()-begin)
            if baseline is None:baseline=value
            else:assert torch.equal(value,baseline)
            result[label]=times
        reports.append(result)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps({'exact_match':True,'results':reports},indent=2))
    print(a.output.read_text())

if __name__=='__main__':main()
