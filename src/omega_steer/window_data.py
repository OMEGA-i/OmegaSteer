"""Opt-in worker-side window materialization; preserves the two-stage crop law.

The RNG stream moves from CUDA/main process to CPU/workers. The distribution
is unchanged, but a seed alone does not give the old sequence of batches.
"""

import numpy as np
import torch

from .data import FeatureDataset


def draw_windows(lengths, frames, desired, generator=None):
    """Same mandatory-first / weighted-extra / randint-modulo law as sampling.py."""
    if not 0 < frames <= 64 or (lengths <= frames).any():
        raise ValueError("All source crops must support the requested window")
    if desired < len(lengths):
        raise ValueError("Window batch cannot be smaller than source pool")
    ids = torch.arange(len(lengths))
    if desired > len(lengths):
        ids = torch.cat(
            (
                ids,
                torch.multinomial(
                    (lengths - frames).double(),
                    desired - len(lengths),
                    replacement=True,
                    generator=generator,
                ),
            )
        )
    starts = torch.randint(0, 31415926, (desired,), generator=generator)
    return ids, starts % (lengths[ids] - frames)


class WindowFeatureDataset(FeatureDataset):
    def __getitem__(self, index):
        row = self.rows[index]
        count = min(row["frames"], self.max_frames)
        start = (
            0
            if self.split != "train"
            else int(torch.randint(row["frames"] - count + 1, ()))
        )
        return {"keyid": index, "crop_start": start, "length": count}

    def materialize(self, descriptors, ids, starts, frames):
        """Read just the selected windows, retaining full-clip crop offsets."""
        from collections import OrderedDict

        if not isinstance(self.cache, OrderedDict):
            raise TypeError("Expected worker-local mmap cache")
        result = None
        for output_idx, (source, start) in enumerate(
            zip(ids.tolist(), starts.tolist())
        ):
            descriptor = descriptors[source]
            row = self.rows[descriptor["keyid"]]
            filename = row["feature_file"]
            if filename not in self.cache:
                self.cache[filename] = np.load(self.root / filename, mmap_mode="r")
                if len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)
            offset = row["offset"] + descriptor["crop_start"] + start
            dual = torch.from_numpy(
                self.cache[filename][offset : offset + frames + 1].copy()
            )
            window = dual[:, self.rep.dual_rep.indices["global_rep"]]
            if result is None:
                result = window.new_empty((len(ids), frames + 1, window.shape[-1]))
            result[output_idx].copy_(window)
        return self.rep.normalize(result)


class WindowCollator:
    def __init__(self, dataset, min_tokens, max_tokens, frames_per_token, windows):
        self.dataset = dataset
        self.min_tokens, self.max_tokens = min_tokens, max_tokens
        self.frames_per_token, self.windows = frames_per_token, windows

    def __call__(self, descriptors):
        codes = int(np.random.choice(np.arange(self.min_tokens, self.max_tokens + 1)))
        frames = codes * self.frames_per_token
        lengths = torch.tensor([d["length"] for d in descriptors])
        ids, starts = draw_windows(lengths, frames, self.windows)
        return {
            "motion": self.dataset.materialize(descriptors, ids, starts, frames),
            "motion_len": lengths,
            "motion_pad_mask": torch.empty(0, dtype=torch.bool),
            "batch_size": len(descriptors),
            "sampled_num_codes": codes,
        }
