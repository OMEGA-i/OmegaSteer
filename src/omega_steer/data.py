"""Memory-mapped MotionBricks features derived from accepted SONIC-SP clips."""

import copy
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .selection import sha256


class FeatureDataset(Dataset):
    def __init__(
        self, root, rep, split="train", min_frames=65, max_frames=200, selection=None, evaluation_position="start"
    ):
        self.root = Path(root)
        if evaluation_position not in ("start", "middle", "end"):
            raise ValueError("Unknown evaluation position")
        self.evaluation_position = evaluation_position
        manifest = json.loads((self.root / "manifest.json").read_text())
        if manifest.get("complete") is not True:
            raise ValueError("Feature preparation is incomplete")
        if sha256(self.root / "catalog.jsonl") != manifest["catalog_sha256"]:
            raise ValueError("Feature catalog changed")
        rows = [
            json.loads(line)
            for line in (self.root / "catalog.jsonl").read_text().splitlines()
        ]
        self.rows = [
            r for r in rows if r["split"] == split and r["frames"] >= min_frames
        ]
        if selection is not None:
            selected = [
                json.loads(line) for line in Path(selection).read_text().splitlines()
            ]
            available = {r["motion_id"]: r["split"] for r in rows}
            if len({r["motion_id"] for r in selected}) != len(selected):
                raise ValueError("Duplicate pose selection")
            for row in selected:
                if available.get(row["motion_id"]) != row["split"]:
                    raise ValueError(
                        "Pose selection membership/split differs from tokenizer corpus"
                    )
            ids = {r["motion_id"] for r in selected}
            self.rows = [r for r in self.rows if r["motion_id"] in ids]
        if not self.rows:
            raise ValueError(f"No {split} clips of at least {min_frames} frames")
        # Workers must own CPU statistics; the model moves its representation to CUDA.
        self.rep, self.max_frames, self.split = copy.deepcopy(rep), max_frames, split
        self.cache = OrderedDict()
        self.cache_size = 64

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        filename = row["feature_file"]
        if filename not in self.cache:
            self.cache[filename] = np.load(self.root / filename, mmap_mode="r")
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        count = min(row["frames"], self.max_frames)
        start = (
            int((row["frames"] - count) * {"start": 0, "middle": 0.5, "end": 1}[self.evaluation_position])
            if self.split != "train"
            else int(torch.randint(row["frames"] - count + 1, ()))
        )
        start += row["offset"]
        dual = torch.from_numpy(self.cache[filename][start : start + count].copy())
        global_motion = dual[:, self.rep.dual_rep.indices["global_rep"]]
        return {"keyid": index, "motion": self.rep.normalize(global_motion)}
