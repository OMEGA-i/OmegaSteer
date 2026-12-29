"""Rebuild the five studio motion clips from the pinned Ω-Steer release."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

parser = argparse.ArgumentParser()
parser.add_argument("model_dir", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
here = Path(__file__).resolve().parent
pins = {name: digest for digest, name in
        (line.split() for line in (here.parent / "browser.sha256").read_text().splitlines())}


def verified(name):
    data = (args.model_dir / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != pins[name]:
        raise ValueError(f"Release checksum mismatch: {name}")
    return data


joints = json.loads(verified("signature.json"))["jointNames"]
if joints != json.loads((here.parents[2] / "public/steer/samples.json").read_bytes())["jointNames"]:
    raise ValueError("Joint order differs from the web viewer")
session = ort.InferenceSession(gzip.decompress(verified("steer.onnx.gz")),
                               providers=["CPUExecutionProvider"])
clips = []
commands = [("forward", [.8, 0], 1), ("diagonal", [.8, .25], 8),
            ("left", [0, .35], 6), ("backward", [-.3, 0], 11), ("jog", [1.55, 0], 3)]
for name, velocity, category in commands:
    pos, rot = session.run(["positions", "world_rotations"], {
        "velocity": np.array(velocity, np.float32), "category": np.array([category], np.int64)})
    if not np.isfinite(pos).all() or not np.isfinite(rot).all():
        raise ValueError(f"Invalid motion: {name}")
    clips.append(dict(name=name, velocity=velocity, positions=pos.round(6).tolist(),
                      rotations=rot.round(7).tolist()))
with args.output.open("x", encoding="utf-8") as target:
    json.dump(dict(joints=joints, clips=clips), target)
