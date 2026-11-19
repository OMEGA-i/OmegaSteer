"""SOMA-tested 6D normalization floor, adapted to MotionBricks column convention."""

import sys

import torch
from .vendor.protomotions_normalize import normalize


def cont6d_to_matrix(x):
    with torch.autocast(device_type=x.device.type, enabled=False):
        a, b = x.float()[..., :3], x.float()[..., 3:]
        first = normalize(a, 1e-2)
        second = b - (first * b).sum(-1, keepdim=True) * first
        second = normalize(second, 1e-2)
        third = torch.cross(first, second, dim=-1)
        return torch.stack((first, second, third), dim=-1)


def install():
    from motionbricks.motionlib.core.utils import rotations

    old = rotations.cont6d_to_matrix
    for name, module in list(sys.modules.items()):
        if (
            name.startswith("motionbricks.")
            and getattr(module, "cont6d_to_matrix", None) is old
        ):
            module.cont6d_to_matrix = cont6d_to_matrix
