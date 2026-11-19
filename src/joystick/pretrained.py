"""Audited transfer from the pinned official G1 checkpoints to robot embodiments.

Only embodiment-facing layers may be newly initialized. Every other tensor must
match, including codebook buffers. Pose never overwrites its adapted tokenizer.
"""

import torch

from .selection import sha256

CHECKPOINT_SHA256 = {
    "tokenizer": "f12a09d46ad390a8e2eecbe7219b2472fcab6b59df0a13f6a40c35cb6da4d99a",
    "root": "d7299a9b1f5aca35730c36dfe7ea28075708ac8266bf384fe8e2ef9c9aee69c7",
    "pose": "0223c352b308ba638a499cc5c92104da36cb1d04cea2f8ce61d54a2489f853f1",
}

# Reset the entire boundary layer (including bias), not arbitrary mismatches.
BOUNDARIES = {
    "tokenizer": (
        "pose_net.encoder.model.0.",
        "pose_net.decoder.model.6.",
        "pose_net.decoder.target_cond_blocks.0.",
        "pose_net.decoder.target_cond_blocks.2.",
    ),
    "root": ("backbone_net._proj_local_pose.",),
    "pose": ("backbone_net._proj_local_pose.",),
}


def transfer(model, stage, checkpoint, full_training=False):
    digest = sha256(checkpoint)
    if digest != CHECKPOINT_SHA256[stage]:
        raise ValueError(f"Not the pinned official {stage} checkpoint: {digest}")
    source = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)[
        "state_dict"
    ]
    target = model.state_dict()
    loaded, fresh, retained = [], [], []
    fsq = hasattr(getattr(model, "pose_net", None), "quantizer") and hasattr(
        model.pose_net.quantizer, "groups"
    )
    for key, value in target.items():
        if stage == "pose" and key.startswith("pose_net."):
            retained.append(key)
        elif fsq and key.startswith("pose_net.quantizer."):
            fresh.append(key)
        elif key.startswith(BOUNDARIES[stage]) or (
            full_training
            and stage == "pose"
            and key.startswith(
                (
                    "backbone_net._pose_token_emb.",
                    "backbone_net._proj_pose_output_logit.",
                )
            )
        ):
            if key not in source:
                raise ValueError(f"Unknown embodiment boundary: {key}")
            fresh.append(key)
        else:
            if key not in source or source[key].shape != value.shape:
                raise ValueError(f"Unexpected pretrained incompatibility: {key}")
            if not torch.isfinite(source[key]).all():
                raise ValueError(f"Nonfinite pretrained tensor: {key}")
            target[key] = source[key]
            loaded.append(key)
    extra = set(source) - set(target)
    if fsq:
        extra = {k for k in extra if not k.startswith("pose_net.quantizer.")}
    if extra:
        raise ValueError(f"Unexpected checkpoint tensors: {sorted(extra)}")
    model.load_state_dict(target, strict=True)
    return {
        "checkpoint_sha256": digest,
        "loaded": loaded,
        "new_embodiment_boundary": fresh,
        "retained_adapted_tokenizer": retained,
        "root_body_frozen": False,
        "tokenizer_frozen": False,
    }
