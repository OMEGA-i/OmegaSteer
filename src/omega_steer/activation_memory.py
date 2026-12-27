"""Recompute pose Transformer activations while preserving one full-window batch."""

import torch
from torch.utils.checkpoint import checkpoint


def install(model, count=None):
    encoder = model.backbone_net._transformer_model
    total = len(encoder.layers)
    count = total if count is None else count
    if not 0 <= count <= total:
        raise ValueError(f"Checkpoint layer count must be within 0..{total}")
    selected = [i * total // count for i in range(count)]
    for index in selected:
        layer = encoder.layers[index]
        if getattr(layer, "soma_activation_checkpoint", False):
            continue
        original = layer.forward

        def forward(*args, _original=original, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(
                    _original,
                    *args,
                    use_reentrant=False,
                    preserve_rng_state=True,
                    **kwargs,
                )
            return _original(*args, **kwargs)

        layer.forward = forward
        layer.soma_activation_checkpoint = True

    return selected
