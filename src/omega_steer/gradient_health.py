"""Reject gradients that native norm clipping would silently turn into zeros."""
import torch


def check_gradient_health(parameters):
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        raise FloatingPointError('No gradients reached the optimizer')
    if not torch.stack([torch.isfinite(g).all() for g in grads]).all():
        raise FloatingPointError('Nonfinite gradient; stopping without sanitizing')
    # Match native FP32 norm clipping, including its reduction overflow. Finite
    # elements alone do not imply a finite norm. Never silently zero this case.
    native_norm = torch.stack([g.norm() for g in grads]).norm()
    if not torch.isfinite(native_norm):
        raise FloatingPointError(
            'Gradient norm overflow despite finite elements; native clipping would '
            'erase gradients. Stop before clipping/optimizer update.'
        )
    return native_norm
