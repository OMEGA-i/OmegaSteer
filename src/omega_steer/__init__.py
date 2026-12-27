"""Independent 25 FPS Ω-Steer robot planners for 50 Hz Ω-Tracker policies."""

try:
    import torch

    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda obj, *args, **kwargs: obj  # type: ignore[attr-defined]
except ImportError:
    pass
