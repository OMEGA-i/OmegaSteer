"""Timing contract for a 25 FPS, short-horizon receding Ω-Steer planner."""
import numpy as np

FPS = 25
CONTEXT_FRAMES = 4
RELEASE_FRAMES = 20
DEFAULT_HORIZON = 64


def goal_frame_indices(horizon=DEFAULT_HORIZON):
    """Target timestamps must move with the chosen prediction horizon."""
    if horizon % 4 or not CONTEXT_FRAMES + RELEASE_FRAMES <= horizon <= 64:
        raise ValueError('Horizon must be a multiple of four between 24 and 64')
    return np.arange(horizon - CONTEXT_FRAMES, horizon)


def terminal_velocity(positions, fps=FPS):
    """Four intervals for the four target poses at positions[-5:-1]."""
    if len(positions) < 5:
        raise ValueError('Five frames required to define four target velocities')
    return np.diff(positions[-5:], axis=0) * fps


def source_window_bounds(offset, iteration, source_frames, horizon=64):
    """Shared source timeline: four context frames, twenty released per replan.

    The extra frame defines the terminal local-root finite difference. Never
    wrap to a different phase when the source is exhausted.
    """
    start = offset + iteration * RELEASE_FRAMES
    end = start + horizon + 1
    if offset < 0 or iteration < 0 or end > source_frames:
        raise ValueError('Source window out of range')
    return start, end
