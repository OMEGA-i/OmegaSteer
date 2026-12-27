import numpy as np
import pytest
from omega_steer.rolling import goal_frame_indices, terminal_velocity


def test_short_horizon_target_timestamps():
    np.testing.assert_array_equal(goal_frame_indices(32), [28, 29, 30, 31])
    np.testing.assert_array_equal(goal_frame_indices(64), [60, 61, 62, 63])
    with pytest.raises(ValueError):
        goal_frame_indices(20)


def test_terminal_velocities_match_actual_target_frames():
    # Distinct successive velocities expose a one-frame selection shift.
    positions = np.cumsum(np.arange(65, dtype=float))[:, None] / 25
    np.testing.assert_allclose(terminal_velocity(positions).ravel(), [61, 62, 63, 64])


def test_rolling_context_has_no_duplicate_released_frames():
    context_start = 0
    released = []
    for _ in range(10):
        frames = np.arange(context_start, context_start+32)
        chunk = frames[4:24]
        released.extend(chunk)
        context_start = chunk[-4]
    np.testing.assert_array_equal(np.diff(released), np.ones(199))


def test_shared_source_phase_and_terminal_derivative_frame():
    from omega_steer.rolling import source_window_bounds
    windows = [source_window_bounds(0, i, 644) for i in range(10)]
    assert windows[0] == (0, 65)
    assert windows[-1] == (180, 245)
    # The next context is exactly the previous release's final four frames.
    assert windows[1][0] == windows[0][0] + 24 - 4
    with pytest.raises(ValueError):
        source_window_bounds(600, 0, 644)
