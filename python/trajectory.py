import numpy as np


def quintic_trajectory(t, T, q0, qf, *, include_jerk=False):
    """Return position, velocity, acceleration and optionally one-sided endpoint jerk."""
    if T <= 0:
        raise ValueError("Duration must be positive")

    # Normalized time
    s = np.clip(np.asarray(t) / T, 0.0, 1.0)

    # Total displacement
    delta_q = qf - q0

    # Position
    q = q0 + delta_q * (
        10*s**3 - 15*s**4 + 6*s**5
    )

    # Velocity
    dq = delta_q / T * (
        30*s**2 - 60*s**3 + 30*s**4
    )

    # Acceleration
    ddq = delta_q / T**2 * (
        60*s - 180*s**2 + 120*s**3
    )

    if include_jerk:
        # Clipping alone would extend the endpoint jerk into the holds.
        time = np.asarray(t)
        jerk = delta_q / T**3 * (60 - 360*s + 360*s**2)
        jerk = np.where((time < 0) | (time > T), 0.0, jerk)
        return q, dq, ddq, jerk

    return q, dq, ddq


def duration_bounds(q0, qf, v_max, a_max, j_max):
    """Return duration lower bounds in seconds for the rest-to-rest quintic."""
    if not np.isfinite([q0, qf, v_max, a_max, j_max]).all():
        raise ValueError("Inputs must be finite")
    if min(v_max, a_max, j_max) <= 0:
        raise ValueError("Limits must be positive")
    distance = abs(qf - q0)
    return {
        "Velocity": 1.875 * distance / v_max,
        "Acceleration": np.sqrt(10 * distance / (np.sqrt(3) * a_max)),
        "Jerk": np.cbrt(60 * distance / j_max),
    }


def minimum_duration(q0, qf, v_max, a_max, j_max):
    """Zero means no move is needed. Skip trajectory generation in that case."""
    return max(duration_bounds(q0, qf, v_max, a_max, j_max).values())


def required_ticks(duration, dt):
    """Round up to whole periods without adding a tick at a grid boundary."""
    if not np.isfinite([duration, dt]).all() or duration < 0 or dt <= 0:
        raise ValueError("Expected finite nonnegative duration and positive period")
    ticks = int(duration / dt)
    return ticks + int(ticks * dt < duration)


def synchronized_trajectory(q0, qf, limits, dt):
    """Return time, individual minimum durations and four (samples, joints) arrays.

    Each row of limits contains the velocity, acceleration and jerk bounds.
    All joints share the same normalized quintic progress.
    """
    start, end, bounds = [np.asarray(x, dtype=float) for x in (q0, qf, limits)]
    if start.ndim != 1 or not start.size or end.shape != start.shape:
        raise ValueError("Expected matching, nonempty joint vectors")
    if bounds.shape != (start.size, 3):
        raise ValueError("Expected one row of three limits per joint")
    durations = np.array([minimum_duration(a, b, *row)
                          for a, b, row in zip(start, end, bounds)])
    ticks = required_ticks(durations.max(), dt)
    if ticks == 0:
        zero = np.zeros((1, start.size))
        return np.array([0.0]), durations, start[None, :], zero, zero.copy(), zero.copy()

    time = np.arange(ticks + 1) * dt
    # A time column broadcasts against the row of joint displacements.
    curves = quintic_trajectory(time[:, None], time[-1], start, end, include_jerk=True)
    return time, durations, *curves
