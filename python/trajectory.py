import numpy as np


def quintic_trajectory(t, T, q0, qf):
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

    return q, dq, ddq
