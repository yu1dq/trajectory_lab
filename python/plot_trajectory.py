import numpy as np
import matplotlib.pyplot as plt

from trajectory import quintic_trajectory

# Parameters
q0 = 0.0
qf = 90.0
T = 3.0

# Sampling time
dt = 0.01

# Generate time samples, including both endpoints
t = np.linspace(0, T, int(round(T / dt)) + 1)

# Calculate trajectory
q, dq, ddq, jerk = quintic_trajectory(t, T, q0, qf, include_jerk=True)

# Visualization
fig, axes = plt.subplots(4, 1, figsize=(9, 10),
                         sharex=True)

axes[0].plot(t, q)
axes[0].set_ylabel("Position (deg)")

axes[1].plot(t, dq)
axes[1].set_ylabel("Velocity (deg/s)")

axes[2].plot(t, ddq)
axes[2].set_ylabel("Acceleration (deg/s²)")

axes[3].plot(t, jerk, color="tab:orange")
axes[3].axhline(0, color="gray", linestyle="--", linewidth=1)
axes[3].set_ylabel("Jerk (deg/s³)")
axes[3].set_xlabel("Time (s)")

for ax in axes:
    ax.grid(True)

plt.tight_layout()
plt.show()
