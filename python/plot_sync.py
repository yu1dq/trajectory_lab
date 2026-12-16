"""Offline hip, knee and ankle example with a shared sampling clock."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from trajectory import quintic_trajectory, synchronized_trajectory


def main():
    names = ["Hip", "Knee", "Ankle"]
    colors = ["#00796b", "#3454ad", "#bd5008"]
    targets = np.array([30., 60., 15.])
    limits = np.tile([60., 80., 300.], (3, 1))
    t, durations, q, v, a, j = synchronized_trajectory(np.zeros(3), targets, limits, 0.01)
    print("Individual minima (s):", durations)
    print("Shared duration (s):", t[-1], "Samples:", t.size)
    print("Midpoint (deg):", quintic_trajectory(t[-1]/2, t[-1], np.zeros(3), targets)[0])
    print("Maximum progress difference:", np.ptp(q / targets, axis=1).max())

    fig, grid = plt.subplots(3, 2, figsize=(10, 9), layout="constrained")
    fig.suptitle("Three joints, one clock", fontsize=18, weight="bold")
    timing, progress, *axes = grid.flat
    timing.barh(names, durations, color=colors, height=.54)
    timing.invert_yaxis()
    timing.axvline(t[-1], ls="--", color="#273142")
    timing.set_xlim(0, t[-1]*1.08)
    for i, d in enumerate(durations):
        timing.text(.07, i, f"{d:.4f} s", va="center", color="white", weight="bold")
    timing.set_title(f"Individual minima   |   shared {t[-1]:.2f} s")
    timing.set_xlabel("Duration (s)")
    progress.set_title("Travel completed (%)")
    for i, marker in enumerate(["o", "s", "^"]):
        progress.plot(t, 100*q[:, i]/targets[i], color=colors[i], marker=marker,
                      markevery=(i*6, 18), lw=1.4, label=names[i])
    progress.legend(frameon=False, loc="upper left")
    for ax, data, title in zip(axes, [q, v, a, j],
                               ["Position (°)", "Velocity (°/s)", "Acceleration (°/s²)", "Jerk (°/s³)"]):
        ax.set_title(title)
        for y, color in zip(data.T, colors):
            ax.plot(t, y, color=color, lw=2)
    for ax in [progress, *axes]:
        ax.axvline(t[-1]/2, color="#89919a", ls=":", lw=1)
        ax.set_xlim(0, t[-1])
        ax.set_xticks([0, .5, 1.145, 1.75, 2.29])
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=.18)
    for ax in grid.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(Path(__file__).resolve().parents[1] / "docs" / "sync.png", dpi=130)
    plt.show()


if __name__ == "__main__":
    main()
