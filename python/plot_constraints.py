"""Compare continuous and clock-aligned quintic moves."""
import matplotlib.pyplot as plt
import numpy as np

from trajectory import duration_bounds, minimum_duration, quintic_trajectory, required_ticks


def main():
    q0, qf, dt = 0.0, 90.0, 0.01
    limits = (60, 80, 300)
    bounds = duration_bounds(q0, qf, *limits)
    shortest = minimum_duration(q0, qf, *limits)
    if shortest == 0:
        print("No motion required.")
        return
    ticks = required_ticks(shortest, dt)
    print({name: round(float(value), 7) for name, value in bounds.items()})
    print(f"Active limit: {max(bounds, key=bounds.get)}, {ticks} intervals")
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, layout="constrained")
    fig.suptitle("Quintic motion   |   0° to 90°   |   10 ms clock", fontsize=15)
    for duration, count, label, color, style in [
        (3.0, 300, "Baseline", "#788395", "-"),
        (shortest, 1200, "Minimum", "#007f80", "-"),
        (ticks * dt, ticks, "Clock", "#d56a13", "--"),
    ]:
        t = np.linspace(0, duration, count + 1)
        curves = quintic_trajectory(t, duration, q0, qf, include_jerk=True)[1:]
        for ax, y in zip(axes, curves):
            ax.plot(t, y, style, color=color, label=f"{label}  {duration:g} s")
    for ax, name, unit, limit in zip(axes, bounds, ("°/s", "°/s²", "°/s³"), limits):
        ax.set_ylabel(f"{name} ({unit})")
        for value in (limit, -limit):
            ax.axhline(value, color="crimson", ls=":", lw=1.5)
        ax.grid(alpha=0.2)
        ax.set_yticks([-limit, -limit/2, 0, limit/2, limit])
    axes[0].legend(loc="lower center", ncol=3, fontsize=9)
    axes[-1].set_xlabel("Time (s)     |     Dotted lines show limits")
    for duration in ((ticks-1)*dt, shortest, ticks*dt):
        if duration <= 0:
            continue
        # Include exact extremum times even when they fall between ticks.
        s = np.array([0, (1-1/np.sqrt(3))/2, 0.5, (1+1/np.sqrt(3))/2, 1])
        values = quintic_trajectory(s*duration, duration, q0, qf, include_jerk=True)
        peaks = np.max(np.abs(values[1:]), axis=1)
        print(f"{duration:g} s: peaks {peaks}, feasible={np.all(peaks <= limits)}")
    plt.show()


if __name__ == "__main__":
    main()
