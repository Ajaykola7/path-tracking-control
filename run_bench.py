"""Compare the three controllers and draw the figure.

    python3 run_bench.py              # all tables and docs/tracking.png, about 20 seconds
    python3 run_bench.py --no-plot    # tables only (NumPy only)
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from tracking import LQR, PATHS, Noise, PurePursuit, Stanley, State, Vehicle, figure_eight, simulate

HERE = os.path.dirname(os.path.abspath(__file__))
VEHICLE = Vehicle()
NOISE = Noise(position=0.05, heading=float(np.deg2rad(0.5)))
SEEDS = range(5)


def controllers():
    return [PurePursuit(VEHICLE), Stanley(VEHICLE), LQR(VEHICLE)]


def offset_start(path) -> State:
    """One metre to the left of the path start, pointing 10 degrees away from it."""
    first = path.at(0.0)
    return State(first.x - np.sin(first.heading), first.y + np.cos(first.heading),
                 first.heading + np.deg2rad(10.0), 0.0)


def rate_limited_share(run) -> float:
    rate = np.abs(np.diff(run.steer) / np.diff(run.t))
    return float(np.mean(rate > 0.99 * VEHICLE.max_steer_rate))


def nominal_table(speed: float):
    lines = ["| Path | Controller | RMS error (m) | Max error (m) | Mean steering rate (deg/s) |", "|---|---|---|---|---|"]
    for name, make in PATHS.items():
        path = make()
        for controller in controllers():
            run = simulate(controller, path, VEHICLE, speed)
            assert run.completed
            lines.append("| %s | %s | %.3f | %.3f | %.1f |" % (
                name, controller.name, run.rms_cross_track, run.max_cross_track, np.rad2deg(run.mean_steer_rate)))
    return lines


def speed_table(speeds):
    path = figure_eight()
    lines = ["| Controller | " + " | ".join("%g m/s" % v for v in speeds) + " |", "|---|" + "---|" * len(speeds)]
    for controller in controllers():
        cells = []
        for speed in speeds:
            run = simulate(controller, path, VEHICLE, speed)
            cells.append("%.3f" % run.rms_cross_track if run.completed else "lost")
        lines.append("| %s | %s |" % (controller.name, " | ".join(cells)))
    return lines


def disturbed_table(speed: float):
    lines = ["| Path | Controller | Finished | RMS error after 40 m (m) | Mean steering rate (deg/s) | Time at the rate limit |",
             "|---|---|---|---|---|---|"]
    for name, make in PATHS.items():
        path = make()
        for controller in controllers():
            done, rms, effort, limited = 0, [], [], []
            for seed in SEEDS:
                run = simulate(controller, path, VEHICLE, speed, start=offset_start(path), noise=NOISE, seed=seed)
                done += run.completed
                rms.append(float(np.sqrt(np.mean(run.cross_track[run.s > 40.0] ** 2))))
                effort.append(np.rad2deg(run.mean_steer_rate))
                limited.append(rate_limited_share(run))
            lines.append("| %s | %s | %d/%d | %.3f | %.1f | %.0f%% |" % (
                name, controller.name, done, len(SEEDS), np.mean(rms), np.mean(effort), 100 * np.mean(limited)))
    return lines


def tuning_table(speed: float):
    path = figure_eight()
    lines = ["| LQR steering cost | Gain on sideways error | Ideal RMS error (m) | Finished with noise and a bad start | Time at the rate limit |",
             "|---|---|---|---|---|"]
    for r_steer in (20.0, 100.0, 300.0):
        ideal = simulate(LQR(VEHICLE, r_steer=r_steer), path, VEHICLE, speed)
        done, limited = 0, []
        for seed in SEEDS:
            run = simulate(LQR(VEHICLE, r_steer=r_steer), path, VEHICLE, speed,
                           start=offset_start(path), noise=NOISE, seed=seed)
            done += run.completed
            limited.append(rate_limited_share(run))
        gain = LQR(VEHICLE, r_steer=r_steer).gain(speed)[0, 0]
        lines.append("| %g%s | %.3f | %.4f | %d/%d | %.0f%% |" % (
            r_steer, " (default)" if r_steer == 100.0 else "", gain, ideal.rms_cross_track,
            done, len(SEEDS), 100 * np.mean(limited)))
    return lines


def plot(out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Pure pursuit": "#d95f02", "Stanley": "#7570b3", "LQR": "#1b9e77"}
    path = figure_eight()
    fig = plt.figure(figsize=(11.5, 5.4))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25])

    ax = fig.add_subplot(grid[:, 0])
    ax.plot(path.points[:, 0], path.points[:, 1], color="#222222", lw=2)
    for s in (20.0, 75.0, 125.0, 180.0):
        p, q = path.at(s), path.at(s + 2.0)
        ax.annotate("", xy=(q.x, q.y), xytext=(p.x, p.y), arrowprops=dict(arrowstyle="-|>", color="#222222", lw=2))
    ax.scatter([0], [0], s=60, color="#bf616a", zorder=5, label="Start and finish")
    ax.set_aspect("equal")
    ax.set_title("Figure-eight reference path (%.0f m)" % path.length)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", frameon=False)

    ax_nominal = fig.add_subplot(grid[0, 1])
    ax_recover = fig.add_subplot(grid[1, 1])
    for controller in controllers():
        run = simulate(controller, path, VEHICLE, 10.0)
        ax_nominal.plot(run.s, run.cross_track, color=colors[controller.name], lw=1.8, label=controller.name)
        run = simulate(controller, path, VEHICLE, 10.0, start=offset_start(path), noise=NOISE, seed=0)
        keep = run.s <= 60.0
        ax_recover.plot(run.s[keep], run.cross_track[keep], color=colors[controller.name], lw=1.8)
    ax_nominal.axhline(0.0, color="#999999", lw=0.8)
    ax_nominal.set_title("Sideways error over one lap at 10 m/s, ideal conditions")
    ax_nominal.set_ylabel("error (m)")
    ax_nominal.grid(alpha=0.25)
    ax_nominal.legend(frameon=False, ncol=3, loc="lower center", fontsize=8)
    ax_recover.axhline(0.0, color="#999999", lw=0.8)
    ax_recover.set_title("Recovery from 1 m off the path, with sensor noise")
    ax_recover.set_xlabel("distance along the path (m)")
    ax_recover.set_ylabel("error (m)")
    ax_recover.grid(alpha=0.25)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-plot", action="store_true", help="skip the figure (no matplotlib needed)")
    args = parser.parse_args()

    sections = [
        ("Ideal conditions, 10 m/s", nominal_table(10.0)),
        ("Figure-eight, RMS error (m) against speed", speed_table([5.0, 10.0, 15.0])),
        ("Noisy pose and a start 1 m off the path, 10 m/s, mean of 5 seeds", disturbed_table(10.0)),
        ("LQR tuning on the figure-eight at 15 m/s", tuning_table(15.0)),
    ]
    text = "\n".join("### %s\n\n%s\n" % (title, "\n".join(lines)) for title, lines in sections)
    print(text)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "benchmark.md"), "w") as f:
        f.write(text)
    if not args.no_plot:
        out = os.path.join(HERE, "docs", "tracking.png")
        plot(out)
        print("wrote", out)


if __name__ == "__main__":
    main()
