"""Closed-loop simulation and the metrics computed from a run."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .path import Path
from .vehicle import State, Vehicle, step, wrap_angle


@dataclass(frozen=True)
class Noise:
    """Standard deviation of the pose measurement the controller sees."""
    position: float = 0.0       # m
    heading: float = 0.0        # rad


@dataclass
class Run:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    steer: np.ndarray               # actual steering angle
    steer_command: np.ndarray       # what the controller asked for
    cross_track: np.ndarray         # true signed sideways error of the rear axle, m
    heading_error: np.ndarray       # true heading error, rad
    s: np.ndarray                   # progress along the path, m
    completed: bool                 # reached the end without leaving the path

    @property
    def rms_cross_track(self) -> float:
        return float(np.sqrt(np.mean(self.cross_track ** 2)))

    @property
    def max_cross_track(self) -> float:
        return float(np.max(np.abs(self.cross_track)))

    @property
    def rms_heading_error(self) -> float:
        return float(np.sqrt(np.mean(self.heading_error ** 2)))

    @property
    def mean_steer_rate(self) -> float:
        """Average absolute steering speed, rad/s: how hard the actuator works."""
        if len(self.t) < 2:
            return 0.0
        return float(np.mean(np.abs(np.diff(self.steer) / np.diff(self.t))))


def simulate(
    controller,
    path: Path,
    vehicle: Vehicle,
    speed: float,
    dt: float = 0.02,
    start: Optional[State] = None,
    noise: Optional[Noise] = None,
    seed: int = 0,
    max_time: Optional[float] = None,
    lost_distance: float = 10.0,
    start_s: Optional[float] = 0.0,
) -> Run:
    """Drive the path once. The run stops at the end of the path, when the
    vehicle is more than `lost_distance` from it, or at `max_time`.

    `start` defaults to the first point of the path. `start_s` is how far
    along the path the vehicle begins (None: search the whole path for the
    nearest point, which is ambiguous where a path crosses itself).
    """
    if speed <= 0.0:
        raise ValueError("speed must be positive")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    noise = noise or Noise()
    rng = np.random.default_rng(seed)
    if start is None:
        first = path.at(0.0)
        start = State(first.x, first.y, wrap_angle(first.heading), 0.0)
    if max_time is None:
        max_time = 2.0 * path.length / speed + 10.0

    controller.reset(start_s)
    state = start
    log = {k: [] for k in ("t", "x", "y", "heading", "steer", "steer_command", "cross_track", "heading_error", "s")}
    s_hint: Optional[float] = start_s
    completed = False
    t = 0.0
    command = 0.0
    while True:
        truth = path.project(state.x, state.y, s_hint)
        s_hint = truth.s
        log["t"].append(t)
        log["x"].append(state.x)
        log["y"].append(state.y)
        log["heading"].append(state.heading)
        log["steer"].append(state.steer)
        log["steer_command"].append(command)
        log["cross_track"].append(truth.lateral)
        log["heading_error"].append(wrap_angle(state.heading - truth.heading))
        log["s"].append(truth.s)

        if truth.s >= path.length - 1e-6:
            completed = True
            break
        if abs(truth.lateral) > lost_distance or t >= max_time:
            break

        measured = State(
            state.x + rng.normal(0.0, noise.position) if noise.position > 0 else state.x,
            state.y + rng.normal(0.0, noise.position) if noise.position > 0 else state.y,
            wrap_angle(state.heading + rng.normal(0.0, noise.heading)) if noise.heading > 0 else state.heading,
            state.steer,
        )
        command = float(np.clip(controller.steer(measured, path, speed), -vehicle.max_steer, vehicle.max_steer))
        state = step(vehicle, state, command, speed, dt)
        t += dt

    return Run(completed=completed, **{k: np.array(v) for k, v in log.items()})
