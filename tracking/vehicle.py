"""Kinematic bicycle model with a steering actuator that has limits."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Vehicle:
    wheelbase: float = 2.7                              # m, rear axle to front axle
    max_steer: float = float(np.deg2rad(35.0))          # rad
    max_steer_rate: float = float(np.deg2rad(40.0))     # rad/s

    def __post_init__(self):
        if self.wheelbase <= 0 or self.max_steer <= 0 or self.max_steer_rate <= 0:
            raise ValueError("wheelbase and steering limits must be positive")


@dataclass(frozen=True)
class State:
    """Pose of the rear axle, plus the current steering angle."""
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    steer: float = 0.0


def wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def step(vehicle: Vehicle, state: State, steer_command: float, speed: float, dt: float) -> State:
    """Advance one time step.

    The steering angle moves toward the command, limited in angle and in rate.
    With steering and speed held over the step the rear axle follows an exact
    circular arc, so the pose update has no integration error.
    """
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    target = float(np.clip(steer_command, -vehicle.max_steer, vehicle.max_steer))
    limit = vehicle.max_steer_rate * dt
    steer = state.steer + float(np.clip(target - state.steer, -limit, limit))

    curvature = np.tan(steer) / vehicle.wheelbase
    turn = speed * curvature * dt
    if abs(curvature) < 1e-9:
        x = state.x + speed * dt * np.cos(state.heading)
        y = state.y + speed * dt * np.sin(state.heading)
    else:
        x = state.x + (np.sin(state.heading + turn) - np.sin(state.heading)) / curvature
        y = state.y - (np.cos(state.heading + turn) - np.cos(state.heading)) / curvature
    return State(float(x), float(y), wrap_angle(state.heading + turn), steer)
