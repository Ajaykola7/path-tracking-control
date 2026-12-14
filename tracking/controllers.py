"""Three steering controllers for following a path at a given speed.

Each has steer(state, path, speed) -> steering angle command, and reset(s).
They remember how far along the path the vehicle is, which keeps them on the
right branch where a path crosses itself. Call reset() before a new run: it
assumes the run begins at the start of the path. Pass reset(s) to begin
somewhere else, or reset(None) to search the whole path for the nearest point.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .path import Path
from .vehicle import State, Vehicle, wrap_angle


class PurePursuit:
    """Aim at a point on the path a little way ahead and drive the arc that
    passes through it. Simple and smooth, but it cuts the inside of corners."""

    name = "Pure pursuit"

    def __init__(self, vehicle: Vehicle, lookahead_time: float = 0.8,
                 min_lookahead: float = 3.0, max_lookahead: float = 20.0):
        if lookahead_time <= 0 or min_lookahead <= 0 or max_lookahead < min_lookahead:
            raise ValueError("lookahead settings must be positive and ordered")
        self.vehicle = vehicle
        self.lookahead_time = lookahead_time
        self.min_lookahead = min_lookahead
        self.max_lookahead = max_lookahead
        self._s: Optional[float] = 0.0

    def reset(self, s: Optional[float] = 0.0) -> None:
        self._s = s

    def steer(self, state: State, path: Path, speed: float) -> float:
        nearest = path.project(state.x, state.y, self._s)
        self._s = nearest.s
        lookahead = float(np.clip(self.lookahead_time * abs(speed), self.min_lookahead, self.max_lookahead))
        tx, ty = path.point_beyond(nearest.s + lookahead)
        dx, dy = tx - state.x, ty - state.y
        distance = float(np.hypot(dx, dy))
        if distance < 1e-6:
            return 0.0
        alpha = np.arctan2(dy, dx) - state.heading
        return float(np.arctan2(2.0 * self.vehicle.wheelbase * np.sin(alpha), distance))


class Stanley:
    """Steer the front axle: cancel the heading error, plus a term that grows
    with the sideways error and shrinks with speed (Thrun et al., 2006)."""

    name = "Stanley"

    def __init__(self, vehicle: Vehicle, gain: float = 1.5, softening: float = 1.0):
        if gain <= 0 or softening < 0:
            raise ValueError("gain must be positive and softening non-negative")
        self.vehicle = vehicle
        self.gain = gain
        self.softening = softening
        self._s: Optional[float] = 0.0

    def reset(self, s: Optional[float] = 0.0) -> None:
        self._s = s

    def steer(self, state: State, path: Path, speed: float) -> float:
        front_x = state.x + self.vehicle.wheelbase * np.cos(state.heading)
        front_y = state.y + self.vehicle.wheelbase * np.sin(state.heading)
        nearest = path.project(front_x, front_y, self._s)
        self._s = nearest.s
        heading_error = wrap_angle(nearest.heading - state.heading)
        # Left of the path (lateral > 0) means steer right (negative).
        return float(heading_error + np.arctan2(-self.gain * nearest.lateral, self.softening + abs(speed)))


def solve_dare(A, B, Q, R, tolerance: float = 1e-12, max_iterations: int = 100000) -> np.ndarray:
    """Discrete algebraic Riccati equation by value iteration.

    Each pass is one more step of look-ahead. The update is written as a sum of
    positive semi-definite terms, K' R K + (A - B K)' P (A - B K) + Q, which is
    the same thing as the textbook form but does not lose precision to
    cancellation when P is large.
    """
    A, B, Q, R = (np.atleast_2d(np.asarray(m, dtype=float)) for m in (A, B, Q, R))
    P = Q.copy()
    for _ in range(max_iterations):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        closed = A - B @ K
        P_next = Q + K.T @ R @ K + closed.T @ P @ closed
        P_next = 0.5 * (P_next + P_next.T)
        if np.max(np.abs(P_next - P)) <= tolerance * max(1.0, float(np.max(np.abs(P_next)))):
            return P_next
        P = P_next
    raise RuntimeError("the Riccati iteration did not converge")


def lqr_gain(A, B, Q, R) -> np.ndarray:
    """Optimal state-feedback gain K for x[k+1] = A x[k] + B u[k], u = -K x."""
    A, B, Q, R = (np.atleast_2d(np.asarray(m, dtype=float)) for m in (A, B, Q, R))
    P = solve_dare(A, B, Q, R)
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


class LQR:
    """Linear-quadratic regulator on the error dynamics, with feedforward.

    State: sideways error e and heading error th, both measured at the rear
    axle. For small errors, e' = v th and th' = (v / L) u, where u is the
    steering angle on top of the feedforward atan(L * curvature) that would
    hold the path's curve by itself. The gain is the optimal one for that model.

    r_steer sets how expensive steering is. A small value gives tight gains
    that track better in ideal conditions but turn sensor noise into steering
    demand, which a rate-limited actuator cannot follow (see the README).
    """

    name = "LQR"

    def __init__(self, vehicle: Vehicle, dt: float = 0.02,
                 q_lateral: float = 1.0, q_heading: float = 2.0, r_steer: float = 100.0):
        if dt <= 0 or q_lateral <= 0 or q_heading < 0 or r_steer <= 0:
            raise ValueError("dt and the cost weights must be positive")
        self.vehicle = vehicle
        self.dt = dt
        self.Q = np.diag([q_lateral, q_heading])
        self.R = np.array([[r_steer]])
        self._s: Optional[float] = 0.0
        self._gain_cache: Optional[Tuple[float, np.ndarray]] = None

    def reset(self, s: Optional[float] = 0.0) -> None:
        self._s = s

    def model(self, speed: float):
        A = np.array([[1.0, speed * self.dt], [0.0, 1.0]])
        B = np.array([[0.0], [speed * self.dt / self.vehicle.wheelbase]])
        return A, B

    def gain(self, speed: float) -> np.ndarray:
        if self._gain_cache is None or self._gain_cache[0] != speed:
            A, B = self.model(speed)
            self._gain_cache = (speed, lqr_gain(A, B, self.Q, self.R))
        return self._gain_cache[1]

    def steer(self, state: State, path: Path, speed: float) -> float:
        nearest = path.project(state.x, state.y, self._s)
        self._s = nearest.s
        error = np.array([nearest.lateral, wrap_angle(state.heading - nearest.heading)])
        feedforward = np.arctan(self.vehicle.wheelbase * nearest.curvature)
        return float(feedforward - (self.gain(speed) @ error)[0])
