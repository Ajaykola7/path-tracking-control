"""A reference path: a dense polyline with arc length, heading and curvature."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Projection:
    """The closest point on the path to some position."""
    s: float            # arc length along the path
    x: float
    y: float
    heading: float      # path direction there, radians
    curvature: float    # 1/m, positive when the path turns left
    lateral: float      # signed distance from the path: positive when the position is to its left


class Path:
    def __init__(self, points):
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
            raise ValueError("a path needs at least two (x, y) points")
        seg = np.diff(pts, axis=0)
        seg_len = np.hypot(seg[:, 0], seg[:, 1])
        if np.any(seg_len <= 0.0):
            raise ValueError("consecutive path points must be distinct")
        self.points = pts
        self._seg = seg
        self._seg_len = seg_len
        self.s = np.concatenate([[0.0], np.cumsum(seg_len)])
        # Heading at each point: the mean of the two segments that meet there,
        # unwrapped so it never jumps by 2 pi.
        seg_heading = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
        heading = np.empty(len(pts))
        heading[0], heading[-1] = seg_heading[0], seg_heading[-1]
        heading[1:-1] = 0.5 * (seg_heading[:-1] + seg_heading[1:])
        self.heading = heading
        self.curvature = np.gradient(heading, self.s)

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def _segment_at(self, s: float):
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self._seg_len) - 1))
        return i, (s - self.s[i]) / self._seg_len[i]

    def _blend(self, i: int, t: float, lateral: float) -> Projection:
        point = self.points[i] + t * self._seg[i]
        return Projection(
            s=float(self.s[i] + t * self._seg_len[i]),
            x=float(point[0]),
            y=float(point[1]),
            heading=float(self.heading[i] + t * (self.heading[i + 1] - self.heading[i])),
            curvature=float(self.curvature[i] + t * (self.curvature[i + 1] - self.curvature[i])),
            lateral=lateral,
        )

    def at(self, s: float) -> Projection:
        """The path at arc length s (clamped to the path)."""
        i, t = self._segment_at(s)
        return self._blend(i, t, 0.0)

    def point_beyond(self, s: float):
        """Like at(s), but past the end it keeps going straight along the final heading."""
        if s <= self.length:
            p = self.at(s)
            return p.x, p.y
        extra = s - self.length
        direction = self._seg[-1] / self._seg_len[-1]
        end = self.points[-1] + extra * direction
        return float(end[0]), float(end[1])

    def project(self, x: float, y: float, s_hint: Optional[float] = None,
                back: float = 5.0, ahead: float = 20.0) -> Projection:
        """Closest point on the path to (x, y).

        With s_hint only the stretch from `back` metres behind it to `ahead`
        metres in front is searched. That is faster, and it keeps the answer
        on the right branch where a path crosses itself.
        """
        if s_hint is None:
            lo, hi = 0, len(self._seg_len)
        else:
            lo, _ = self._segment_at(s_hint - back)
            hi, _ = self._segment_at(s_hint + ahead)
            hi += 1
        a = self.points[lo:hi]
        d = self._seg[lo:hi]
        rel = np.array([x, y]) - a
        t = np.clip((rel[:, 0] * d[:, 0] + rel[:, 1] * d[:, 1]) / self._seg_len[lo:hi] ** 2, 0.0, 1.0)
        gap = rel - t[:, None] * d
        k = int(np.argmin(gap[:, 0] ** 2 + gap[:, 1] ** 2))
        i = lo + k
        # Cross product of the segment direction with the offset: positive on the left.
        lateral = float((d[k, 0] * gap[k, 1] - d[k, 1] * gap[k, 0]) / self._seg_len[i])
        return self._blend(i, float(t[k]), lateral)


# ---- ready-made paths --------------------------------------------------------

def straight(length: float = 100.0, spacing: float = 0.2) -> Path:
    n = max(2, int(round(length / spacing)) + 1)
    x = np.linspace(0.0, length, n)
    return Path(np.stack([x, np.zeros(n)], axis=1))


def circle(radius: float = 20.0, laps: float = 1.0, spacing: float = 0.2) -> Path:
    """Counter-clockwise circle starting at the origin, heading along +x."""
    total = 2.0 * np.pi * laps
    n = max(8, int(round(radius * total / spacing)) + 1)
    a = np.linspace(0.0, total, n)
    return Path(np.stack([radius * np.sin(a), radius * (1.0 - np.cos(a))], axis=1))


def lane_change(offset: float = 3.5, lead_in: float = 30.0, transition: float = 30.0,
                lead_out: float = 40.0, spacing: float = 0.2) -> Path:
    """Straight, a smooth sideways shift, then straight again."""
    total = lead_in + transition + lead_out
    x = np.linspace(0.0, total, int(round(total / spacing)) + 1)
    u = np.clip((x - lead_in) / transition, 0.0, 1.0)
    y = offset * (10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5)
    return Path(np.stack([x, y], axis=1))


def slalom(amplitude: float = 4.0, wavelength: float = 60.0, waves: float = 3.0, spacing: float = 0.2) -> Path:
    """A sine wave: the path keeps swapping between left and right turns."""
    total = wavelength * waves
    x = np.linspace(0.0, total, int(round(total / spacing)) + 1)
    y = amplitude * (1.0 - np.cos(2.0 * np.pi * x / wavelength)) / 2.0
    return Path(np.stack([x, y], axis=1))


def figure_eight(size: float = 40.0, spacing: float = 0.2) -> Path:
    """Lemniscate of Bernoulli: a figure-eight whose curvature changes smoothly.

    It crosses itself in the middle. The tightest turn has radius size / 3.
    """
    a = np.linspace(-0.5 * np.pi, 1.5 * np.pi, 4000)
    denom = 1.0 + np.sin(a) ** 2
    dense = np.stack([size * np.cos(a) / denom, size * np.sin(a) * np.cos(a) / denom], axis=1)
    # Resample at even arc-length spacing.
    seg = np.hypot(*np.diff(dense, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    even = np.linspace(0.0, s[-1], int(round(s[-1] / spacing)) + 1)
    return Path(np.stack([np.interp(even, s, dense[:, 0]), np.interp(even, s, dense[:, 1])], axis=1))


PATHS = {
    "lane_change": lane_change,
    "slalom": slalom,
    "figure_eight": figure_eight,
}
