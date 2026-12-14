import unittest

import numpy as np

from tracking import Path, State, Vehicle, circle, figure_eight, lane_change, slalom, step, straight, wrap_angle


class PathGeometry(unittest.TestCase):
    def test_straight(self):
        path = straight(50.0)
        self.assertAlmostEqual(path.length, 50.0)
        np.testing.assert_allclose(path.heading, 0.0, atol=1e-12)
        np.testing.assert_allclose(path.curvature, 0.0, atol=1e-12)
        mid = path.at(12.5)
        self.assertAlmostEqual(mid.x, 12.5)
        self.assertAlmostEqual(mid.y, 0.0)

    def test_circle_has_constant_curvature(self):
        for radius in (8.0, 20.0, 50.0):
            path = circle(radius)
            self.assertAlmostEqual(path.length, 2 * np.pi * radius, delta=1e-3 * radius)
            np.testing.assert_allclose(path.curvature[2:-2], 1.0 / radius, rtol=1e-3)
            # Heading advances by a full turn without jumping.
            # The end headings are those of the first and last segments, half a segment in.
            self.assertAlmostEqual(path.heading[-1] - path.heading[0], 2 * np.pi, delta=0.25 / radius)
            self.assertTrue(np.all(np.diff(path.heading) > 0))

    def test_arc_length_is_monotone(self):
        for path in (lane_change(), slalom(), figure_eight(), circle()):
            self.assertTrue(np.all(np.diff(path.s) > 0))

    def test_lane_change_shape(self):
        path = lane_change(offset=3.5, lead_in=30.0, transition=30.0, lead_out=40.0)
        np.testing.assert_allclose(path.points[0], [0.0, 0.0])
        np.testing.assert_allclose(path.points[-1], [100.0, 3.5])
        self.assertAlmostEqual(path.at(path.length).heading, 0.0, places=6)
        self.assertLess(np.abs(path.curvature).max(), 0.03)

    def test_figure_eight_shape(self):
        size = 40.0
        path = figure_eight(size)
        # Starts and ends at the crossing point, and passes through it half way.
        np.testing.assert_allclose(path.points[0], [0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(path.points[-1], [0.0, 0.0], atol=1e-6)
        half = path.at(path.length / 2)
        self.assertLess(np.hypot(half.x, half.y), 0.05)
        self.assertAlmostEqual(np.abs(path.points[:, 0]).max(), size, delta=0.01)
        # Tightest turn of a lemniscate has radius size / 3.
        self.assertAlmostEqual(1.0 / np.abs(path.curvature).max(), size / 3.0, delta=0.2)
        # Evenly spaced.
        self.assertLess(np.ptp(np.diff(path.s)), 1e-3)

    def test_rejects_bad_input(self):
        for bad in ([[0, 0]], [[0, 0], [0, 0]], [[0, 0, 0], [1, 1, 1]], [0, 1, 2]):
            with self.assertRaises(ValueError):
                Path(bad)

    def test_interpolation_is_clamped(self):
        path = straight(10.0)
        self.assertAlmostEqual(path.at(-5.0).x, 0.0)
        self.assertAlmostEqual(path.at(99.0).x, 10.0)
        self.assertEqual(path.point_beyond(4.0), (4.0, 0.0))
        x, y = path.point_beyond(13.0)       # keeps going straight past the end
        self.assertAlmostEqual(x, 13.0)
        self.assertAlmostEqual(y, 0.0)


class Projection(unittest.TestCase):
    def test_signed_distance_on_a_straight_path(self):
        path = straight(50.0)
        left = path.project(20.0, 1.5)
        self.assertAlmostEqual(left.lateral, 1.5)
        self.assertAlmostEqual(left.s, 20.0)
        self.assertAlmostEqual(left.x, 20.0)
        right = path.project(31.3, -0.7)
        self.assertAlmostEqual(right.lateral, -0.7)
        self.assertAlmostEqual(right.s, 31.3)

    def test_clamps_at_the_ends(self):
        path = straight(50.0)
        self.assertAlmostEqual(path.project(-3.0, 0.0).s, 0.0)
        self.assertAlmostEqual(path.project(60.0, 2.0).s, 50.0)

    def test_circle(self):
        radius = 20.0
        path = circle(radius)
        rng = np.random.default_rng(0)
        for _ in range(100):
            angle = rng.uniform(0.2, 2 * np.pi - 0.2)
            r = radius + rng.uniform(-3.0, 3.0)
            # The circle's centre is (0, radius); it runs counter-clockwise from the origin.
            x, y = r * np.sin(angle), radius - r * np.cos(angle)
            proj = path.project(x, y)
            self.assertAlmostEqual(proj.lateral, radius - r, delta=2e-3)     # inside is the left side
            self.assertAlmostEqual(proj.s, radius * angle, delta=0.02)
            self.assertAlmostEqual(wrap_angle(proj.heading - angle), 0.0, delta=0.01)
            self.assertAlmostEqual(proj.curvature, 1.0 / radius, delta=1e-3)

    def test_hint_keeps_the_right_branch_at_a_crossing(self):
        path = figure_eight()
        # The origin lies on the path three times: at the start, half way and at the end.
        middle = path.length / 2
        self.assertAlmostEqual(path.project(0.3, 0.3, s_hint=0.0).s, 0.0, delta=1.0)
        self.assertAlmostEqual(path.project(0.3, 0.3, s_hint=middle).s, middle, delta=1.0)
        self.assertAlmostEqual(path.project(0.3, 0.3, s_hint=path.length).s, path.length, delta=1.0)

    def test_hinted_search_matches_full_search_away_from_crossings(self):
        path = slalom()
        rng = np.random.default_rng(1)
        for _ in range(100):
            s = rng.uniform(5.0, path.length - 5.0)
            p = path.at(s)
            x, y = p.x + rng.uniform(-1, 1), p.y + rng.uniform(-1, 1)
            full = path.project(x, y)
            hinted = path.project(x, y, s_hint=s)
            self.assertAlmostEqual(full.s, hinted.s, places=9)
            self.assertAlmostEqual(full.lateral, hinted.lateral, places=9)


class Bicycle(unittest.TestCase):
    def setUp(self):
        self.vehicle = Vehicle()

    def test_straight_line(self):
        state = State(1.0, 2.0, 0.5, 0.0)
        for _ in range(100):
            state = step(self.vehicle, state, 0.0, 10.0, 0.02)
        self.assertAlmostEqual(state.x, 1.0 + 20.0 * np.cos(0.5), places=9)
        self.assertAlmostEqual(state.y, 2.0 + 20.0 * np.sin(0.5), places=9)
        self.assertAlmostEqual(state.heading, 0.5, places=12)

    def test_constant_steer_drives_a_circle(self):
        steer = 0.3
        radius = self.vehicle.wheelbase / np.tan(steer)
        state = State(0.0, 0.0, 0.0, steer)
        speed, dt = 5.0, 0.02
        points = []
        for _ in range(int(round(2 * np.pi * radius / speed / dt))):
            state = step(self.vehicle, state, steer, speed, dt)
            points.append((state.x, state.y))
        points = np.array(points)
        # Every point is `radius` from the centre (0, radius): no drift at all.
        np.testing.assert_allclose(np.hypot(points[:, 0], points[:, 1] - radius), radius, atol=1e-9)
        self.assertLess(np.hypot(state.x, state.y), speed * dt)          # back at the start

    def test_step_size_does_not_change_the_arc(self):
        coarse = State(0.0, 0.0, 0.2, 0.25)
        fine = coarse
        coarse = step(self.vehicle, coarse, 0.25, 8.0, 0.5)
        for _ in range(50):
            fine = step(self.vehicle, fine, 0.25, 8.0, 0.01)
        np.testing.assert_allclose([coarse.x, coarse.y, coarse.heading], [fine.x, fine.y, fine.heading], atol=1e-9)

    def test_steering_limits(self):
        state = State()
        dt = 0.02
        previous = state.steer
        for _ in range(200):
            state = step(self.vehicle, state, 5.0, 5.0, dt)              # ask for far too much
            self.assertLessEqual(abs(state.steer - previous), self.vehicle.max_steer_rate * dt + 1e-12)
            self.assertLessEqual(abs(state.steer), self.vehicle.max_steer + 1e-12)
            previous = state.steer
        self.assertAlmostEqual(state.steer, self.vehicle.max_steer)

    def test_mirror_symmetry(self):
        left = right = State()
        for _ in range(100):
            left = step(self.vehicle, left, 0.4, 6.0, 0.02)
            right = step(self.vehicle, right, -0.4, 6.0, 0.02)
        self.assertAlmostEqual(left.x, right.x, places=12)
        self.assertAlmostEqual(left.y, -right.y, places=12)
        self.assertAlmostEqual(left.heading, -right.heading, places=12)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            step(self.vehicle, State(), 0.0, 5.0, 0.0)
        with self.assertRaises(ValueError):
            Vehicle(wheelbase=0.0)
        with self.assertRaises(ValueError):
            Vehicle(max_steer_rate=-1.0)

    def test_wrap_angle(self):
        for a in np.linspace(-20, 20, 201):
            w = wrap_angle(a)
            self.assertTrue(-np.pi <= w < np.pi)
            self.assertAlmostEqual(np.sin(w), np.sin(a), places=12)
            self.assertAlmostEqual(np.cos(w), np.cos(a), places=12)


if __name__ == "__main__":
    unittest.main()
