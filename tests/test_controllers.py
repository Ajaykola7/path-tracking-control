import unittest

import numpy as np

from tracking import (
    LQR,
    Noise,
    PurePursuit,
    Stanley,
    State,
    Vehicle,
    circle,
    figure_eight,
    lane_change,
    lqr_gain,
    simulate,
    slalom,
    solve_dare,
    straight,
)

VEHICLE = Vehicle()


def controllers():
    return [PurePursuit(VEHICLE), Stanley(VEHICLE), LQR(VEHICLE)]


def offset_start(path, lateral=1.0, heading_deg=10.0):
    first = path.at(0.0)
    return State(first.x - lateral * np.sin(first.heading), first.y + lateral * np.cos(first.heading),
                 first.heading + np.deg2rad(heading_deg), 0.0)


class Riccati(unittest.TestCase):
    def test_solution_satisfies_the_equation(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            n, m = int(rng.integers(1, 5)), int(rng.integers(1, 3))
            A = rng.normal(size=(n, n)) * 0.6
            B = rng.normal(size=(n, m))
            Q = np.eye(n) * rng.uniform(0.5, 2.0)
            R = np.eye(m) * rng.uniform(0.5, 2.0)
            P = solve_dare(A, B, Q, R)
            residual = Q + A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A) - P
            self.assertLess(np.abs(residual).max(), 1e-8)
            np.testing.assert_allclose(P, P.T, atol=1e-9)
            self.assertGreater(np.linalg.eigvalsh(P).min(), 0.0)
            K = lqr_gain(A, B, Q, R)
            self.assertLess(np.abs(np.linalg.eigvals(A - B @ K)).max(), 1.0)       # closed loop is stable

    def test_scalar_case_has_a_closed_form(self):
        # x' = x + u, cost x^2 + u^2: P solves P^2 - P - 1 = 0, the golden ratio.
        P = solve_dare([[1.0]], [[1.0]], [[1.0]], [[1.0]])
        self.assertAlmostEqual(P[0, 0], (1 + np.sqrt(5)) / 2, places=9)
        self.assertAlmostEqual(lqr_gain([[1.0]], [[1.0]], [[1.0]], [[1.0]])[0, 0], P[0, 0] / (1 + P[0, 0]), places=9)

    def test_matches_scipy_when_available(self):
        try:
            from scipy.linalg import solve_discrete_are
        except ImportError:
            self.skipTest("scipy is not installed")
        lqr = LQR(VEHICLE)
        for speed in (2.0, 5.0, 10.0, 20.0):
            A, B = lqr.model(speed)
            np.testing.assert_allclose(solve_dare(A, B, lqr.Q, lqr.R), solve_discrete_are(A, B, lqr.Q, lqr.R),
                                       rtol=1e-6)

    def test_tracking_gain_is_stabilising_and_signed(self):
        lqr = LQR(VEHICLE)
        for speed in (2.0, 5.0, 10.0, 20.0):
            A, B = lqr.model(speed)
            K = lqr.gain(speed)
            self.assertEqual(K.shape, (1, 2))
            self.assertTrue(np.all(K > 0))          # left of the path or pointing left -> steer right
            self.assertLess(np.abs(np.linalg.eigvals(A - B @ K)).max(), 1.0)

    def test_cheaper_steering_gives_tighter_gains(self):
        soft = LQR(VEHICLE, r_steer=300.0).gain(10.0)
        tight = LQR(VEHICLE, r_steer=20.0).gain(10.0)
        self.assertTrue(np.all(tight > soft))


class Convergence(unittest.TestCase):
    def test_recovers_from_an_offset_on_a_straight(self):
        path = straight(150.0)
        for speed in (5.0, 10.0):
            for side in (1.0, -1.0):
                for controller in controllers():
                    run = simulate(controller, path, VEHICLE, speed,
                                   start=offset_start(path, lateral=2.0 * side, heading_deg=15.0 * side))
                    self.assertTrue(run.completed, controller.name)
                    settled = np.abs(run.cross_track[run.s > 100.0])
                    self.assertLess(settled.max(), 0.02, "%s at %g m/s" % (controller.name, speed))
                    self.assertLess(np.abs(run.heading_error[run.s > 100.0]).max(), 0.01)
                    # It never gets worse than where it started.
                    self.assertLess(run.max_cross_track, 3.5)

    def test_mirrored_start_gives_mirrored_run(self):
        path = straight(80.0)
        for controller in controllers():
            left = simulate(controller, path, VEHICLE, 8.0, start=offset_start(path, 1.5, 12.0))
            right = simulate(controller, path, VEHICLE, 8.0, start=offset_start(path, -1.5, -12.0))
            np.testing.assert_allclose(left.cross_track, -right.cross_track, atol=1e-9)
            np.testing.assert_allclose(left.steer, -right.steer, atol=1e-9)

    def test_steady_state_on_a_circle(self):
        radius = 20.0
        path = circle(radius, laps=1.5)
        errors = {}
        for controller in controllers():
            run = simulate(controller, path, VEHICLE, 6.0)
            self.assertTrue(run.completed)
            errors[controller.name] = float(np.mean(run.cross_track[run.s > path.length * 0.5]))
            # Steering settles at the angle that holds this radius.
            steady_steer = np.mean(run.steer[run.s > path.length * 0.5])
            self.assertAlmostEqual(steady_steer, np.arctan(VEHICLE.wheelbase / radius), delta=0.01)
        # LQR has feedforward for the curve, so no steady error.
        self.assertLess(abs(errors["LQR"]), 0.005)
        # Stanley holds its front axle on the path, so the rear axle runs inside
        # the curve by about L^2 / (2 R).
        expected = VEHICLE.wheelbase ** 2 / (2 * radius)
        self.assertAlmostEqual(errors["Stanley"], expected, delta=0.03)
        # Pure pursuit ends up a little inside or outside, but close.
        self.assertLess(abs(errors["Pure pursuit"]), 0.1)


class Tracking(unittest.TestCase):
    def test_every_controller_completes_every_path(self):
        limits = {"Pure pursuit": 0.25, "Stanley": 0.35, "LQR": 0.05}
        for make_path in (lane_change, slalom, figure_eight):
            path = make_path()
            for speed in (5.0, 10.0):
                for controller in controllers():
                    run = simulate(controller, path, VEHICLE, speed)
                    label = "%s on %s at %g m/s" % (controller.name, make_path.__name__, speed)
                    self.assertTrue(run.completed, label)
                    self.assertLess(run.max_cross_track, limits[controller.name], label)
                    self.assertAlmostEqual(run.s[-1], path.length, delta=1e-3)
                    self.assertTrue(np.all(np.diff(run.s) >= -1e-9), label)       # never goes backwards

    def test_lqr_is_the_most_accurate_when_the_model_is_right(self):
        path = figure_eight()
        rms = {c.name: simulate(c, path, VEHICLE, 10.0).rms_cross_track for c in controllers()}
        self.assertLess(rms["LQR"], 0.01)
        self.assertLess(rms["LQR"], 0.2 * rms["Pure pursuit"])
        self.assertLess(rms["LQR"], 0.2 * rms["Stanley"])

    def test_pure_pursuit_degrades_with_speed(self):
        path = figure_eight()
        slow = simulate(PurePursuit(VEHICLE), path, VEHICLE, 5.0).rms_cross_track
        fast = simulate(PurePursuit(VEHICLE), path, VEHICLE, 15.0).rms_cross_track
        self.assertGreater(fast, 5.0 * slow)

    def test_offset_start_stays_on_the_first_branch_of_the_figure_eight(self):
        path = figure_eight()
        for controller in controllers():
            run = simulate(controller, path, VEHICLE, 10.0, start=offset_start(path))
            self.assertLess(run.s[0], 2.0)                  # not snapped to the crossing half way round
            self.assertTrue(run.completed, controller.name)
            self.assertLess(np.abs(run.cross_track[run.s > 60.0]).max(), 0.4)

    def test_actuator_limits_are_respected(self):
        path = figure_eight()
        noise = Noise(position=0.05, heading=np.deg2rad(0.5))
        for controller in controllers():
            run = simulate(controller, path, VEHICLE, 10.0, start=offset_start(path), noise=noise, seed=1)
            self.assertLessEqual(np.abs(run.steer).max(), VEHICLE.max_steer + 1e-12)
            self.assertLessEqual(np.abs(run.steer_command).max(), VEHICLE.max_steer + 1e-12)
            rate = np.abs(np.diff(run.steer) / np.diff(run.t))
            self.assertLessEqual(rate.max(), VEHICLE.max_steer_rate + 1e-9)

    def test_survives_noise_and_a_bad_start(self):
        noise = Noise(position=0.05, heading=np.deg2rad(0.5))
        for make_path in (lane_change, slalom, figure_eight):
            path = make_path()
            for speed in (5.0, 10.0, 15.0):
                for controller in controllers():
                    for seed in range(3):
                        run = simulate(controller, path, VEHICLE, speed, start=offset_start(path),
                                       noise=noise, seed=seed)
                        self.assertTrue(run.completed, "%s on %s at %g m/s, seed %d" % (
                            controller.name, make_path.__name__, speed, seed))


class Simulation(unittest.TestCase):
    def test_noise_is_seeded(self):
        path = lane_change()
        noise = Noise(position=0.05, heading=0.01)
        a = simulate(LQR(VEHICLE), path, VEHICLE, 8.0, noise=noise, seed=3)
        b = simulate(LQR(VEHICLE), path, VEHICLE, 8.0, noise=noise, seed=3)
        c = simulate(LQR(VEHICLE), path, VEHICLE, 8.0, noise=noise, seed=4)
        np.testing.assert_array_equal(a.cross_track, b.cross_track)
        self.assertFalse(np.array_equal(a.cross_track, c.cross_track))

    def test_reusing_a_controller_gives_the_same_run(self):
        path = figure_eight()
        controller = Stanley(VEHICLE)
        first = simulate(controller, path, VEHICLE, 10.0)
        second = simulate(controller, path, VEHICLE, 10.0)
        np.testing.assert_array_equal(first.cross_track, second.cross_track)

    def test_gives_up_when_lost(self):
        path = straight(200.0)

        class HardLeft:
            name = "hard left"

            def reset(self, s=0.0):
                pass

            def steer(self, state, path, speed):
                return 1.0

        # Full lock drives a circle about 7.7 m across, so it leaves a 5 m corridor.
        run = simulate(HardLeft(), path, VEHICLE, 5.0, lost_distance=5.0)
        self.assertFalse(run.completed)
        self.assertLess(run.t[-1], 30.0)
        self.assertGreater(run.max_cross_track, 4.0)

    def test_time_limit(self):
        run = simulate(LQR(VEHICLE), straight(200.0), VEHICLE, 5.0, max_time=2.0)
        self.assertFalse(run.completed)
        self.assertAlmostEqual(run.t[-1], 2.0, delta=0.03)

    def test_metrics(self):
        run = simulate(LQR(VEHICLE), straight(50.0), VEHICLE, 5.0)
        self.assertLess(run.rms_cross_track, 1e-9)
        self.assertLess(run.max_cross_track, 1e-9)
        self.assertLess(run.rms_heading_error, 1e-9)
        self.assertLess(run.mean_steer_rate, 1e-9)
        self.assertEqual(len(run.t), len(run.x))

    def test_rejects_bad_input(self):
        path = straight(20.0)
        with self.assertRaises(ValueError):
            simulate(LQR(VEHICLE), path, VEHICLE, 0.0)
        with self.assertRaises(ValueError):
            simulate(LQR(VEHICLE), path, VEHICLE, 5.0, dt=0.0)
        with self.assertRaises(ValueError):
            PurePursuit(VEHICLE, lookahead_time=0.0)
        with self.assertRaises(ValueError):
            PurePursuit(VEHICLE, min_lookahead=5.0, max_lookahead=2.0)
        with self.assertRaises(ValueError):
            Stanley(VEHICLE, gain=0.0)
        with self.assertRaises(ValueError):
            LQR(VEHICLE, r_steer=0.0)


if __name__ == "__main__":
    unittest.main()
