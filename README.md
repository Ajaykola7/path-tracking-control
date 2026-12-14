# path-tracking-control

Three classic steering controllers, pure pursuit, Stanley and LQR, driving the same simulated vehicle along the same paths, measured the same way. The vehicle is a kinematic bicycle whose steering has an angle limit and a rate limit, because that limit is where the interesting failures come from.

![Tracking results](docs/tracking.png)

## Results

All numbers come from `python3 run_bench.py`. Error is the sideways distance of the rear axle from the path.

### Ideal conditions, 10 m/s

| Path | Controller | RMS error (m) | Max error (m) | Mean steering rate (deg/s) |
|---|---|---|---|---|
| lane_change | Pure pursuit | 0.076 | 0.210 | 0.9 |
| lane_change | Stanley | 0.027 | 0.068 | 1.2 |
| lane_change | LQR | 0.003 | 0.007 | 1.4 |
| slalom | Pure pursuit | 0.120 | 0.169 | 2.3 |
| slalom | Stanley | 0.049 | 0.076 | 2.5 |
| slalom | LQR | 0.005 | 0.012 | 2.5 |
| figure_eight | Pure pursuit | 0.120 | 0.157 | 2.2 |
| figure_eight | Stanley | 0.184 | 0.273 | 2.2 |
| figure_eight | LQR | 0.004 | 0.005 | 2.5 |

### Figure-eight, RMS error (m) against speed

| Controller | 5 m/s | 10 m/s | 15 m/s |
|---|---|---|---|
| Pure pursuit | 0.015 | 0.120 | 0.395 |
| Stanley | 0.185 | 0.184 | 0.183 |
| LQR | 0.002 | 0.004 | 0.006 |

### Noisy pose and a start 1 m off the path, 10 m/s, mean of 5 seeds

Pose noise is 5 cm and 0.5 degrees per sample at 50 Hz.

| Path | Controller | Finished | RMS error after 40 m (m) | Mean steering rate (deg/s) | Time at the rate limit |
|---|---|---|---|---|---|
| lane_change | Pure pursuit | 5/5 | 0.086 | 20.8 | 18% |
| lane_change | Stanley | 5/5 | 0.029 | 28.6 | 46% |
| lane_change | LQR | 5/5 | 0.013 | 22.5 | 24% |
| slalom | Pure pursuit | 5/5 | 0.123 | 20.8 | 18% |
| slalom | Stanley | 5/5 | 0.051 | 28.2 | 44% |
| slalom | LQR | 5/5 | 0.012 | 22.3 | 22% |
| figure_eight | Pure pursuit | 5/5 | 0.118 | 20.6 | 16% |
| figure_eight | Stanley | 5/5 | 0.195 | 28.4 | 45% |
| figure_eight | LQR | 5/5 | 0.011 | 22.6 | 23% |

## What the numbers say

- **Pure pursuit gets worse with speed.** Its lookahead grows with speed, so it cuts corners more: 1.5 cm at 5 m/s, 40 cm at 15 m/s. In return it is the calmest on the steering when the pose is noisy.
- **Stanley's error does not depend on speed, and on curves it is not really error.** It holds the front axle on the path, so the rear axle runs inside the curve by about wheelbase^2 / (2 x radius). That is 18 cm on a 20 m radius, which is what the tests measure. It works the steering hardest under noise.
- **LQR is the most accurate by a wide margin**, a few millimetres, because it has the right model and a feedforward term for the path's curvature. That is also its weakness: it is only as good as the model.

## The tuning lesson

My first LQR tuning had a steering cost of 20. It gave the best numbers in ideal conditions, and then failed this test:

### LQR tuning on the figure-eight at 15 m/s

| LQR steering cost | Gain on sideways error | Ideal RMS error (m) | Finished with noise and a bad start | Time at the rate limit |
|---|---|---|---|---|
| 20 | 0.210 | 0.0027 | 1/5 | 89% |
| 100 (default) | 0.096 | 0.0057 | 5/5 | 25% |
| 300 | 0.056 | 0.0095 | 5/5 | 11% |

The tight gains turn sensor noise into steering demand. The actuator can only move at 40 degrees per second, so it spends 89% of the run pinned at that limit, lags behind what the controller asks for, and the vehicle leaves the path on the tightest turn. To confirm that this is the cause, I removed each ingredient in turn: with no noise it finishes 5 of 5, and with a faster actuator it finishes 5 of 5. The LQR model has no actuator in it, so nothing in the maths warns you. Paying 3 mm of ideal accuracy for a controller that survives is the right trade, so 100 is the default.

## Quick start

Python 3.9+ and NumPy. Matplotlib is only needed for the figure.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .    # 39 tests, about 15 seconds
python3 run_bench.py                          # every table above and the figure
```

```python
from tracking import LQR, Vehicle, figure_eight, simulate

vehicle = Vehicle()                       # 2.7 m wheelbase, 35 deg steering, 40 deg/s rate
run = simulate(LQR(vehicle), figure_eight(), vehicle, speed=10.0)
print(run.completed, run.rms_cross_track, run.max_cross_track)
```

## How each controller works

| Controller | Rule | Code |
|---|---|---|
| Pure pursuit | Pick a point on the path a speed-dependent distance ahead and steer along the circle through it: `steer = atan(2 L sin(alpha) / distance)`. | `PurePursuit` |
| Stanley | At the front axle: cancel the heading error, plus `atan(k * error / (speed + softening))`. | `Stanley` |
| LQR | Linearise the sideways and heading error dynamics, solve the discrete Riccati equation for the optimal gain, and add the steering angle that the path's curvature needs. | `LQR`, `solve_dare` |

## What the tests check

- The vehicle model: constant steering drives an exact circle of radius `L / tan(steer)`, the result does not depend on the step size, and steering never exceeds its angle or rate limits
- Path geometry: a circle's curvature is `1 / R`, the figure-eight's tightest radius is `size / 3`, and projection gives the right signed distance
- The Riccati solver against the equation itself on random systems, against a closed form, and against SciPy when it is installed
- Every controller recovers from a 2 m offset on a straight to within 2 cm, and a mirrored start gives a mirrored run
- Steady state on a circle: LQR has none, Stanley sits at `L^2 / (2R)`
- All three finish every path at 5, 10 and 15 m/s with noise and a bad start
- A run that starts off the path at the figure-eight's crossing stays on the right branch

## Layout

```
tracking/path.py          polyline path: arc length, heading, curvature, projection
tracking/vehicle.py       kinematic bicycle with steering angle and rate limits
tracking/controllers.py   pure pursuit, Stanley, LQR and the Riccati solver
tracking/simulate.py      closed-loop run and its metrics
run_bench.py              benchmark tables and the figure
tests/                    39 unit tests
```

## Limits

- Kinematic model: no tyre slip, so results at high lateral acceleration are optimistic.
- Constant speed. There is no speed controller.
- The steering actuator has rate and angle limits but no delay.

## How it was built

Built with [Claude Code](https://claude.com/claude-code), an AI coding agent, as a pair programmer. Every number in this README comes from running the code in this repository.

## License

MIT. See [LICENSE](LICENSE).
