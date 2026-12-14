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

### LQR tuning on the figure-eight at 15 m/s

| LQR steering cost | Gain on sideways error | Ideal RMS error (m) | Finished with noise and a bad start | Time at the rate limit |
|---|---|---|---|---|
| 20 | 0.210 | 0.0027 | 1/5 | 89% |
| 100 (default) | 0.096 | 0.0057 | 5/5 | 25% |
| 300 | 0.056 | 0.0095 | 5/5 | 11% |
