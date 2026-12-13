# Folio simulation (MuJoCo)

A physics model of Folio built from the CAD meshes in `../meshes/robot2`, plus tools to watch it walk,
search gait parameters, and render the figures and videos for the simulation report.

## Setup

From the repository root (macOS):

```bash
python3 -m venv .venv
.venv/bin/pip install -r sim/requirements.txt
```

## Quick start

```bash
# Look at the model (no motion)
.venv/bin/python sim/view.py

# Watch a gait live (macOS needs mjpython for an interactive viewer)
.venv/bin/mjpython sim/walk_viewer.py                    # fastest gait: sinusoidal crawl
.venv/bin/mjpython sim/walk_viewer.py --gait bound --slow 4
.venv/bin/mjpython sim/walk_viewer.py --gait hw_crawl    # the original control/walk.py crawl
.venv/bin/mjpython sim/walk_viewer.py --robot robot1     # robot1_trot_cal, its tested gait
.venv/bin/mjpython sim/walk_viewer.py --gait robot1_bound   # any file in control/gaits/
```

`walk_viewer.py` takes the gait files in `control/gaits/` (the ones the robots run) and these
sim-only robot2 presets: `sine_crawl` (default), `trot`, `bound`, `pace`, `crawl`, `hw_crawl`,
`ik_trot`. Override any parameter with `--kind`, `--pattern`, `--period`, `--stride`, `--lift`,
`--duty`; `--slow N` plays in slow motion.

## Files

| File | What it does |
|---|---|
| `robot2.xml` | MJCF robot model (MuJoCo's counterpart of URDF) |
| `folio_sim.py` | Library: kinematics, gait generators, environments, simulation loop, speed measurement |
| `view.py` | Opens a model in the MuJoCo viewer (`view.py robot1`; default robot2) |
| `walk_viewer.py` | Runs a gait live in the viewer |
| `sweep.py` | Grid-searches gait parameters (`--robot robot1`); writes `out/sweep_<robot>.csv` |
| `robust_sweep.py` | Ranks gaits by mean speed over 9 real-world conditions; writes `out/robust_<robot>.csv` |
| `make_media.py` | Renders screenshots, videos, frame strips and plots into `out/` |
| `out/` | Generated results (git-ignored; recreate with the two scripts above) |

## The model (`robot2.xml`)

- **Frame.** The STLs are in millimetres and share the CAD assembly frame, so every body sits at
  the origin with `scale="0.001"`. The front legs are at x = -5 mm and the back legs at x = 185 mm,
  so **forward is -x**.
- **Tree.** `base` (backbone + 4 hip servos, free joint) -> 4 x `Thigh` (hip hinge, z-axis) ->
  `Calf` (knee hinge, y-axis). The knee servo case turns with the calf.

| Joint | Axis | Pivot (mm) | Servo ID |
|---|---|---|---|
| LeftFrontHip / Knee | z / y | (-5, -77) / (-5, z = -62.2) | 2 / 1 |
| LeftBackHip / Knee | z / y | (185, -77) / (185, z = -62.2) | 7 / 8 |
| RightBackHip / Knee | z / y | (185, 107) / (185, z = -62.2) | 4 / 3 |
| RightFrontHip / Knee | z / y | (-5, 107) / (-5, z = -62.2) | 6 / 5 |

- **Mass and inertia** come from mesh volume x density. Servos use 1.25 g/cm³ (52 g, matching the
  LX-16A datasheet). Printed parts use 0.4 g/cm³, an estimate for hollow prints; the robot comes
  to 1.18 kg. Replace with weighed masses when available.
- **Contact.** Every part collides with the floor (friction 0.8). Robot parts do not collide with
  each other, so very large hip swings can clip through the body.
- **Servos.** Position actuators, kp = 8 N·m/rad, critically damped, torque limited to
  ±1.67 N·m (17 kg·cm stall). `folio_sim.simulate` also slew-limits each setpoint to 6.5 rad/s
  (0.16 s / 60°). Joint range is ±120° (240° travel); 0° is the pose exported from CAD.
- **Foot sites** sit at the centre of each sole pad, 82 mm below the knee axis.

## Library (`folio_sim.py`)

- `fk(leg, hip, knee)` / `ik(leg, forward, lift)`: closed-form foot kinematics.
  FK matches MuJoCo's foot sites to ~1e-16 m.
- `Gait(kind, pattern, period, stride, lift, duty)`, a callable `t -> {leg: (hip, knee)}`.
  It extends `control/gait.py`, the same code the robot runs, and adds `ik`.
  `load_gait("robot1_trot_cal")` reads a gait file from `control/gaits/`.
  - `sine`: hip = A·sin(φ), knee = B·max(0, cos φ)
  - `crawl_hw`: the stance/swing trajectory of the original `control/walk.py` crawl
  - `ik`: Cartesian foot path (flat stance, half-sine swing) solved with `ik()`
  - Patterns: `crawl`, `trot`, `pace`, `bound`, `pronk` (leg phase offsets).
- `Env(friction, slope_deg, wind, obstacles)` and `build_model(env)` build model variants.
- `simulate(controller, duration, env)` settles 0.5 s, runs the gait and logs centroid, joint
  angles, speeds, torques and foot heights at 100 Hz.
- `speed(log, period)`: forward centroid speed over whole gait cycles (first cycle skipped),
  plus sideways drift, a fell-over flag (tilt > 45°) and peak torque.

## Results (simulated)

| Gait | Speed |
|---|---|
| Original `control/walk.py` crawl, default settings | 0.011 m/s |
| Sinusoidal crawl (T = 0.25 s, 20° stride, 35° lift) | **0.213 m/s**, consistent across friction 0.3-1.0 |
| Sinusoidal trot | 0.213 m/s |
| Sinusoidal bound | 0.237 m/s, but veers sideways |
| IK-planned trot | 0.134 m/s |

None of the 1,584 sweep runs fell over. The robot tips over only when pushed sideways with about
10 N. Expect the real robot to be slower: masses are estimated and parts cannot collide with each
other in the model.

## Reinforcement learning

Experimental PPO training lives in [`rl/`](rl/README.md) (not needed for the tools above).

## robot1 (`robot1.xml`)

`folio_sim` holds a profile per robot (`ROBOT1`, `ROBOT2`): geometry, joint names and forward
direction. robot1's forward is +x, and its joints are named `LF_hip`/`LF_knee`. Foot sites are
added at load time; the xml is unchanged. Every function takes `robot=` and defaults to robot2.
The sim uses robot2's 0.16 s / 60° slew limit for robot1 by default. The real robot1 servos
are slower; see [Real robot1 results](#real-robot1-results).

The same 1,584-run sweep (friction 0.8) gives 518 stable gaits. The top three, run for 10 s:

| Gait | Nominal | Friction 0.3 / 0.4 / 1.0 | Uphill 5° | Wind 3 N | Bumps |
|---|---|---|---|---|---|
| **Sine bound** (T = 0.25 s, 15° stride, 25° lift) | **0.373 m/s** | 0.419 / 0.422 / 0.366 | 0.250 | 0.432 | 0.379 |
| Sine crawl (T = 0.25 s, 20°, 35°) | 0.317 | 0.312 / 0.295 / 0.078 | 0.141 | falls | 0.290 |
| Sine trot (T = 0.4 s, 20°, 35°) | 0.297 | 0.281 / 0.286 / 0.322 | falls | falls | falls |

In these first tests (ideal model plus one change at a time) the bound is the only one that
never fell, but see the robustness results below: it is a narrow sweet spot. Its peak torque (1.6 N·m) is half the 3.43 N·m
limit. It drifts sideways 1-8% of the distance walked on flat ground, more with wind or a slope.
The crawl and trot often hit the torque limit. T = 0.25 s is the shortest period in the grid.

### Robustness: the bound is a sweet spot, the trot is robust

Changing one setting at a time shows the bound depends on exact timing. A 0.2 or 0.4 s cycle,
35° of knee lift, a 25° stride or servos at 0.22 s / 60° all flip it over backward. Its
speed comes from the knee lift catching the body's bounce in sync, not from stride length.
Friction (0.2-1.2) and total mass (±40%) change its speed by less than 10%. Moving the body's
centre of mass 15 mm forward adds about 15% speed and reduces the nose-up pitch.

To choose a gait for the real robot, `robust_sweep.py` re-runs every gait that walks in
ideal conditions under 8 more (see below), then the best candidates were cross-checked on 72
combinations: friction 0.2/0.3/0.5/0.8 × back calves equal or 5 mm short × servo speed
0.16/0.25/0.35 s / 60° × centre of mass −15/0/+15 mm:

| Gait (robot1) | Ideal | Mean | Worst | Falls | Drift |
|---|---|---|---|---|---|
| Bound (T = 0.25 s, 15°, 25°): `robot1_bound` | 0.37 m/s | 0.15 | −0.12 | 8/72 | 9% |
| **Trot (T = 0.25 s, 20°, 25°, knee backward): `robot1_trot`** | 0.26 | **0.32** | 0.00 | 4/72 | 4% |
| Trot (T = 0.25 s, 15°, 25°, knee forward) | 0.30 | 0.23 | **0.08** | **0/72** | 5% |
| Trot (T = 0.3 s, 20°, 15°, knee backward) | 0.14 | 0.26 | −0.06 | 0/72 | 8% |

The bound's real-like mean (0.15 m/s) matches the 0.15 m/s measured on the real robot. The
`robot1_trot` trot is the fastest; its 4 falls all combine grippy feet (friction 0.8) with
the centre of mass 15 mm forward, so it suits the plastic feet. Trots keep two diagonal feet
down and pitch at most about 4°; slowed 2× or 4× they did not fall. In the viewer:
`walk_viewer.py --gait robot1_trot`.

### Real robot1 results

Walk logs (`control/walk.py --log`, analysed by `control/analyze_walk_log.py`) measured the
real servos at about **190°/s for the hips (0.32 s / 60°) and 130°/s for the knees
(0.46 s / 60°)**, with about 20 ms delay. A sim with those speeds reproduced the measured hip
swing to within 0.3°.

| Gait (real robot1) | Result |
|---|---|
| Bound, T = 0.25 s (`robot1_bound`) | ~0.15 m/s, fell over backward |
| Trot, T = 0.25 s, 20°, 25° (`robot1_trot`) | hips reach only ±9.4° of ±20° (servos too slow) |
| **Trot, T = 0.5 s, 25°, 25°, knee backward (`robot1_trot_cal`)** | hips ±20.7° (82%), knees 91-93%, lag 72-81 ms; fast, straight on a wooden floor, wanders on carpet |

On the robot: `python3 walk.py robot1_trot_cal` (gait file `control/gaits/robot1_trot_cal.json`).

A search with the measured servo speeds (960 sine gaits, then the top 120 under 24 conditions:
friction 0.3/0.6, back calves equal or 5 mm short, centre of mass ±15 mm, servos at 100% or 80%
speed) found `robot1_trot_cal` on a plateau: about 15 trots average 0.20-0.23 m/s.

| Trot, knee backward (measured servo speeds) | Ideal | Mean | Worst | Falls | Torque |
|---|---|---|---|---|---|
| **T = 0.5 s, 25°, 25° (`robot1_trot_cal`)** | 0.23 m/s | 0.22 | **0.17** | 0/25 | 1.8 N·m |
| T = 0.6 s, 35°, 25° | 0.26 | **0.23** | 0.18 | 0/25 | 1.9 |
| T = 0.5 s, 35°, 25° | **0.30** | 0.21 | −0.01 | 0/25 | 1.7 |

Longer strides are faster in ideal conditions but stall with grippy feet, short back calves, the
centre of mass forward and slow servos combined. Pace falls; bound (0.12 m/s, 24° pitch) and
crawl (0.13 m/s) are slower. The servos are the limit: a 25° sine at T = 0.5 s asks the hips
for about 310°/s and they deliver about 190°/s.

## Robust search: robot1 vs robot2 (`robust_sweep.py`)

Stage 1 runs the 1,584-gait grid in ideal conditions. Stage 2 runs every gait that walks
(≥ 3 cm/s, no fall) under 8 changes: friction 0.3, servos 0.25 and 0.35 s / 60°, back calves
5 mm short, centre of mass ±15 mm, +25% mass, and all combined. Gaits are ranked by mean speed
over the 9 conditions, counting a fall as 0.

| | robot1 | robot2 |
|---|---|---|
| Mass, standing CoM height | 1.85 kg, 172 mm | 1.18 kg, 130 mm |
| Gaits that walk / never fell in 9 conditions | 474 / 349 (74%) | 587 / 572 (97%) |
| Fastest, ideal conditions | 0.37 m/s (bound; 1 fall in 9) | 0.24 m/s (bound) |
| Best robust mean | **0.27 m/s** (trot) | **0.17 m/s** (trot / sine crawl) |
| Relative to size | 1.6 CoM heights/s | 1.3 CoM heights/s |
| Torque used by the top robust gaits | 2.7-3.4 of 3.43 N·m | 1.2-1.3 of 1.67 N·m |
| Servos 0.35 s / 60° (vs 0.16) | −54% | −69% |
| Friction 0.3 / back calves −5 mm | +34% / +30% | −3% / −2% |
| Centre of mass +15 mm forward | +11% | +8% |

robot1 is faster but less forgiving and works its servos near their limit. robot2 is slower
but very forgiving, with the most torque headroom. Servo speed matters most for both. robot1's
top gaits go faster with slippery feet or shorter back calves, which suggests the feet scuff
the ground during the swing in the ideal model.

## Regenerating results

```bash
cd sim
../.venv/bin/python sweep.py                  # robot2, ~3 min on 8 cores; out/sweep_robot2.csv
../.venv/bin/python sweep.py --robot robot1   # robot1; out/sweep_robot1.csv
../.venv/bin/python make_media.py   # ~10 min; videos, plots, results.json in out/
```

`make_media.py` holds the gait parameters it renders (`GAITS`); update them from a new sweep.
