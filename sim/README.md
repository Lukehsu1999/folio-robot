# Folio simulation (MuJoCo)

A physics model of Folio built from the CAD meshes in `../meshes`, plus tools to watch it walk,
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
.venv/bin/mjpython sim/walk_viewer.py --gait hw_crawl    # same trajectory as control/walk.py
```

`walk_viewer.py` presets: `sine_crawl` (default), `trot`, `bound`, `pace`, `crawl`, `hw_crawl`,
`ik_trot`. Override any parameter with `--kind`, `--pattern`, `--period`, `--stride`, `--lift`,
`--duty`; `--slow N` plays in slow motion.

## Files

| File | What it does |
|---|---|
| `folio.xml` | MJCF robot model (MuJoCo's counterpart of URDF) |
| `folio_sim.py` | Library: kinematics, gait generators, environments, simulation loop, speed measurement |
| `view.py` | Opens the model in the MuJoCo viewer |
| `walk_viewer.py` | Runs a gait live in the viewer |
| `sweep.py` | Grid-searches gait parameters; writes `out/sweep.csv` |
| `make_media.py` | Renders screenshots, videos, frame strips and plots into `out/` |
| `out/` | Generated results (git-ignored; recreate with the two scripts above) |

## The model (`folio.xml`)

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
- `Gait(kind, pattern, period, stride, lift, duty)`, a callable `t -> {leg: (hip, knee)}`:
  - `sine`: hip = A·sin(φ), knee = B·max(0, cos φ)
  - `crawl_hw`: the stance/swing trajectory from `control/walk.py`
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
| `control/walk.py` crawl, default settings | 0.011 m/s |
| Sinusoidal crawl (T = 0.25 s, 20° stride, 35° lift) | **0.213 m/s**, consistent across friction 0.3-1.0 |
| Sinusoidal trot | 0.213 m/s |
| Sinusoidal bound | 0.237 m/s, but veers sideways |
| IK-planned trot | 0.134 m/s |

None of the 1,584 sweep runs fell over. The robot tips over only when pushed sideways with about
10 N. Expect the real robot to be slower: masses are estimated and parts cannot collide with each
other in the model.

## Regenerating results

```bash
cd sim
../.venv/bin/python sweep.py        # ~10-75 min depending on load; out/sweep.csv + sweep.log
../.venv/bin/python make_media.py   # ~10 min; videos, plots, results.json in out/
```

`make_media.py` holds the gait parameters it renders (`GAITS`); update them from a new sweep.
