# control/: running the real robots

Copy this whole folder to the Raspberry Pi and run the scripts from inside it. Every script
works for robot1 and robot2: `walk.py` reads the robot from the gait file; the others take
`--robot robot1|robot2`.

```
robots/robot1.json, robot2.json   one per robot: port, servo IDs, directions, neutral angles
gaits/<name>.json                 one per gait: robot, pattern, cycle, stride, lift, notes
robot.py                          loads a robot config, connects to the servos
gait.py                           gait maths (shared with sim/folio_sim.py) and gait files
walk.py                           walk with a gait file
```

## Walking

```bash
python3 walk.py --list                              # every gait, with its notes
python3 walk.py robot1_trot_cal --seconds 10        # robot1's tested trot
python3 walk.py robot1_trot_cal --seconds 10 --log  # also record servo angles -> logs/
python3 walk.py robot1_trot_cal --backward
python3 walk.py robot2_sine_crawl --slow 4          # untested gait: start slow
python3 walk.py robot1_trot_cal --dry-run           # no hardware: check ranges and timing
python3 analyze_walk_log.py logs/<file>.csv         # analyse a log again later
```

`--stride`, `--lift` and `--slow` change the gait for one run. To keep a variant, add
`--save <new name>`: it writes `gaits/<new name>.json` with a note of where it came from.
Add what you learn on the robot to the gait file's `notes`.

A gait file:

```json
{
    "robot": "robot1",
    "kind": "sine",
    "pattern": "trot",
    "period": 0.5,
    "stride": 25,
    "lift": 25,
    "duty": 0.5,
    "knee_sign": -1,
    "notes": ["BEST TESTED (2026-12-13): fast, walks straight on a wooden floor; ..."]
}
```

- `kind`: `sine` (smooth sinusoids) or `crawl_hw` (smoothstep stance and swing).
- `pattern`: which legs move together: `trot` (diagonals), `pace` (same side),
  `bound` (front pair, back pair), `crawl` (one at a time), `pronk` (all).
- `period`: seconds per cycle. `stride`: hip swing, ± degrees. `lift`: knee lift, degrees.
- `duty`: fraction of the cycle a foot is down (`crawl_hw` only).
- `knee_sign`: +1 swings the foot forward when the knee lifts, −1 backward.

The same files play in the simulator: `sim/walk_viewer.py --gait robot1_trot_cal`.

## Other scripts

| Script | What it does |
|---|---|
| `health_check.py --robot robot1` | Pi temperature and power; every servo's angle, temperature, voltage. Moves nothing |
| `test_all_servos.py --robot robot1` | Nudges every servo toward "foot forward" and back |
| `direction_test.py --robot robot1` | One servo at a time: asks which way the foot moved, saves the directions to `robots/` |
| `save_pose.py --robot robot1 <name>` | Saves the current angles as `poses/robot1_<name>.json`. `--as-neutral` also makes them the robot's neutral |
| `load_pose.py --robot robot1 <name>` | Moves to a saved pose |
| `shutdown.py --robot robot1` | Returns to neutral, checks it, then offers to power off the Pi |

## Robot config

`robots/<robot>.json` holds, per servo ID: name, leg (`LF`, `LB`, `RB`, `RF`), joint (`hip`,
`knee`), `neutral_deg`, `sim_sign` and `plus_moves_foot`. A gait gives joint angles in the
simulation's convention (0 = neutral); the servo command is

    servo_deg = neutral_deg + sim_sign * degrees(sim_angle)

`direction_test.py` measures `sim_sign` and `plus_moves_foot`; `save_pose.py --as-neutral` sets
`neutral_deg`. robot2's neutral angles are still the nominal 120°: pose it standing straight and
run `python3 save_pose.py --robot robot2 neutral --as-neutral`.

For a new robot, copy a config, fix the servo layout, then run `direction_test.py` and
`save_pose.py --as-neutral`. Its name also needs adding in `robot.py` (`ROBOT_NAMES`) and
`gait.py` (`HIP_FWD`, `KNEE_FWD`).
