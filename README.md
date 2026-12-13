# folio-robot

Folio is a 3D-printed quadruped with eight LX-16A servos, two per leg (hip and knee).

| Folder | Contents |
|---|---|
| `control/` | Scripts that drive the real robot over the LX-16A bus (walk, save/load poses, health check, shutdown) |
| `meshes/` | STL parts exported from CAD, one folder per robot (`robot1/`, `robot2/`; millimetres, one shared assembly frame) |
| `sim/` | MuJoCo model and simulation tools. See [sim/README.md](sim/README.md) |

## Hardware control (Raspberry Pi / Linux)

```
mkdir -p ~/robotics-studio
cd ~/robotics-studio

sudo apt update
sudo apt install -y python3-venv

python3 -m venv .venv
source .venv/bin/activate

pip install pylx16a
```

Servo IDs, robot1: LF hip 2, knee 1 · RF hip 6, knee 5 · LB hip 7, knee 8 · RB hip 4, knee 3.
robot2: RF hip 1, knee 2 · LF hip 3, knee 4 · RB hip 5, knee 6 · LB hip 7, knee 8.
Directions and neutral angles: `control/robot1_config.json`, `control/robot2_config.json`.

robot1's tested gait: `python3 robot1_trot_calibrated.py --seconds 10` (copy it with
`sim_gait.py`, `robot_config.py`, `robot1_config.json` and `analyze_walk_log.py` to the Pi).

## Simulation (macOS)

```bash
python3 -m venv .venv
.venv/bin/pip install -r sim/requirements.txt
.venv/bin/mjpython sim/walk_viewer.py
```
