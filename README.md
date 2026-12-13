# folio-robot

Folio is a 3D-printed quadruped with eight LX-16A servos, two per leg (hip and knee).

| Folder | Contents |
|---|---|
| `control/` | Scripts that drive the real robots over the LX-16A bus (walk, poses, health check, shutdown). See [control/README.md](control/README.md) |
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

Then copy the whole `control/` folder to the Pi and run from inside it:

```
python3 walk.py --list                           # the gaits, and what each is for
python3 walk.py robot1_trot_cal --seconds 10     # robot1's tested trot
python3 health_check.py --robot robot1
```

Each robot is described by `control/robots/<robot>.json` (servo IDs, directions, neutral angles)
and each gait by `control/gaits/<name>.json`. See [control/README.md](control/README.md).

## Simulation (macOS)

```bash
python3 -m venv .venv
.venv/bin/pip install -r sim/requirements.txt
.venv/bin/mjpython sim/walk_viewer.py
```
