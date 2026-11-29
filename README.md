# folio-robot

Folio is a 3D-printed quadruped with eight LX-16A servos, two per leg (hip and knee).

| Folder | Contents |
|---|---|
| `control/` | Scripts that drive the real robot over the LX-16A bus (walk, save/load poses, health check, shutdown) |
| `meshes/` | STL parts exported from CAD (millimetres, one shared assembly frame) |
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

Servo IDs: LF hip 2, knee 1 · RF hip 6, knee 5 · LB hip 7, knee 8 · RB hip 4, knee 3.

## Simulation (macOS)

```bash
python3 -m venv .venv
.venv/bin/pip install -r sim/requirements.txt
.venv/bin/mjpython sim/walk_viewer.py
```
