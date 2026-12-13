"""Open a robot model in the MuJoCo viewer. Works from any working directory.

    .venv/bin/python sim/view.py            # robot2 (default)
    .venv/bin/python sim/view.py robot1
"""
import argparse
from pathlib import Path

import mujoco
import mujoco.viewer

SIM = Path(__file__).resolve().parent
ROBOTS = sorted(p.stem for p in SIM.glob("robot*.xml"))

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("robot", nargs="?", default="robot2", choices=ROBOTS)
args = p.parse_args()

xml = SIM / f"{args.robot}.xml"
print(f"Loading {xml}")
model = mujoco.MjModel.from_xml_path(str(xml))
data = mujoco.MjData(model)
mujoco.viewer.launch(model, data)
