"""Watch Folio walk live in the MuJoCo viewer.

macOS needs mjpython for the interactive viewer:
    ~/Desktop/Projects/folio-robot/.venv/bin/mjpython ~/Desktop/Projects/folio-robot/sim/walk_viewer.py
    ... walk_viewer.py --gait bound
    ... walk_viewer.py --gait hw_crawl
    ... walk_viewer.py --kind sine --pattern trot --period 0.3 --stride 20 --lift 35
    ... walk_viewer.py --robot robot1                 # robot1: robot1_trot_cal
    ... walk_viewer.py --gait robot1_bound            # any gait file in control/gaits/

Close the window (or Ctrl+C) to stop. Double-click a part, then Ctrl+right-drag to push it.
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

import dataclasses

from folio_sim import ROBOTS, Gait, build_model, get_robot, joint_order, list_gaits, load_gait

# Sim-only presets (robot2). The gaits that run on the robots are files in control/gaits/.
PRESETS = {
    "sine_crawl": Gait("sine", "crawl", 0.25, 20, 35, 0.5),  # fastest robust gait
    "trot": Gait("sine", "trot", 0.25, 20, 35, 0.5),
    "bound": Gait("sine", "bound", 0.3, 10, 45, 0.5),
    "pace": Gait("sine", "pace", 0.4, 20, 45, 0.5),
    "crawl": Gait("crawl_hw", "crawl", 1.5, 20, 45, 0.8),
    "hw_crawl": Gait("crawl_hw", "crawl", 2.5, 16, 30, 0.8),  # control/walk.py defaults
    "ik_trot": Gait("ik", "trot", 0.3, 25, 20, 0.5),
}
GAIT_FILES = list_gaits()
DEFAULT_GAIT = {"robot2": "sine_crawl", "robot1": "robot1_trot_cal"}

p = argparse.ArgumentParser()
p.add_argument("--robot", choices=ROBOTS, help="default robot2, or the gait file's robot")
p.add_argument("--gait", choices=[*PRESETS, *GAIT_FILES],
               help="preset or control/gaits/ file (default: the robot's best gait)")
p.add_argument("--kind", choices=["sine", "crawl_hw", "ik"])
p.add_argument("--pattern", choices=["trot", "pace", "bound", "crawl", "pronk"])
p.add_argument("--period", type=float)
p.add_argument("--stride", type=float)
p.add_argument("--lift", type=float)
p.add_argument("--duty", type=float)
p.add_argument("--knee-sign", type=float, choices=[1.0, -1.0])
p.add_argument("--slow", type=float, default=1.0, help="slow-motion factor, e.g. 4")
args = p.parse_args()

name = args.gait or DEFAULT_GAIT[args.robot or "robot2"]
if name in PRESETS:
    gait = dataclasses.replace(PRESETS[name], robot=args.robot or "robot2")
else:
    gait, info = load_gait(name)
    if args.robot and args.robot != gait.robot:
        p.error(f"{name} is a {gait.robot} gait")
    for line in info["notes"]:
        print(" ", line)
args.robot = gait.robot
for k in ["kind", "pattern", "period", "stride", "lift", "duty", "knee_sign"]:
    if getattr(args, k) is not None:
        setattr(gait, k, getattr(args, k))
print(f"{args.robot} gait:", gait.label(), f"knee={gait.knee_sign:+g}")

robot = get_robot(args.robot)
m = build_model(robot=robot)
d = mujoco.MjData(m)
order = joint_order(m, robot)
lo, hi = m.actuator_ctrlrange.T
max_step = robot.servo_max_speed * m.opt.timestep
SETTLE = 0.5

with mujoco.viewer.launch_passive(m, d) as v:
    v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    v.cam.trackbodyid = m.body("base").id
    v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.8, -130, -20
    start = time.time()
    while v.is_running():
        frame_start = time.time()
        # Step physics until it catches up with (slowed) wall-clock time.
        target = (time.time() - start) / args.slow
        while d.time < target:
            t = d.time - SETTLE
            if t >= 0:
                tg = gait(t)
                cmd = np.clip([tg[leg][0 if j == "hip" else 1] for leg, j in order], lo, hi)
                d.ctrl[:] = d.ctrl + np.clip(cmd - d.ctrl, -max_step, max_step)
            mujoco.mj_step(m, d)
        v.sync()
        time.sleep(max(0.0, 1 / 60 - (time.time() - frame_start)))
