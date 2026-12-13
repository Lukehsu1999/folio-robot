"""Walk robot1 with its fastest gait from the simulation: the sine bound.

    sim: 0.37 m/s, T = 0.25 s cycle, 15 deg hip stride, 25 deg knee lift; front legs together,
    back legs half a cycle later. It never fell in the robustness tests (sim/README.md).

    python3 robot1_walk.py --slow 4      # quarter speed (1 s cycle): try this first
    python3 robot1_walk.py --slow 2
    python3 robot1_walk.py               # full speed, 5 s
    python3 robot1_walk.py --seconds 10 --backward
    python3 robot1_walk.py --dry-run     # no hardware: check servo ranges and timing

All sim_gait.py options work (--stride, --lift, --hz, --gait ...).
Needs sim_gait.py, robot_config.py and robot1_config.json in the same folder.
Ctrl+C at any time returns the legs to neutral (poses/robot1_neutral.json angles).
"""
import sys

import sim_gait

if __name__ == "__main__":
    sim_gait.main(["--robot", "robot1", *sys.argv[1:]],
                  description="Walk robot1 with its sine bound from the simulation")
