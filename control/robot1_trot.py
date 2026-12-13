"""Walk robot1 with its fastest gait under real-like conditions in the simulation: the sine trot.

    T = 0.25 s cycle, 20 deg hip stride, 25 deg knee lift with the knee swinging the foot
    BACKWARD; diagonal legs move together (LF+RB, then RF+LB), so two feet are always down.
    sim: 0.26 m/s in ideal conditions, 0.32 m/s on average over 72 real-like conditions
    (friction 0.2-0.8, back calves 0/5 mm short, servos 0.16-0.35 s/60 deg, centre of mass
    -15/0/+15 mm), about 4% sideways drift. It fell in 4 of the 72, all with grippy feet
    (friction 0.8) AND the centre of mass 15 mm forward: keep the plastic feet (no hot glue)
    and don't move the battery forward. Compare robot1_walk.py (bound): 0.37 m/s ideal, but
    0.15 m/s on average in the same tests, 8 falls, can flip backward.

    python3 robot1_trot.py --seconds 3        # first try, hand ready behind it
    python3 robot1_trot.py --seconds 10 --log # record actual servo angles for analysis
    python3 robot1_trot.py --backward
    python3 robot1_trot.py --dry-run          # no hardware: check servo ranges and timing

Unlike the bound, the trot keeps two feet down, so --slow is safe here.
All sim_gait.py options work (--stride, --lift, --hz, --slow, --log ...).
Needs sim_gait.py, robot_config.py and robot1_config.json in the same folder
(analyze_walk_log.py too, for --log).
"""
import sys

import sim_gait

if __name__ == "__main__":
    sim_gait.main(["--robot", "robot1", "--gait", "r1_trot", *sys.argv[1:]],
                  description="Walk robot1 with its sine trot from the simulation")
