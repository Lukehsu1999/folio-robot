"""Walk robot1 with the trot that worked on the real robot (checkpoint 2026-12-13).

    T = 0.5 s cycle, 25 deg hip stride, 25 deg knee lift with the knee swinging the foot
    BACKWARD; diagonal legs move together (LF+RB, then RF+LB).
    This is r1_trot (robot1_trot.py) slowed to what the real servos can follow. Walk logs
    measured hips at ~190 deg/s (0.32 s / 60 deg) and knees at ~130 deg/s (0.46 s / 60 deg),
    ~20 ms delay, so at T = 0.25 s they only reached about half the commanded angle.
    sim with the measured servo speeds: 0.23 m/s mean, 0.21 worst, 0 falls in 12 conditions,
    peak torque 1.6 of 3.43 N*m.
    Real robot: hips swing +-20.7 deg (82-83% of commanded), knees 91-93%, lag 72-81 ms,
    centres within 0.5 deg. Walks straight on a wooden floor; wanders on carpet.

    python3 robot1_trot_calibrated.py --seconds 10 --log
    python3 robot1_trot_calibrated.py --backward
    python3 robot1_trot_calibrated.py --dry-run     # no hardware: check servo ranges and timing

The same gait was first run as: python3 robot1_trot.py --slow 2 --stride 25 --seconds 10 --log
All sim_gait.py options work (--stride, --lift, --hz, --slow, --log ...).
Needs sim_gait.py, robot_config.py and robot1_config.json in the same folder
(analyze_walk_log.py too, for --log).
"""
import sys

import sim_gait

if __name__ == "__main__":
    sim_gait.main(["--robot", "robot1", "--gait", "r1_trot_cal", *sys.argv[1:]],
                  description="Walk robot1 with the trot calibrated to its real servos")
