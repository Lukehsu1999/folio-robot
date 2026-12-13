"""Move every servo a little in the direction that moves its foot FORWARD, then back.
A quick check that all servos respond and the directions in robots/<robot>.json are right.

    python3 test_all_servos.py --robot robot1
    python3 test_all_servos.py --robot robot1 --angle 15
"""
import argparse
import time

from robot import add_robot_arg, connect, load_robot, read_angles

MOVE_TIME = 1500     # ms

parser = argparse.ArgumentParser(description="Nudge every servo forward and back")
add_robot_arg(parser)
parser.add_argument("--angle", type=float, default=10.0, help="nudge, deg (default 10)")
args = parser.parse_args()
if not 0 < args.angle <= 30:
    parser.error("--angle must be between 0 and 30")

cfg = load_robot(args.robot)
servos = connect(cfg)

start_angles = read_angles(servos)
target_angles = {}

print(f"=== {args.robot.upper()} FORWARD MOVEMENT TEST ===")

for sid in cfg.ids:
    start = start_angles[sid]
    target = cfg.check_angle(sid, start + cfg.forward_sign(sid) * args.angle)
    target_angles[sid] = target
    print(f"Servo {sid} ({cfg.name(sid)}): {start:.2f} -> {target:.2f}")

input("\nConfirm clearance. Press Enter to move forward...")

for sid, servo in servos.items():
    servo.move(target_angles[sid], time=MOVE_TIME)
time.sleep(MOVE_TIME / 1000 + 0.5)

print("\n=== Current Positions ===")
for sid, angle in read_angles(servos).items():
    print(f"Servo {sid}: {angle:.2f}°")

input("\nPress Enter to return to starting positions...")

for sid, servo in servos.items():
    servo.move(start_angles[sid], time=MOVE_TIME)
time.sleep(MOVE_TIME / 1000 + 0.5)

print("\n=== Final Positions ===")
for sid, angle in read_angles(servos).items():
    print(f"Servo {sid}: {angle:.2f}°")

print("\nTest completed!")
