"""Move the robot to a pose saved with save_pose.py (poses/<robot>_<name>.json).

    python3 load_pose.py --robot robot1 neutral
    python3 load_pose.py --robot robot1 robot1_neutral.json   # the file name works too
"""
import argparse
import json
import time
from pathlib import Path

from robot import add_robot_arg, connect, load_robot

POSE_DIR = Path(__file__).resolve().parent / "poses"
SERVO_MAP = {}       # {id: name}, from robots/<robot>.json in main()


def load_pose(filename):
    """Read and validate a saved pose."""
    path = POSE_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(f"Pose not found: {path}")

    with open(path) as f:
        data = json.load(f)

    angles = {
        int(sid): float(angle)
        for sid, angle in data.items()
    }

    if set(angles) != set(SERVO_MAP):
        raise ValueError("Pose must contain all 8 servos")

    for sid, angle in angles.items():
        if not 0 <= angle <= 240:
            raise ValueError(
                f"Servo {sid}: invalid angle {angle}"
            )

    return angles


def move_to_pose(cfg, angles, duration=2000):
    """Move all eight servos to the target pose."""
    servos = connect(cfg)

    print(f"\n=== {cfg.robot.upper()} POSE TRANSITION ===")

    for sid, name in SERVO_MAP.items():
        servo = servos[sid]

        current = servo.get_physical_angle()
        target = angles[sid]

        print(
            f"Servo {sid} ({name}): "
            f"{current:.2f} -> {target:.2f} deg"
        )

    print("\nWARNING: All eight servos will move.")
    print("Support the robot before transitioning.")

    input("\nPress Enter to move to pose...")

    for sid, servo in servos.items():
        servo.move(angles[sid], time=duration)

    time.sleep(duration / 1000 + 0.5)

    print("\n=== Final Servo Positions ===")

    for sid, servo in servos.items():
        actual = servo.get_physical_angle()
        error = actual - angles[sid]

        print(
            f"Servo {sid}: "
            f"{actual:.2f} deg "
            f"(error: {error:+.2f} deg)"
        )

    print("\nPose transition completed!")


def main():
    global SERVO_MAP
    parser = argparse.ArgumentParser(
        description="Move the robot to a saved pose"
    )
    add_robot_arg(parser)

    parser.add_argument(
        "pose",
        help="Pose name, e.g. neutral (-> poses/<robot>_neutral.json), or a file name"
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=2000,
        help="Movement duration in milliseconds"
    )

    args = parser.parse_args()

    if Path(args.pose).name != args.pose:
        parser.error("Provide a pose name or file name, not a path")

    if args.duration <= 0:
        parser.error("Duration must be positive")

    cfg = load_robot(args.robot)
    SERVO_MAP = {sid: cfg.name(sid) for sid in cfg.ids}
    filename = args.pose if args.pose.endswith(".json") else f"{args.robot}_{args.pose}.json"
    angles = load_pose(filename)
    move_to_pose(cfg, angles, duration=args.duration)


if __name__ == "__main__":
    main()
