"""Save the robot's current servo angles as a pose: poses/<robot>_<name>.json.
Torque is not turned on, so you can pose the legs by hand first.

    python3 save_pose.py --robot robot1 sitting
    python3 save_pose.py --robot robot2 neutral --as-neutral   # also make it the robot's
                                                               # neutral in robots/robot2.json
"""
import argparse
import json
import re
from pathlib import Path

from robot import add_robot_arg, connect, load_robot

# Save poses relative to this script
POSE_DIR = Path(__file__).resolve().parent / "poses"


def save_pose(cfg, name, overwrite=False, as_neutral=False):
    SERVO_MAP = {sid: cfg.name(sid) for sid in cfg.ids}
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(
            "Pose name must contain only letters, "
            "numbers, underscores, or hyphens."
        )

    POSE_DIR.mkdir(parents=True, exist_ok=True)
    output_file = POSE_DIR / f"{cfg.robot}_{name}.json"

    if output_file.exists() and not overwrite:
        raise FileExistsError(
            f"{output_file} already exists. "
            "Use --overwrite to replace it."
        )

    servos = connect(cfg, torque=False)

    print(f"\n=== {cfg.robot.upper()}: SAVE POSE '{name}' ===")
    print("Position all servos in the desired pose.")
    input("Press Enter to capture...")

    angles = {}

    for sid, label in SERVO_MAP.items():
        angle = servos[sid].get_physical_angle()

        if not 0 <= angle <= 240:
            raise ValueError(
                f"Servo {sid}: invalid angle {angle}"
            )

        angles[str(sid)] = round(angle, 2)

        print(f"Servo {sid} ({label}): {angle:.2f}°")

    print("\nCaptured pose:")
    print(json.dumps(angles, indent=4))

    confirm = input("\nSave this pose? (y/n): ").strip().lower()

    if confirm != "y":
        print("Cancelled.")
        return

    # Write atomically to avoid partial JSON files
    temporary_file = output_file.with_suffix(".tmp")

    with open(temporary_file, "w") as f:
        json.dump(angles, f, indent=4)
        f.write("\n")

    temporary_file.replace(output_file)

    print(f"\nPose saved: {output_file}")

    if as_neutral:
        for sid in cfg.ids:
            cfg.servos[sid].neutral_deg = angles[str(sid)]
        cfg.save()
        print(f"Neutral angles updated in {cfg.path}")


def main():
    parser = argparse.ArgumentParser(
        description="Save the robot's current servo pose"
    )
    add_robot_arg(parser)

    parser.add_argument(
        "name",
        help="Name of the pose, e.g. neutral"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing pose"
    )

    parser.add_argument(
        "--as-neutral",
        action="store_true",
        help="Also store these angles as the robot's neutral in robots/<robot>.json"
    )

    args = parser.parse_args()

    save_pose(load_robot(args.robot), args.name, args.overwrite, args.as_neutral)


if __name__ == "__main__":
    main()
