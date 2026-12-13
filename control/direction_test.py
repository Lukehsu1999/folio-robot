"""Find which way each servo turns: does a + angle move the foot forward or backward?

Works for robot1 and robot2 (both modelled in sim/). The hips swing the leg around a vertical
axis (yaw); the knees swing the lower leg fore-aft (pitch). One servo at a time, the script turns
it +DELTA degrees from neutral, holds it there, and asks what the foot did. Answers are saved to
<robot>_config.json (load it with robot_config.load) with the matching sign in the simulation.

    python3 direction_test.py                 # robot2: all 8 servos, neutral 120 deg, +15 deg
    python3 direction_test.py --robot robot1  # robot1: neutral from poses/robot1_neutral.json
    python3 direction_test.py --servos 1 2    # only some servos
    python3 direction_test.py --neutral-file my_pose.json   # per-servo neutral from poses/
    python3 direction_test.py --dry-run       # no hardware: rehearse the prompts

SAFETY: hold the robot up (or rest the body on a stand) so all four feet hang free.

How to read "forward": forward is the direction the robot's head (front legs) points.
    Hip:  watch the FOOT. Seen from the side, did it move toward the front or the back?
    Knee: watch the FOOT. Did the lower leg swing its foot toward the front or the back?

Simulation sign (sim/folio_sim.py, angle 0 = neutral):
    Hip  +  = counter-clockwise seen from above: foot FORWARD on the right legs,
              BACKWARD on the left legs (both robots).
    Knee +  = foot swings FORWARD on every leg for robot2, BACKWARD for robot1.
    sim_sign = +1 means servo angle increases when the sim angle increases, so
        servo_deg = neutral_deg + sim_sign * degrees(sim_angle)
"""
import argparse
import json
import time
from pathlib import Path

try:
    from pylx16a.lx16a import LX16A
except ImportError:          # only --dry-run works without the library (e.g. on a laptop)
    LX16A = None

PORT = "/dev/ttyUSB0"
POSE_DIR = Path(__file__).resolve().parent / "poses"
CONTROL_DIR = Path(__file__).resolve().parent

ROBOTS = {
    "robot2": {
        # odd IDs are hips, even IDs are the knee on the same leg
        "servos": {1: ("RF", "hip"), 2: ("RF", "knee"), 3: ("LF", "hip"), 4: ("LF", "knee"),
                   5: ("RB", "hip"), 6: ("RB", "knee"), 7: ("LB", "hip"), 8: ("LB", "knee")},
        "sim_knee_plus": "forward",
        "neutral_file": None,              # no saved pose yet: nominal 120 deg every servo
    },
    "robot1": {
        "servos": {1: ("LF", "knee"), 2: ("LF", "hip"), 3: ("RB", "knee"), 4: ("RB", "hip"),
                   5: ("RF", "knee"), 6: ("RF", "hip"), 7: ("LB", "hip"), 8: ("LB", "knee")},
        "sim_knee_plus": "backward",
        "neutral_file": "robot1_neutral.json",   # saved on robot1 with save_pose.py
    },
}
ROBOT = "robot2"
SERVO_MAP = ROBOTS[ROBOT]["servos"]        # set from --robot in main()
LEG_NAME = {"RF": "Right Front", "LF": "Left Front", "RB": "Right Back", "LB": "Left Back"}

ANGLE_MIN, ANGLE_MAX = 0.0, 240.0   # LX-16A physical range
RATED_VIN_MAX = 8.4                 # LX-16A rated supply: 6-8.4 V
MOVE_MS = 1000                      # slow, so the motion is easy to see


def name(sid):
    leg, joint = SERVO_MAP[sid]
    return f"{LEG_NAME[leg]} {joint.capitalize()}"


def sim_plus_moves_foot(sid):
    """Which way the foot moves when the SIMULATION angle increases."""
    leg, joint = SERVO_MAP[sid]
    if joint == "knee":
        return ROBOTS[ROBOT]["sim_knee_plus"]
    return "forward" if leg in ("RF", "RB") else "backward"


class FakeServo:
    """Stand-in for LX16A in --dry-run mode. Starts with torque off, like a servo at power-up."""
    angles = {}

    def __init__(self, sid):
        self.sid = sid
        self.torque = False
        FakeServo.angles.setdefault(sid, 120.0)

    def get_physical_angle(self):
        return FakeServo.angles[self.sid]

    def move(self, angle, time=0):
        if not self.torque:
            raise RuntimeError(f"Servo {self.sid}: torque must be enabled to move")
        print(f"    [dry-run] servo {self.sid} -> {angle:.1f} deg over {time} ms")
        FakeServo.angles[self.sid] = angle

    def is_torque_enabled(self, poll_hardware=False):
        return self.torque

    def enable_torque(self):
        self.torque = True

    def is_motor_mode(self, poll_hardware=False):
        return False

    def servo_mode(self):
        pass

    def get_vin(self):
        return 7400

    def get_vin_limits(self, poll_hardware=False):
        return 4500, 12000

    def get_angle_limits(self, poll_hardware=False):
        return 0.0, 240.0


def connect(dry_run):
    if dry_run:
        return FakeServo
    if LX16A is None:
        raise SystemExit("pylx16a is not installed: pip install pylx16a (or use --dry-run)")
    LX16A.initialize(PORT)
    return LX16A


def load_neutral(args):
    neutral_file = args.neutral_file
    if neutral_file is None and args.neutral is None:
        neutral_file = ROBOTS[ROBOT]["neutral_file"]
    if neutral_file:
        path = POSE_DIR / neutral_file
        print(f"Neutral pose: {path}")
        data = json.loads(path.read_text())
        neutral = {int(k): float(v) for k, v in data.items()}
        missing = set(SERVO_MAP) - set(neutral)
        if missing:
            raise SystemExit(f"{path} is missing servos {sorted(missing)}")
        return neutral
    return {sid: args.neutral if args.neutral is not None else 120.0 for sid in SERVO_MAP}


def prepare(servos, neutral, delta):
    """Report each servo's state and make sure it will accept move commands.

    LX-16A servos power up with torque OFF (unloaded). pylx16a reads that state when it
    connects and then refuses to move the servo, so turn torque on here. Also leave motor
    (continuous rotation) mode, and check the supply voltage and the stored angle limits:
    below the minimum voltage, or outside its limits, a servo will not move.
    """
    print(f"\n{'ID':>2}  {'Joint':<18}{'angle':>7}  torque  mode    {'Vin':>6}  limits")
    problems = []
    for sid, s in servos.items():
        angle = s.get_physical_angle()
        torque = s.is_torque_enabled(poll_hardware=True)
        motor = s.is_motor_mode(poll_hardware=True)
        vin = s.get_vin() / 1000
        vlo, vhi = (v / 1000 for v in s.get_vin_limits(poll_hardware=True))
        alo, ahi = s.get_angle_limits(poll_hardware=True)
        print(f"{sid:>2}  {name(sid):<18}{angle:7.1f}  {'on ' if torque else 'OFF':<6}  "
              f"{'MOTOR' if motor else 'servo':<6}  {vin:5.2f}V  {alo:.0f}-{ahi:.0f} deg")
        if vin > RATED_VIN_MAX:
            problems.append(f"servo {sid}: supply {vin:.2f} V is above the LX-16A rating "
                            f"({RATED_VIN_MAX} V max). Use a 2S battery or a ~7.4 V regulator; "
                            f"do not raise the servo's voltage limit.")
        if not vlo <= vin <= vhi:
            problems.append(f"servo {sid}: supply {vin:.2f} V is outside its "
                            f"{vlo:.1f}-{vhi:.1f} V limits; it will not move. Check the battery.")
        for target in (neutral[sid], neutral[sid] + delta):
            if not alo <= target <= ahi:
                problems.append(f"servo {sid}: {target:.1f} deg is outside its stored "
                                f"angle limits {alo:.0f}-{ahi:.0f} deg.")
        if motor:
            s.servo_mode()
            print(f"    servo {sid}: was in motor mode -> switched to servo mode")
        if not torque:
            s.enable_torque()   # holds the current position
            print(f"    servo {sid}: torque was OFF -> turned ON")
    return problems


def move_and_wait(servo, angle, ms=MOVE_MS):
    """Move, wait, and read back where the servo actually went."""
    before = servo.get_physical_angle()
    servo.move(angle, time=ms)
    time.sleep(ms / 1000 + 0.3)
    after = servo.get_physical_angle()
    note = ""
    if abs(after - angle) > 5:
        note = ("   <-- DID NOT REACH TARGET" if abs(after - before) > 2
                else "   <-- DID NOT MOVE (power? blocked? wrong ID?)")
    print(f"    commanded {angle:6.1f}  measured {before:6.1f} -> {after:6.1f} deg{note}")
    return after


def ask(prompt, choices):
    while True:
        a = input(prompt).strip().lower()
        if a in choices:
            return a
        print(f"    Please type one of: {', '.join(choices)}")


def main():
    global ROBOT, SERVO_MAP
    p = argparse.ArgumentParser(description="Test the + direction of each servo")
    p.add_argument("--robot", choices=ROBOTS, default="robot2")
    p.add_argument("--servos", type=int, nargs="+", default=list(range(1, 9)),
                   help="servo IDs to test (default: all)")
    p.add_argument("--neutral", type=float,
                   help="neutral angle for every servo, deg (default: robot2 120, "
                        "robot1 poses/robot1_neutral.json)")
    p.add_argument("--neutral-file", help="per-servo neutral pose in poses/, e.g. robot1_neutral.json")
    p.add_argument("--delta", type=float, default=15.0, help="test nudge, deg (default 15)")
    p.add_argument("--dry-run", action="store_true", help="no hardware; just rehearse")
    args = p.parse_args()
    ROBOT = args.robot
    SERVO_MAP = ROBOTS[ROBOT]["servos"]

    bad = [s for s in args.servos if s not in SERVO_MAP]
    if bad:
        p.error(f"unknown servo IDs {bad}; valid: 1-8")
    if not 3 <= args.delta <= 30:
        p.error("--delta must be between 3 and 30 deg")

    neutral = load_neutral(args)
    for sid in args.servos:
        if not ANGLE_MIN <= neutral[sid] + args.delta <= ANGLE_MAX:
            p.error(f"servo {sid}: {neutral[sid] + args.delta:.1f} deg is out of range")

    Servo = connect(args.dry_run)
    servos = {sid: Servo(sid) for sid in SERVO_MAP}

    print(f"\n=== SERVO DIRECTION TEST ({ROBOT}) ===")
    if args.dry_run:
        print("*** DRY RUN: no servo will move. Run without --dry-run to test the robot. ***")
    problems = prepare(servos, neutral, args.delta)
    if problems:
        print("\nPROBLEMS:")
        for msg in problems:
            print("  - " + msg)
        if input("Continue anyway? [y/N] ").strip().lower() != "y":
            return
    print("\nCurrent angle -> neutral:")
    for sid in SERVO_MAP:
        cur = servos[sid].get_physical_angle()
        far = "   <-- big move, check clearance" if abs(cur - neutral[sid]) > 20 else ""
        print(f"  Servo {sid} {name(sid):<17} {cur:6.1f} -> {neutral[sid]:6.1f} deg{far}")
    print("\nHold the robot up so ALL FOUR FEET HANG FREE.")
    input("Press Enter to move every servo to neutral...")
    for sid in SERVO_MAP:
        servos[sid].move(neutral[sid], time=2000)
    time.sleep(2.5)

    results = {}
    try:
        for sid in args.servos:
            leg, joint = SERVO_MAP[sid]
            s, n = servos[sid], neutral[sid]
            what = ("hip (yaw): the leg swings around a vertical axis" if joint == "hip"
                    else "knee (pitch): the lower leg swings fore-aft")
            print(f"\n--- Servo {sid}: {name(sid)} --- {what}")
            input(f"Watch the {LEG_NAME[leg].upper()} foot. Press Enter to turn servo {sid} "
                  f"+{args.delta:g} deg ({n:.1f} -> {n + args.delta:.1f})...")
            while True:
                move_and_wait(s, n + args.delta)
                a = ask("Holding at +. Did the FOOT move [f]orward, [b]ackward, "
                        "[n]ot at all, [r]epeat, [s]kip? ", ["f", "b", "n", "r", "s"])
                move_and_wait(s, n)
                if a != "r":
                    break
                print("    Repeating...")
                time.sleep(0.5)

            if a == "s":
                print("    Skipped.")
                continue
            if a == "n":
                print("    No motion seen: check the wiring/ID, power, or try a larger --delta.")
                results[sid] = {"name": name(sid), "plus_moves_foot": None, "sim_sign": None}
                continue

            seen = "forward" if a == "f" else "backward"
            sim_sign = 1 if seen == sim_plus_moves_foot(sid) else -1
            results[sid] = {"name": name(sid), "leg": leg, "joint": joint,
                            "plus_moves_foot": seen, "sim_sign": sim_sign}
            print(f"    Servo + moves the foot {seen.upper()}  ->  sim_sign {sim_sign:+d}")
    except KeyboardInterrupt:
        print("\nInterrupted: returning the servo to neutral.")
        for sid in args.servos:
            servos[sid].move(neutral[sid], time=MOVE_MS)
        time.sleep(MOVE_MS / 1000 + 0.3)

    if not results:
        print("\nNo results to save.")
        return

    print("\n=== RESULTS ===")
    print(f"{'ID':>2}  {'Joint':<18} {'+ moves foot':<13} sim_sign")
    for sid, r in sorted(results.items()):
        plus = r["plus_moves_foot"] or "no motion"
        sign = f"{r['sim_sign']:+d}" if r["sim_sign"] else "-"
        print(f"{sid:>2}  {r['name']:<18} {plus:<13} {sign}")
    print("\nservo_deg = neutral_deg + sim_sign * degrees(sim_angle)")

    if args.dry_run:
        print("\n(dry run: nothing saved)")
        return
    save_config(results, neutral)


def save_config(results, neutral):
    """Write the answers into <robot>_config.json, keeping servos not tested this time."""
    path = CONTROL_DIR / f"{ROBOT}_config.json"
    if path.is_file():
        cfg = json.loads(path.read_text())
    else:
        cfg = {
            "_comment": [
                f"{ROBOT}. Load with robot_config.load('{ROBOT}').",
                "servo_deg = neutral_deg + sim_sign * degrees(sim_angle_rad)",
                "sim angle 0 = neutral pose. Sim hip + = counter-clockwise seen from above "
                "(foot forward on right legs, backward on left legs); sim knee + = foot swings "
                + ROBOTS[ROBOT]["sim_knee_plus"] + ".",
                "sim_sign and plus_moves_foot measured with direction_test.py.",
            ],
            "robot": ROBOT, "port": PORT, "angle_range_deg": [ANGLE_MIN, ANGLE_MAX],
            "servos": {},
        }
    saved = []
    for sid, r in sorted(results.items()):
        if r["sim_sign"] is None:
            continue                      # no motion seen: keep any earlier answer
        cfg["servos"][str(sid)] = {
            "name": r["name"], "leg": r["leg"], "joint": r["joint"],
            "neutral_deg": round(neutral[sid], 2), "sim_sign": r["sim_sign"],
            "plus_moves_foot": r["plus_moves_foot"],
        }
        saved.append(sid)
    cfg["servos"] = dict(sorted(cfg["servos"].items(), key=lambda kv: int(kv[0])))
    if not saved:
        print("\nNothing to save.")
        return
    path.write_text(json.dumps(cfg, indent=4) + "\n")
    print(f"\nSaved servos {saved} to {path}")
    missing = sorted(set(range(1, 9)) - {int(k) for k in cfg["servos"]})
    if missing:
        print(f"Still missing servos {missing}: run again with --servos {' '.join(map(str, missing))}")


if __name__ == "__main__":
    main()
