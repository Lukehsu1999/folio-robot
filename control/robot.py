"""One robot: its config (robots/<robot>.json) and its servos.

    from robot import load_robot, connect, ease_to, read_angles
    cfg = load_robot("robot1")            # or a path to a .json file
    cfg.servo_id("RF", "knee")            # -> 5
    cfg.servo_deg(5, 0.3)                 # sim angle (rad) -> servo command (deg)
    cfg.sim_rad(5, 137.2)                 # servo reading (deg) -> sim angle (rad)
    cfg.pose_to_servos(gait(t))           # {leg: (hip_rad, knee_rad)} -> {servo id: deg}
    servos = connect(cfg)                 # {id: LX16A}, torque on; connect(cfg, dry_run=True)
    ease_to(servos, cfg.neutral, 2.0)

The config holds, per servo: name, leg, joint, neutral angle, and the sign between servo and
sim angles (measured with direction_test.py):
    servo_deg = neutral_deg + sim_sign * degrees(sim_angle_rad)
"""
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

try:
    from pylx16a.lx16a import LX16A
except ImportError:          # only dry runs work without the library (e.g. on a laptop)
    LX16A = None

ROBOTS_DIR = Path(__file__).resolve().parent / "robots"
ROBOT_NAMES = ["robot1", "robot2"]
LEG_NAME = {"RF": "Right Front", "LF": "Left Front", "RB": "Right Back", "LB": "Left Back"}


@dataclass
class Servo:
    id: int
    name: str
    leg: str                      # RF, LF, RB, LB
    joint: str                    # hip or knee
    neutral_deg: float
    sim_sign: int                 # +1 or -1
    plus_moves_foot: str = ""     # "forward" / "backward": what servo angle + does


class RobotConfig:
    def __init__(self, data: dict, path=None):
        self.path = path
        self.data = data
        self.robot = data.get("robot", "")
        self.port = data.get("port", "/dev/ttyUSB0")
        self.angle_min, self.angle_max = data.get("angle_range_deg", [0.0, 240.0])
        self.servos = {}
        for key, s in data["servos"].items():
            if s.get("sim_sign") not in (1, -1):
                raise ValueError(f"servo {key}: sim_sign must be +1 or -1")
            self.servos[int(key)] = Servo(int(key), s["name"], s["leg"], s["joint"],
                                          float(s["neutral_deg"]), int(s["sim_sign"]),
                                          s.get("plus_moves_foot", ""))
        self._by_joint = {(s.leg, s.joint): s.id for s in self.servos.values()}

    @property
    def ids(self) -> list:
        return sorted(self.servos)

    @property
    def neutral(self) -> dict:
        return {sid: s.neutral_deg for sid, s in self.servos.items()}

    def name(self, sid: int) -> str:
        return self.servos[sid].name

    def servo_id(self, leg: str, joint: str) -> int:
        return self._by_joint[(leg, joint)]

    def forward_sign(self, sid: int) -> int:
        """+1 if increasing this servo's angle moves its foot forward, else -1."""
        return 1 if self.servos[sid].plus_moves_foot == "forward" else -1

    def check_angle(self, sid: int, deg: float) -> float:
        if not (math.isfinite(deg) and self.angle_min <= deg <= self.angle_max):
            raise ValueError(f"servo {sid} ({self.name(sid)}): {deg:.1f} deg is out of range "
                             f"{self.angle_min:g}-{self.angle_max:g}")
        return deg

    def servo_deg(self, sid: int, sim_rad: float) -> float:
        """Sim joint angle (rad) -> servo command (deg). Raises if outside the servo's range."""
        s = self.servos[sid]
        return self.check_angle(sid, s.neutral_deg + s.sim_sign * math.degrees(sim_rad))

    def sim_rad(self, sid: int, servo_deg: float) -> float:
        """Servo reading (deg) -> sim joint angle (rad)."""
        s = self.servos[sid]
        return math.radians((servo_deg - s.neutral_deg) * s.sim_sign)

    def pose_to_servos(self, pose: dict) -> dict:
        """{leg: (hip_rad, knee_rad)}, as a Gait returns -> {servo id: deg}."""
        out = {}
        for leg, (hip, knee) in pose.items():
            out[self.servo_id(leg, "hip")] = self.servo_deg(self.servo_id(leg, "hip"), hip)
            out[self.servo_id(leg, "knee")] = self.servo_deg(self.servo_id(leg, "knee"), knee)
        return out

    def save(self):
        """Write the config back to its file (e.g. after a new neutral pose)."""
        for sid, s in self.servos.items():
            self.data["servos"][str(sid)]["neutral_deg"] = round(s.neutral_deg, 2)
        Path(self.path).write_text(json.dumps(self.data, indent=4) + "\n")


def robot_path(name_or_path) -> Path:
    p = Path(name_or_path)
    return p if p.suffix == ".json" else ROBOTS_DIR / f"{name_or_path}.json"


def load_robot(name_or_path) -> RobotConfig:
    """Load a config by robot name ("robot1", "robot2") or by path."""
    path = robot_path(name_or_path)
    if not path.is_file():
        raise SystemExit(f"Robot config not found: {path}\n"
                         f"Copy the robots/ folder next to robot.py.")
    return RobotConfig(json.loads(path.read_text()), path)


def add_robot_arg(parser, required=True):
    """The --robot option every control script uses."""
    parser.add_argument("--robot", choices=ROBOT_NAMES, required=required,
                        help="which robot (config in robots/<robot>.json)")


# ---------------------------------------------------------------------------
# Servos
# ---------------------------------------------------------------------------
class FakeServo:
    """Stand-in for LX16A in dry runs. Starts with torque off, like a servo at power-up, and
    follows commands at SPEED deg/s, like a loaded servo that lags, so a dry run with --log
    produces a realistic log to test the analysis on."""
    SPEED = 200.0            # deg/s (~0.3 s / 60 deg)
    VERBOSE = False          # print every move (direction_test.py)
    _angles = {}             # shared across instances, like the real bus

    def __init__(self, sid):
        self.sid = sid
        self.torque = False
        FakeServo._angles.setdefault(sid, 120.0)
        self.target = FakeServo._angles[sid]
        self.t = time.monotonic()

    def _update(self):
        now = time.monotonic()
        step = self.SPEED * (now - self.t)
        pos = FakeServo._angles[self.sid]
        FakeServo._angles[self.sid] = pos + max(-step, min(step, self.target - pos))
        self.t = now

    def get_physical_angle(self):
        self._update()
        return FakeServo._angles[self.sid]

    def move(self, angle, time=0):
        if not self.torque:
            raise RuntimeError(f"Servo {self.sid}: torque must be enabled to move")
        self._update()
        if self.VERBOSE:
            print(f"    [dry-run] servo {self.sid} -> {angle:.1f} deg over {time} ms")
        self.target = angle
        if time >= 200:      # slow moves (poses, neutral): treat as done
            FakeServo._angles[self.sid] = angle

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

    def get_temp(self):
        return 35


def connect(cfg, dry_run=False, torque=True, ids=None) -> dict:
    """Open the bus and return {id: servo}. With torque=True, turn torque on where it is off:
    servos power up with torque off, and pylx16a refuses to move them until it is on."""
    ids = ids or cfg.ids
    if dry_run:
        servos = {sid: FakeServo(sid) for sid in ids}
    else:
        if LX16A is None:
            raise SystemExit("pylx16a is not installed: pip install pylx16a (or use --dry-run)")
        LX16A.initialize(cfg.port)
        servos = {sid: LX16A(sid) for sid in ids}
    if torque:
        for s in servos.values():
            if not s.is_torque_enabled(poll_hardware=True):
                s.enable_torque()
    return servos


def ease_to(servos, targets, seconds=1.5):
    """Move every servo in `targets` there over `seconds`, and wait."""
    for sid, deg in targets.items():
        servos[sid].move(deg, time=int(seconds * 1000))
    time.sleep(seconds + 0.3)


def read_angles(servos) -> dict:
    return {sid: s.get_physical_angle() for sid, s in servos.items()}
