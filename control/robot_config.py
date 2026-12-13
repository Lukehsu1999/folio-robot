"""Load a robot config (e.g. robot2_config.json) and convert between sim and servo angles.

    from robot_config import load
    cfg = load()                          # robot2_config.json next to this file
    cfg = load("robot1")                  # robot1_config.json (or pass a path)
    cfg.servo_id("RF", "knee")            # -> 2
    cfg.servo_deg(2, 0.3)                 # sim angle (rad) -> servo command (deg)
    cfg.sim_rad(2, 137.2)                 # servo reading (deg) -> sim angle (rad)
    cfg.pose_to_servos({"RF": (hip_rad, knee_rad), ...})   # sim gait output -> {id: deg}
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent / "robot2_config.json"


@dataclass
class Servo:
    id: int
    name: str
    leg: str          # RF, LF, RB, LB
    joint: str        # hip or knee
    neutral_deg: float
    sim_sign: int     # +1 or -1


class RobotConfig:
    def __init__(self, data: dict):
        self.robot = data.get("robot", "")
        self.port = data.get("port", "/dev/ttyUSB0")
        self.angle_min, self.angle_max = data.get("angle_range_deg", [0.0, 240.0])
        self.servos = {}
        for key, s in data["servos"].items():
            if s["sim_sign"] not in (1, -1):
                raise ValueError(f"servo {key}: sim_sign must be +1 or -1")
            self.servos[int(key)] = Servo(int(key), s["name"], s["leg"], s["joint"],
                                          float(s["neutral_deg"]), int(s["sim_sign"]))
        self._by_joint = {(s.leg, s.joint): s.id for s in self.servos.values()}

    @property
    def neutral(self) -> dict:
        return {sid: s.neutral_deg for sid, s in self.servos.items()}

    def servo_id(self, leg: str, joint: str) -> int:
        return self._by_joint[(leg, joint)]

    def servo_deg(self, sid: int, sim_rad: float) -> float:
        """Sim joint angle (rad) -> servo command (deg). Raises if outside the servo's range."""
        s = self.servos[sid]
        deg = s.neutral_deg + s.sim_sign * math.degrees(sim_rad)
        if not self.angle_min <= deg <= self.angle_max:
            raise ValueError(f"servo {sid} ({s.name}): {deg:.1f} deg is out of range")
        return deg

    def sim_rad(self, sid: int, servo_deg: float) -> float:
        """Servo reading (deg) -> sim joint angle (rad)."""
        s = self.servos[sid]
        return math.radians((servo_deg - s.neutral_deg) * s.sim_sign)

    def pose_to_servos(self, pose: dict) -> dict:
        """{leg: (hip_rad, knee_rad)}, as folio_sim.Gait returns -> {servo id: deg}."""
        out = {}
        for leg, (hip, knee) in pose.items():
            out[self.servo_id(leg, "hip")] = self.servo_deg(self.servo_id(leg, "hip"), hip)
            out[self.servo_id(leg, "knee")] = self.servo_deg(self.servo_id(leg, "knee"), knee)
        return out


def load(path=DEFAULT) -> RobotConfig:
    """Load a config by robot name ("robot1", "robot2") or by path."""
    if isinstance(path, str) and not path.endswith(".json"):
        path = DEFAULT.parent / f"{path}_config.json"
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"Config not found: {path}\n"
                         f"Copy {path.name} into {path.parent} (next to robot_config.py).")
    return RobotConfig(json.loads(path.read_text()))
