"""Gait maths and gait files. The one copy, shared by the robot (walk.py) and the simulation
(sim/folio_sim.py builds on this Gait and adds the 'ik' kind, which needs MuJoCo's kinematics).

Pure Python: runs on the Pi without numpy or MuJoCo.

A Gait turns time t (s) into sim joint angles {leg: (hip_rad, knee_rad)}; angle 0 = neutral.
robots/<robot>.json turns those into servo angles (robot.py).

Gait files (gaits/<name>.json) store one gait, with the robot it is for:

    {"robot": "robot1", "kind": "sine", "pattern": "trot", "period": 0.5,
     "stride": 25, "lift": 25, "duty": 0.5, "knee_sign": -1,
     "notes": ["what it does, how it did on the robot"]}

    from gait import load_gait
    g, info = load_gait("robot1_trot_cal")      # or a path to a .json file
    g(0.1)                                      # -> {"LF": (hip, knee), ...}
"""
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

GAITS_DIR = Path(__file__).resolve().parent / "gaits"
LEGS = ["LF", "LB", "RB", "RF"]

# Phase offset of each leg, as a fraction of the cycle.
PATTERNS = {
    "crawl": {"LF": 0.80, "RB": 0.55, "RF": 0.30, "LB": 0.05},   # one leg at a time
    "trot": {"LF": 0.0, "RB": 0.0, "RF": 0.5, "LB": 0.5},        # diagonal pairs
    "pace": {"LF": 0.0, "LB": 0.0, "RF": 0.5, "RB": 0.5},        # same-side pairs
    "bound": {"LF": 0.0, "RF": 0.0, "LB": 0.5, "RB": 0.5},       # front pair, back pair
    "pronk": {"LF": 0.0, "RF": 0.0, "LB": 0.0, "RB": 0.0},       # all together
}
KINDS = ["sine", "crawl_hw", "ik"]

# Sign that makes a positive sim joint angle move the foot FORWARD.
# Sim hip + = counter-clockwise seen from above (both robots). Sim knee + = foot forward on
# robot2, backward on robot1. sim/folio_sim.py checks these against the robots' geometry.
HIP_FWD = {"robot1": {"LF": -1.0, "LB": -1.0, "RB": 1.0, "RF": 1.0},
           "robot2": {"LF": -1.0, "LB": -1.0, "RB": 1.0, "RF": 1.0}}
KNEE_FWD = {"robot1": {leg: -1.0 for leg in LEGS},
            "robot2": {leg: 1.0 for leg in LEGS}}


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def ramp(t, period):
    """Fade the motion in over the first cycle."""
    return min(1.0, t / max(period, 1e-6))


@dataclass
class Gait:
    kind: str = "sine"           # "sine" | "crawl_hw" | "ik" (ik: simulation only)
    pattern: str = "trot"        # key of PATTERNS
    period: float = 0.6          # s per gait cycle
    stride: float = 20.0         # deg hip amplitude (ik: mm half-stride)
    lift: float = 30.0           # deg knee lift (ik: mm foot lift)
    duty: float = 0.5            # stance fraction (crawl_hw / ik)
    knee_sign: float = 1.0       # +1: the knee swings the foot forward during the swing
    direction: float = 1.0       # +1 forward, -1 backward
    turn: float = 0.0            # -1..1: shrink one side's stride to turn
    robot: str = "robot2"

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {self.kind!r}")
        if self.pattern not in PATTERNS:
            raise ValueError(f"pattern must be one of {list(PATTERNS)}, not {self.pattern!r}")
        if self.robot not in KNEE_FWD:
            raise ValueError(f"robot must be one of {list(KNEE_FWD)}, not {self.robot!r}")
        if self.period <= 0:
            raise ValueError("period must be positive")

    def label(self):
        unit = "mm" if self.kind == "ik" else "deg"
        return (f"{self.kind}/{self.pattern} T={self.period:.2f}s stride={self.stride:g}{unit} "
                f"lift={self.lift:g}{unit} duty={self.duty:.2f}")

    def leg_ik(self, leg, forward, up, knee_sign):
        raise NotImplementedError("'ik' gaits need sim/folio_sim.py (MuJoCo kinematics)")

    def __call__(self, t):
        out = {}
        amp = ramp(t, self.period)
        hip_fwd, knee_fwd = HIP_FWD[self.robot], KNEE_FWD[self.robot]
        for leg in LEGS:
            ks = self.knee_sign * knee_fwd[leg]   # raw knee sign for this robot
            phase = (t / self.period + PATTERNS[self.pattern][leg]) % 1.0
            side = 1.0 - self.turn if leg in ("LF", "LB") else 1.0 + self.turn
            if self.kind == "sine":
                # Hip sweeps sin(phi); the knee lifts while the foot moves forward
                # (cos(phi) > 0), i.e. during the swing.
                phi = 2 * math.pi * phase
                hip = hip_fwd[leg] * math.radians(self.stride) * math.sin(phi)
                knee = ks * math.radians(self.lift) * max(0.0, math.cos(phi))
                out[leg] = (self.direction * side * amp * hip, amp * knee)
            elif self.kind == "crawl_hw":
                # Smoothstep stance (hip front -> back, foot down) and swing (lift, hip back
                # -> front), from the original walk.py.
                if phase < self.duty:
                    hn, kn = 1.0 - 2.0 * smoothstep(phase / self.duty), 0.0
                else:
                    p = (phase - self.duty) / (1.0 - self.duty)
                    hn, kn = -1.0 + 2.0 * smoothstep(p), math.sin(math.pi * p) ** 2
                hip = hip_fwd[leg] * math.radians(self.stride) * hn
                knee = ks * math.radians(self.lift) * kn
                out[leg] = (self.direction * side * amp * hip, amp * knee)
            else:  # ik: straight foot path on the ground, half-sine arc in the air
                s = self.stride / 1000.0 * side * amp
                h = self.lift / 1000.0 * amp
                if phase < self.duty:
                    p = phase / self.duty
                    fwd, up = s * (1 - 2 * p), 0.0
                else:
                    p = (phase - self.duty) / (1.0 - self.duty)
                    fwd, up = s * (-1 + 2 * smoothstep(p)), h * math.sin(math.pi * p)
                out[leg] = self.leg_ik(leg, self.direction * fwd, up, ks)
        return out


# ---------------------------------------------------------------------------
# Gait files
# ---------------------------------------------------------------------------
GAIT_KEYS = [f.name for f in fields(Gait)]
FILE_ONLY_KEYS = {"name", "notes"}


def gait_path(name_or_path):
    """'robot1_trot_cal' -> gaits/robot1_trot_cal.json; a path to a .json file is kept."""
    p = Path(name_or_path)
    if p.suffix == ".json":
        return p
    return GAITS_DIR / f"{name_or_path}.json"


def list_gaits(robot=None):
    """Names of the gait files in gaits/, optionally only those for `robot`."""
    names = []
    for p in sorted(GAITS_DIR.glob("*.json")):
        if robot is None or json.loads(p.read_text()).get("robot") == robot:
            names.append(p.stem)
    return names


def load_gait(name_or_path, cls=Gait):
    """Read a gait file. Returns (gait, info) where info has 'name', 'notes' and 'path'."""
    path = gait_path(name_or_path)
    if not path.is_file():
        known = ", ".join(list_gaits()) or "none"
        raise SystemExit(f"Gait not found: {path}\nGaits in {GAITS_DIR}: {known}")
    data = json.loads(path.read_text())
    unknown = set(data) - set(GAIT_KEYS) - FILE_ONLY_KEYS
    if unknown:
        raise SystemExit(f"{path}: unknown keys {sorted(unknown)}; allowed: {GAIT_KEYS}")
    if "robot" not in data:
        raise SystemExit(f"{path}: missing \"robot\"")
    gait = cls(**{k: v for k, v in data.items() if k in GAIT_KEYS})
    notes = data.get("notes", [])
    info = {"name": data.get("name", path.stem), "path": str(path),
            "notes": [notes] if isinstance(notes, str) else list(notes)}
    return gait, info


def save_gait(path, gait, notes=()):
    """Write a gait file. Fields left at their defaults (direction, turn) are omitted."""
    path = gait_path(path)
    defaults = Gait()
    data = {"robot": gait.robot}
    for k, v in asdict(gait).items():
        if k == "robot" or (k in ("direction", "turn") and v == getattr(defaults, k)):
            continue
        data[k] = v
    data["notes"] = list(notes)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=4) + "\n")
    return path
