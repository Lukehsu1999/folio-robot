"""Folio quadruped simulation library (MuJoCo), for robot1 and robot2.

Conventions
-----------
* Each robot keeps the frame of its own CAD export (see `Robot.forward`):
  robot2: +x points from the front legs to the back legs, so FORWARD is -x.
  robot1: front legs at +x, so FORWARD is +x. +z is up for both.
* Joint angle 0 = the CAD pose (legs straight down). Angles are in radians internally.
* Leg names: LF, LB, RB, RF. Both robots: hip = yaw about +z, knee = pitch about +y.
* Every function takes `robot=` (a Robot or its name) and defaults to robot2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

SIM_DIR = Path(__file__).resolve().parent
LEGS = ["LF", "LB", "RB", "RF"]
LEG_NAME = {"LF": "LeftFront", "LB": "LeftBack", "RB": "RightBack", "RF": "RightFront"}


# ---------------------------------------------------------------------------
# Robots. Geometry (m) measured from each robot's CAD meshes / joint positions.
#   foot = P_hip + Rz(hip) * ( [0, dy, knee_z] + Ry(knee) * [0, 0, -calf] )
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Robot:
    name: str
    xml: Path
    forward: tuple            # unit vector of the robot's forward direction (along +-x)
    hip_pivot: dict           # leg -> (x, y) of the hip (yaw) axis
    knee_z: float             # height of the knee axis relative to the base frame
    calf: float               # knee axis -> sole of the foot
    foot_dy: dict             # leg -> sideways offset of the foot from its hip axis
    actuators: dict           # (leg, "hip"|"knee") -> actuator name
    foot_sites: dict          # leg -> site name at the sole
    foot_site_add: dict = field(default_factory=dict)  # leg -> (body, pos): sites to add
    servo_max_speed: float = math.radians(60) / 0.16   # rad/s, setpoint slew limit
    servo_note: str = ""

    @property
    def fwd(self) -> np.ndarray:
        return np.array(self.forward, dtype=float)


ROBOT2 = Robot(
    name="robot2",
    xml=SIM_DIR / "robot2.xml",
    forward=(-1.0, 0.0, 0.0),
    hip_pivot={"LF": (-0.005, -0.077), "LB": (0.185, -0.077),
               "RB": (0.185, 0.107), "RF": (-0.005, 0.107)},
    knee_z=-0.0622,
    calf=0.082,
    foot_dy={"LF": -0.0458, "LB": -0.0458, "RB": 0.0458, "RF": 0.0458},
    actuators={(l, j): LEG_NAME[l] + j.capitalize() for l in LEGS for j in ("hip", "knee")},
    foot_sites={l: f"{LEG_NAME[l]}Foot" for l in LEGS},
    servo_note="LX-16A (7.4 V): 0.16 s / 60 deg no-load, 17 kg*cm stall (forcerange in xml)",
)

ROBOT1 = Robot(
    name="robot1",
    xml=SIM_DIR / "robot1.xml",
    forward=(1.0, 0.0, 0.0),
    hip_pivot={"LF": (0.075, 0.137), "LB": (-0.075, 0.137),
               "RB": (-0.075, -0.137), "RF": (0.075, -0.137)},
    knee_z=0.0418 - 0.1101,          # hip 41.8 mm above the base origin, knee 110.1 mm below it
    calf=0.127,                      # knee axis -> lowest point of the shank
    foot_dy={"LF": 0.0841, "LB": 0.0841, "RB": -0.0841, "RF": -0.0841},  # 56.9 + 27.2 mm
    actuators={(l, j): f"{l}_{j}" for l in LEGS for j in ("hip", "knee")},
    foot_sites={l: f"{l}_foot" for l in LEGS},
    foot_site_add={l: (f"{l}_calf", (0.0, 0.0272 if l[0] == "L" else -0.0272, -0.127))
                   for l in LEGS},
    servo_note="default slew 0.16 s / 60 deg like robot2; measured on the real robot1 "
               "(walk logs): hips ~0.32 s / 60 deg, knees ~0.46 s / 60 deg, ~20 ms delay; "
               "torque 3.43 N*m from robot1.xml",
)

ROBOTS = {"robot1": ROBOT1, "robot2": ROBOT2}


def get_robot(robot) -> Robot:
    return ROBOTS[robot] if isinstance(robot, str) else robot


# robot2 aliases (older scripts import these names).
MODEL_PATH = ROBOT2.xml
FORWARD = ROBOT2.fwd
HIP_PIVOT = ROBOT2.hip_pivot
KNEE_Z = ROBOT2.knee_z
CALF = ROBOT2.calf
FOOT_Z = KNEE_Z - CALF
FOOT_DY = ROBOT2.foot_dy
SERVO_MAX_SPEED = ROBOT2.servo_max_speed   # 6.5 rad/s
SERVO_MAX_TORQUE = 1.67                     # N*m (also set as forcerange in robot2.xml)


# ---------------------------------------------------------------------------
# Kinematics
# ---------------------------------------------------------------------------
def fk(leg: str, hip: float, knee: float, robot=ROBOT2) -> np.ndarray:
    """Forward kinematics: foot position in the body frame."""
    r = get_robot(robot)
    xh, yh = r.hip_pivot[leg]
    dy = r.foot_dy[leg]
    a = -r.calf * math.sin(knee)             # fore-aft reach from the knee bend
    z = r.knee_z - r.calf * math.cos(knee)
    ch, sh = math.cos(hip), math.sin(hip)
    return np.array([xh + ch * a - sh * dy, yh + sh * a + ch * dy, z])


def ik(leg: str, forward: float, lift: float, knee_sign: float = 1.0,
       robot=ROBOT2) -> tuple[float, float]:
    """Inverse kinematics: joint angles that put the foot `forward` m ahead of and `lift` m
    above its neutral position. The sideways (y) position is left free. `knee_sign` picks
    which way the knee bends (raw joint sign; Gait converts its own convention).

    Height depends only on the knee:   cos(knee) = (calf - lift) / calf
    Fore-aft is then solved by the hip: x = a cos(hip) - dy sin(hip) = R cos(hip + beta)
    """
    rb = get_robot(robot)
    c = np.clip((rb.calf - lift) / rb.calf, -1.0, 1.0)
    knee = knee_sign * math.acos(c)
    a = -rb.calf * math.sin(knee)
    dy = rb.foot_dy[leg]
    x = rb.forward[0] * forward        # forward is along +-x
    r = math.hypot(a, dy)
    beta = math.atan2(dy, a)
    # Two solutions hip = +-acos(x/r) - beta; take the one closest to zero.
    base = math.acos(np.clip(x / r, -1.0, 1.0))
    cands = [base - beta, -base - beta]
    cands = [(h + math.pi) % (2 * math.pi) - math.pi for h in cands]
    hip = min(cands, key=abs)
    return hip, knee


def _fwd_sign(robot, leg, joint) -> float:
    """+1 if a positive joint angle moves the foot FORWARD, from FK."""
    r = get_robot(robot)
    d = fk(leg, 0.01, 0.0, r) - fk(leg, 0.0, 0.0, r) if joint == "hip" else \
        fk(leg, 0.0, 0.01, r) - fk(leg, 0.0, 0.0, r)
    return float(np.sign(d @ r.fwd))


HIP_FWD_BY_ROBOT = {n: {l: _fwd_sign(r, l, "hip") for l in LEGS} for n, r in ROBOTS.items()}
KNEE_FWD_BY_ROBOT = {n: {l: _fwd_sign(r, l, "knee") for l in LEGS} for n, r in ROBOTS.items()}
# robot2 alias: sign that makes a positive hip command move the foot FORWARD.
HIP_FWD = HIP_FWD_BY_ROBOT["robot2"]


# ---------------------------------------------------------------------------
# Gaits: each returns a function t -> {leg: (hip, knee)} in radians
# ---------------------------------------------------------------------------
PATTERNS = {
    # phase offsets (fraction of a cycle) per leg
    "crawl": {"LF": 0.80, "RB": 0.55, "RF": 0.30, "LB": 0.05},  # same as control/walk.py
    "trot": {"LF": 0.0, "RB": 0.0, "RF": 0.5, "LB": 0.5},
    "pace": {"LF": 0.0, "LB": 0.0, "RF": 0.5, "RB": 0.5},
    "bound": {"LF": 0.0, "RF": 0.0, "LB": 0.5, "RB": 0.5},
    "pronk": {"LF": 0.0, "RF": 0.0, "LB": 0.0, "RB": 0.0},
}


def _smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def _ramp(t: float, period: float) -> float:
    """Fade the motion in over the first cycle (as walk.py does)."""
    return min(1.0, t / max(period, 1e-6))


@dataclass
class Gait:
    kind: str = "sine"           # "sine" | "crawl_hw" | "ik"
    pattern: str = "trot"
    period: float = 0.6          # s per gait cycle
    stride: float = 20.0         # deg (joint gaits) or mm half-stride (ik)
    lift: float = 30.0           # deg knee (joint gaits) or mm foot lift (ik)
    duty: float = 0.5            # stance fraction (crawl_hw / ik)
    knee_sign: float = 1.0       # +1: knee bends the foot forward during swing
    direction: float = 1.0       # +1 forward, -1 backward
    turn: float = 0.0            # -1..1: shrink one side's stride to turn
    robot: str = "robot2"

    def label(self) -> str:
        unit = "mm" if self.kind == "ik" else "deg"
        return (f"{self.kind}/{self.pattern} T={self.period:.2f}s stride={self.stride:g}{unit} "
                f"lift={self.lift:g}{unit} duty={self.duty:.2f}")

    def __call__(self, t: float) -> dict[str, tuple[float, float]]:
        out = {}
        amp = _ramp(t, self.period)
        hip_fwd = HIP_FWD_BY_ROBOT[self.robot]
        knee_fwd = KNEE_FWD_BY_ROBOT[self.robot]
        for leg in LEGS:
            ks = self.knee_sign * knee_fwd[leg]   # raw knee sign for this robot
            phase = (t / self.period + PATTERNS[self.pattern][leg]) % 1.0
            side = 1.0 - self.turn if leg in ("LF", "LB") else 1.0 + self.turn
            if self.kind == "sine":
                # Pure sinusoid: hip sweeps sin(phi); knee lifts on the half-cycle where the
                # foot moves forward (cos(phi) > 0), i.e. the swing phase.
                phi = 2 * math.pi * phase
                hip = hip_fwd[leg] * math.radians(self.stride) * math.sin(phi)
                knee = ks * math.radians(self.lift) * max(0.0, math.cos(phi))
                out[leg] = (self.direction * side * amp * hip, amp * knee)
            elif self.kind == "crawl_hw":
                # Port of control/walk.py leg_trajectory(): smoothstep stance/swing.
                if phase < self.duty:
                    hn, kn = 1.0 - 2.0 * _smoothstep(phase / self.duty), 0.0
                else:
                    p = (phase - self.duty) / (1.0 - self.duty)
                    hn, kn = -1.0 + 2.0 * _smoothstep(p), math.sin(math.pi * p) ** 2
                hip = hip_fwd[leg] * math.radians(self.stride) * hn
                knee = ks * math.radians(self.lift) * kn
                out[leg] = (self.direction * side * amp * hip, amp * knee)
            elif self.kind == "ik":
                # Cartesian foot path: straight line on the ground during stance,
                # half-sine arc during swing; joints from inverse kinematics.
                s = self.stride / 1000.0 * side * amp
                h = self.lift / 1000.0 * amp
                if phase < self.duty:
                    p = phase / self.duty
                    fwd, up = s * (1 - 2 * p), 0.0
                else:
                    p = (phase - self.duty) / (1.0 - self.duty)
                    fwd, up = s * (-1 + 2 * _smoothstep(p)), h * math.sin(math.pi * p)
                out[leg] = ik(leg, self.direction * fwd, up, ks, self.robot)
            else:
                raise ValueError(self.kind)
        return out


# ---------------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------------
@dataclass
class Env:
    name: str = "flat"
    friction: float = 0.8
    slope_deg: float = 0.0               # uphill slope along the forward direction
    wind: tuple = (0.0, 0.0, 0.0)        # constant force on the body (N)
    obstacles: bool = False


def build_model(env: Env | None = None, robot=ROBOT2) -> mujoco.MjModel:
    env = env or Env()
    r = get_robot(robot)
    spec = mujoco.MjSpec.from_file(str(r.xml))
    for leg, (body, pos) in r.foot_site_add.items():   # sole markers the xml lacks
        site = spec.body(body).add_site()
        site.name, site.pos, site.size = r.foot_sites[leg], list(pos), [0.006, 0, 0]
        site.rgba = [1, 0, 0, 1]
    forward = r.fwd
    # MuJoCo uses the larger friction of the two touching geoms, so set floor and robot.
    for g in spec.geoms:
        g.friction = [env.friction, 0.02, 0.001]
    if env.slope_deg:
        # Tilt gravity instead of the floor: equivalent to walking up a slope.
        a = math.radians(env.slope_deg)
        # Uphill = gravity pulls backward (opposite FORWARD).
        g = -9.81 * math.sin(a) * forward
        spec.option.gravity = [g[0], g[1], -9.81 * math.cos(a)]
    if env.obstacles:
        rng = np.random.default_rng(0)
        floor_z = float(next(g for g in spec.geoms if g.name == "floor").pos[2])
        mid_y = float(np.mean([p[1] for p in r.hip_pivot.values()]))
        for i in range(25):
            b = spec.worldbody.add_geom()
            b.name = f"bump{i}"
            b.type = mujoco.mjtGeom.mjGEOM_BOX
            b.size = [0.01 + 0.02 * rng.random(), 0.15, 0.003 + 0.006 * rng.random()]
            d = 0.15 + 0.12 * i + 0.04 * rng.random()   # distance ahead of the model origin
            b.pos = [forward[0] * d, mid_y, floor_z + b.size[2]]
            b.rgba = [0.55, 0.4, 0.3, 1]
            b.conaffinity = 1  # default class has conaffinity=0 (robot self-collision off)
            b.friction = [env.friction, 0.02, 0.001]
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    return spec.compile()


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
@dataclass
class Log:
    t: list = field(default_factory=list)
    com: list = field(default_factory=list)      # robot center of mass (m)
    q: list = field(default_factory=list)        # joint angles (rad), actuator order
    qd: list = field(default_factory=list)       # joint speeds (rad/s)
    tau: list = field(default_factory=list)      # actuator torques (N m)
    q_cmd: list = field(default_factory=list)    # commanded angles (rad)
    up: list = field(default_factory=list)       # body z-axis . world z (1 = upright)
    feet: list = field(default_factory=list)     # foot heights (m)

    def arrays(self):
        return {k: np.asarray(v) for k, v in self.__dict__.items()}


def joint_order(m: mujoco.MjModel, robot=ROBOT2) -> list[tuple[str, str]]:
    """(leg, 'hip'|'knee') for each actuator, in actuator order."""
    by_name = {v: k for k, v in get_robot(robot).actuators.items()}
    return [by_name[m.actuator(i).name] for i in range(m.nu)]


def simulate(controller, duration: float, env: Env | None = None, settle: float = 0.5,
             log_hz: float = 100.0, frame_cb=None, frame_hz: float = 30.0,
             model: mujoco.MjModel | None = None,
             robot=ROBOT2) -> tuple[Log, mujoco.MjModel, mujoco.MjData]:
    """Run `controller(t) -> {leg: (hip, knee)}` for `duration` s after `settle` s standing."""
    env = env or Env()
    r = get_robot(robot)
    m = model or build_model(env, r)
    d = mujoco.MjData(m)
    order = joint_order(m, r)
    base = m.body("base").id
    feet = [m.site(r.foot_sites[l]).id for l in LEGS]
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    wind = np.array(env.wind, dtype=float)
    max_step = r.servo_max_speed * m.opt.timestep
    log = Log()
    dt = m.opt.timestep
    n_settle = int(settle / dt)
    n_total = n_settle + int(duration / dt)
    log_every = max(1, int(round(1 / (log_hz * dt))))
    frame_every = max(1, int(round(1 / (frame_hz * dt))))
    for k in range(n_total):
        t = (k - n_settle) * dt
        if t >= 0:
            tg = controller(t)
            cmd = np.array([tg[leg][0 if j == "hip" else 1] for leg, j in order])
            # Servo slew-rate limit: the setpoint can't move faster than the servo can turn.
            cmd = np.clip(cmd, lo, hi)
            d.ctrl[:] = d.ctrl + np.clip(cmd - d.ctrl, -max_step, max_step)
            d.xfrc_applied[base, :3] = wind
        else:
            d.ctrl[:] = 0.0
        mujoco.mj_step(m, d)
        if t >= 0 and k % log_every == 0:
            log.t.append(t)
            log.com.append(d.subtree_com[base].copy())
            log.q.append(d.qpos[7:].copy())
            log.qd.append(d.qvel[6:].copy())
            log.tau.append(d.actuator_force.copy())
            log.q_cmd.append(d.ctrl.copy())
            log.up.append(d.xmat[base].reshape(3, 3)[2, 2])
            log.feet.append(d.site_xpos[feet, 2].copy())
        if frame_cb is not None and t >= 0 and k % frame_every == 0:
            frame_cb(m, d, t)
    return log, m, d


def speed(log: Log, period: float, skip_cycles: int = 1, robot=ROBOT2) -> dict:
    """Average forward speed of the center of mass over whole gait cycles,
    skipping the first `skip_cycles` (the ramp-up)."""
    a = log.arrays()
    t, com = a["t"], a["com"]
    t0 = skip_cycles * period
    n_cycles = int((t[-1] - t0) / period)
    if n_cycles < 1:
        t0, n_cycles = 0.0, 0
        t1 = t[-1]
    else:
        t1 = t0 + n_cycles * period
    i0, i1 = np.searchsorted(t, t0), min(np.searchsorted(t, t1), len(t) - 1)
    disp = com[i1] - com[i0]
    dt = t[i1] - t[i0]
    forward = get_robot(robot).fwd
    fwd = float(disp @ forward)
    return {
        "speed": fwd / dt if dt > 0 else 0.0,     # m/s, forward
        "forward": fwd,                            # m
        "lateral": float(disp[1]),                 # m, along world y (sign is per robot frame)
        "time": float(dt),
        "cycles": n_cycles,
        "fell": bool(np.min(a["up"]) < 0.7),
        "max_tau": float(np.max(np.abs(a["tau"]))),
    }
