"""Run a gait from the simulation (sim/folio_sim.py) on robot2 or robot1.

The gait formulas are copied from folio_sim.Gait (pure Python: no MuJoCo or numpy needed on
the Pi) and produce sim joint angles; <robot>_config.json turns them into servo angles.
For robot1's best gait, robot1_walk.py is a shortcut.

    python3 sim_gait.py --slow 4                # fast sine crawl at 1/4 speed: try this first
    python3 sim_gait.py --slow 2
    python3 sim_gait.py                         # full speed: 0.25 s cycle, ~0.21 m/s in sim
    python3 sim_gait.py --gait trot --seconds 8
    python3 sim_gait.py --dry-run               # no hardware: check targets and timing
    python3 sim_gait.py --robot robot1          # robot1: its best gait (sine bound)
    python3 sim_gait.py --log                   # also record actual servo angles -> logs/*.csv
    python3 analyze_walk_log.py logs/<file>.csv # analyse a log again later

Needs robot_config.py and <robot>_config.json in the same folder.
Ctrl+C at any time returns the legs to neutral.
"""
import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

from robot_config import load

try:
    from pylx16a.lx16a import LX16A
except ImportError:          # only --dry-run works without the library
    LX16A = None

LEGS = ["LF", "LB", "RB", "RF"]
# Sign that makes a positive sim joint angle move the foot FORWARD
# (folio_sim.HIP_FWD_BY_ROBOT / KNEE_FWD_BY_ROBOT).
HIP_FWD = {"LF": -1.0, "LB": -1.0, "RB": 1.0, "RF": 1.0}            # both robots
KNEE_FWD = {"robot2": {l: 1.0 for l in LEGS}, "robot1": {l: -1.0 for l in LEGS}}
PATTERNS = {   # phase offset of each leg, fraction of a cycle (folio_sim.PATTERNS)
    "crawl": {"LF": 0.80, "RB": 0.55, "RF": 0.30, "LB": 0.05},
    "trot": {"LF": 0.0, "RB": 0.0, "RF": 0.5, "LB": 0.5},
    "pace": {"LF": 0.0, "LB": 0.0, "RF": 0.5, "RB": 0.5},
    "bound": {"LF": 0.0, "RF": 0.0, "LB": 0.5, "RB": 0.5},
}
# name: (kind, pattern, period s, stride deg, lift deg, duty, knee_sign)
# -- sim/walk_viewer.py PRESETS. knee_sign +1: the knee swings the foot forward when it lifts.
PRESETS = {
    # robot1, fastest in ideal sim conditions (0.37 m/s) but a narrow sweet spot: about
    # 0.17 m/s on average with slower servos / slippery feet / short back calves, can flip back.
    "r1_bound": ("sine", "bound", 0.25, 15, 25, 0.5, 1),
    # robot1, fastest under real-like conditions: 0.32 m/s mean over 72 conditions; fell in 4,
    # all with grippy feet (friction 0.8) + centre of mass 15 mm forward.
    "r1_trot": ("sine", "trot", 0.25, 20, 25, 0.5, -1),
    # r1_trot slowed to the measured servo speeds: tested on the real robot1, walks straight on wood.
    "r1_trot_cal": ("sine", "trot", 0.5, 25, 25, 0.5, -1),
    "sine_crawl": ("sine", "crawl", 0.25, 20, 35, 0.5, 1),   # robot2: fastest robust gait
    "trot": ("sine", "trot", 0.25, 20, 35, 0.5, 1),
    "pace": ("sine", "pace", 0.4, 20, 45, 0.5, 1),
    "bound": ("sine", "bound", 0.3, 10, 45, 0.5, 1),
    "crawl": ("crawl_hw", "crawl", 1.5, 20, 45, 0.8, 1),
}
DEFAULT_GAIT = {"robot2": "sine_crawl", "robot1": "r1_bound"}
SERVO_MAX_SPEED = math.degrees(math.radians(60) / 0.16)   # LX-16A no-load: 375 deg/s


def _smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


class Gait:
    """Same maths as folio_sim.Gait for kinds 'sine' and 'crawl_hw'.
    knee_sign +1 = the knee swings the foot forward during the swing, on either robot."""

    def __init__(self, kind, pattern, period, stride, lift, duty, knee_sign=1.0,
                 robot="robot2"):
        self.kind, self.pattern, self.period = kind, pattern, period
        self.stride, self.lift, self.duty, self.knee_sign = stride, lift, duty, knee_sign
        self.robot = robot

    def __call__(self, t):
        out = {}
        amp = min(1.0, t / self.period)       # fade in over the first cycle
        for leg in LEGS:
            ks = self.knee_sign * KNEE_FWD[self.robot][leg]
            phase = (t / self.period + PATTERNS[self.pattern][leg]) % 1.0
            if self.kind == "sine":
                phi = 2 * math.pi * phase
                hip = HIP_FWD[leg] * math.radians(self.stride) * math.sin(phi)
                knee = ks * math.radians(self.lift) * max(0.0, math.cos(phi))
            else:  # crawl_hw
                if phase < self.duty:
                    hn, kn = 1.0 - 2.0 * _smoothstep(phase / self.duty), 0.0
                else:
                    p = (phase - self.duty) / (1.0 - self.duty)
                    hn, kn = -1.0 + 2.0 * _smoothstep(p), math.sin(math.pi * p) ** 2
                hip = HIP_FWD[leg] * math.radians(self.stride) * hn
                knee = ks * math.radians(self.lift) * kn
            out[leg] = (amp * hip, amp * knee)
        return out


class FakeServo:
    """Dry-run stand-in. Follows commands at FAKE_SPEED deg/s, like a loaded servo that lags,
    so --dry-run --log produces a realistic log to test the analysis on."""
    FAKE_SPEED = 200.0          # deg/s (~0.3 s / 60 deg)

    def __init__(self, sid):
        self.sid = sid
        self.pos = self.target = 120.0
        self.t = time.monotonic()

    def _update(self):
        now = time.monotonic()
        step = self.FAKE_SPEED * (now - self.t)
        self.pos += max(-step, min(step, self.target - self.pos))
        self.t = now

    def get_physical_angle(self):
        self._update()
        return self.pos

    def is_torque_enabled(self, poll_hardware=False):
        return True

    def enable_torque(self):
        pass

    def move(self, angle, time=0):
        self._update()
        self.target = angle


def connect(cfg, dry_run):
    if dry_run:
        return {sid: FakeServo(sid) for sid in cfg.servos}
    if LX16A is None:
        raise SystemExit("pylx16a is not installed (or use --dry-run)")
    LX16A.initialize(cfg.port)
    servos = {sid: LX16A(sid) for sid in cfg.servos}
    for s in servos.values():
        if not s.is_torque_enabled(poll_hardware=True):
            s.enable_torque()       # servos power up with torque off; pylx16a won't move them
    return servos


def ease_to(servos, targets, seconds=1.5):
    for sid, deg in targets.items():
        servos[sid].move(deg, time=int(seconds * 1000))
    time.sleep(seconds + 0.3)


def check_envelope(cfg, gait):
    """Raise if any servo target over a whole cycle is outside 0-240 deg."""
    lo, hi = {}, {}
    for k in range(200):
        t = gait.period * (1 + k / 200)       # after the fade-in: full amplitude
        for sid, deg in cfg.pose_to_servos(gait(t)).items():
            lo[sid], hi[sid] = min(lo.get(sid, deg), deg), max(hi.get(sid, deg), deg)
    return lo, hi


def run(cfg, servos, gait, seconds, hz, log_rows=None):
    """Send gait targets at `hz`, slew-limited like the simulation. Returns timing stats.

    With `log_rows` (a list), each update also reads ONE servo's actual angle, taking the
    servos in turn, and appends a row: time, lateness, the servo read, its angle, how long the
    read took, and every servo's command at that moment.
    """
    dt = 1.0 / hz
    max_step = SERVO_MAX_SPEED * dt
    cmd = dict(cfg.neutral)
    ids = sorted(cfg.servos)
    late, worst = 0, 0.0
    start = time.monotonic()
    k = 0
    while True:
        t = k * dt
        if t >= seconds:
            break
        target = cfg.pose_to_servos(gait(t))
        for sid, deg in target.items():
            # Never ask a servo to move faster than it can (as folio_sim.simulate does).
            cmd[sid] += max(-max_step, min(max_step, deg - cmd[sid]))
            servos[sid].move(cmd[sid], time=int(dt * 1000))
        if log_rows is not None:
            sid = ids[k % len(ids)]
            t_read = time.monotonic()
            try:
                actual = servos[sid].get_physical_angle()
            except Exception:          # a missed reply must not stop the walk
                actual = None
            read_ms = (time.monotonic() - t_read) * 1000
            log_rows.append([round(time.monotonic() - start, 4), round(t, 4), sid,
                             None if actual is None else round(actual, 2), round(read_ms, 2),
                             round(max(0.0, time.monotonic() - start - (k + 1) * dt) * 1000, 1)]
                            + [round(cmd[i], 2) for i in ids])
        k += 1
        delay = start + k * dt - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            late += 1
            worst = max(worst, -delay)
    return k, late, worst


def save_log(path, rows, cfg, meta):
    """CSV with one row per update; the first line is '# {json metadata}'."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = sorted(cfg.servos)
    meta = {**meta, "neutral": {str(i): cfg.servos[i].neutral_deg for i in ids},
            "names": {str(i): cfg.servos[i].name for i in ids}}
    with open(path, "w", newline="") as f:
        f.write("# " + json.dumps(meta) + "\n")
        w = csv.writer(f)
        w.writerow(["time", "gait_t", "read_id", "actual_deg", "read_ms", "behind_ms"]
                   + [f"cmd_{i}" for i in ids])
        w.writerows(rows)
    print(f"Log saved: {path} ({len(rows)} updates)")


def main(argv=None, description="Run a sim gait on robot2 or robot1"):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--robot", choices=list(KNEE_FWD), default="robot2")
    p.add_argument("--gait", choices=PRESETS, help="preset (default: the robot's best gait)")
    p.add_argument("--slow", type=float, default=1.0,
                   help="stretch the cycle by this factor (4 = quarter speed)")
    p.add_argument("--stride", type=float, help="override hip amplitude, deg")
    p.add_argument("--lift", type=float, help="override knee lift, deg")
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--hz", type=float, default=50.0, help="command rate (default 50)")
    p.add_argument("--backward", action="store_true", help="walk backward")
    p.add_argument("--config", default=None, help="robot config JSON (default <robot>_config.json)")
    p.add_argument("--dry-run", action="store_true", help="no hardware")
    p.add_argument("--log", nargs="?", const="auto", metavar="CSV",
                   help="record actual servo angles (default file: logs/<robot>_<gait>_<time>.csv)")
    args = p.parse_args(argv)

    if not 1.0 <= args.slow <= 10:
        p.error("--slow must be between 1 and 10")
    if not 10 <= args.hz <= 100:
        p.error("--hz must be between 10 and 100")
    if not 0 < args.seconds <= 60:
        p.error("--seconds must be between 0 and 60")

    cfg = load(args.config) if args.config else load(args.robot)
    if cfg.robot and cfg.robot != args.robot:
        p.error(f"{args.config} is for {cfg.robot}, not {args.robot}")
    gait_name = args.gait or DEFAULT_GAIT[args.robot]
    log_rows = None
    kind, pattern, period, stride, lift, duty, knee_sign = PRESETS[gait_name]
    stride = args.stride if args.stride is not None else stride
    lift = args.lift if args.lift is not None else lift
    if not 0 <= stride <= 30 or not 0 <= lift <= 60:
        p.error("stride must be 0-30 deg and lift 0-60 deg")
    gait = Gait(kind, pattern, period * args.slow, stride * (-1 if args.backward else 1),
                lift, duty, knee_sign, robot=args.robot)

    lo, hi = check_envelope(cfg, gait)     # raises if any target is out of range
    print(f"\n=== {args.robot.upper()} SIM GAIT: {gait_name} ({kind}/{pattern}) ===")
    if args.dry_run:
        print("*** DRY RUN: no servo will move. ***")
    print(f"Cycle {gait.period:.2f} s ({1 / gait.period:.1f} steps/s), stride {stride:g} deg, "
          f"lift {lift:g} deg (knee {'forward' if knee_sign > 0 else 'backward'}), {args.seconds:g} s at {args.hz:g} Hz"
          f"{', BACKWARD' if args.backward else ''}")
    print("Servo range over one cycle:")
    for sid in sorted(lo):
        print(f"  {sid} {cfg.servos[sid].name:<17} {lo[sid]:6.1f} - {hi[sid]:6.1f} deg")
    if args.slow == 1.0 and not args.dry_run:
        print("\nFull speed. If this is the first try, run with --slow 4 first.")

    print("\nSupport the robot (feet just touching, or held up) for the first run.")
    if input("Connect and move to neutral? (y/n): ").strip().lower() != "y":
        return
    servos = connect(cfg, args.dry_run)
    try:
        ease_to(servos, cfg.neutral, 2.0)
        if input("Start the gait? (y/n): ").strip().lower() != "y":
            return
        log_rows = [] if args.log else None
        try:
            n, late, worst = run(cfg, servos, gait, args.seconds, args.hz, log_rows)
            print(f"\nDone: {n} updates, {late} late (worst {worst * 1000:.0f} ms behind).")
            if late > n * 0.1:
                print("Many updates were late: try a lower --hz.")
        finally:
            if log_rows:
                if args.log == "auto":
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    log_path = (Path(__file__).resolve().parent / "logs"
                                / f"{args.robot}_{gait_name}_{stamp}.csv")
                else:
                    log_path = Path(args.log)
                meta = {"robot": args.robot, "gait": gait_name, "kind": kind, "pattern": pattern,
                        "period": gait.period, "stride": stride, "lift": lift, "duty": duty,
                        "knee_sign": knee_sign,
                        "hz": args.hz, "slow": args.slow, "backward": args.backward,
                        "dry_run": args.dry_run,
                        "date": datetime.now().isoformat(timespec="seconds")}
                save_log(log_path, log_rows, cfg, meta)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        print("Returning to neutral...")
        ease_to(servos, cfg.neutral, 1.5)
    if log_rows:
        try:
            import analyze_walk_log
            print()
            analyze_walk_log.report(log_path)
        except ImportError:
            print("Copy analyze_walk_log.py here to get the summary.")


if __name__ == "__main__":
    main()
