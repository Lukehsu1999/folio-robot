"""Walk the robot with a gait file from gaits/. The gait file names its robot.

    python3 walk.py --list                              # gaits, and what each is for
    python3 walk.py robot1_trot_cal --seconds 10        # robot1's tested trot
    python3 walk.py robot1_trot_cal --seconds 10 --log  # also record servo angles -> logs/
    python3 walk.py robot1_trot_cal --backward
    python3 walk.py robot1_trot_cal --slow 2            # cycle 2x longer: try a new gait like this
    python3 walk.py robot1_trot_cal --stride 30 --save robot1_trot_s30   # keep a variant
    python3 walk.py robot1_trot_cal --dry-run           # no hardware: check ranges and timing
    python3 analyze_walk_log.py logs/<file>.csv         # analyse a log again later

Needs gait.py, robot.py, robots/ and gaits/ (and analyze_walk_log.py for --log).
Ctrl+C at any time returns the legs to neutral.
"""
import argparse
import csv
import dataclasses
import json
import time
from datetime import datetime
from pathlib import Path

from gait import gait_path, list_gaits, load_gait, save_gait
from robot import connect, ease_to, load_robot

HERE = Path(__file__).resolve().parent
# Setpoint slew limit: never ask a servo to turn faster than this (as the simulation does).
SERVO_MAX_SPEED = 375.0      # deg/s, LX-16A no-load (0.16 s / 60 deg)
MAX_STRIDE, MAX_LIFT = 30.0, 60.0      # deg, safety caps for the joint gaits


def check_envelope(cfg, gait):
    """Servo range over one full cycle. Raises ValueError if any target is out of range."""
    lo, hi = {}, {}
    for k in range(200):
        t = gait.period * (1 + k / 200)       # after the fade-in: full amplitude
        for sid, deg in cfg.pose_to_servos(gait(t)).items():
            lo[sid], hi[sid] = min(lo.get(sid, deg), deg), max(hi.get(sid, deg), deg)
    return lo, hi


def run(cfg, servos, gait, seconds, hz, log_rows=None):
    """Send gait targets at `hz`, slew-limited like the simulation. Returns timing stats.

    With `log_rows` (a list), each update also reads ONE servo's actual angle, taking the
    servos in turn, and appends a row: time, gait time, the servo read, its angle, how long
    the read took, how far behind schedule, and every servo's command at that moment.
    """
    dt = 1.0 / hz
    max_step = SERVO_MAX_SPEED * dt
    cmd = dict(cfg.neutral)
    ids = cfg.ids
    late, worst = 0, 0.0
    start = time.monotonic()
    k = 0
    while k * dt < seconds:
        t = k * dt
        for sid, deg in cfg.pose_to_servos(gait(t)).items():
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
    ids = cfg.ids
    meta = {**meta, "neutral": {str(i): cfg.servos[i].neutral_deg for i in ids},
            "names": {str(i): cfg.name(i) for i in ids}}
    with open(path, "w", newline="") as f:
        f.write("# " + json.dumps(meta) + "\n")
        w = csv.writer(f)
        w.writerow(["time", "gait_t", "read_id", "actual_deg", "read_ms", "behind_ms"]
                   + [f"cmd_{i}" for i in ids])
        w.writerows(rows)
    print(f"Log saved: {path} ({len(rows)} updates)")


def print_list():
    for name in list_gaits():
        g, info = load_gait(name)
        first = info["notes"][0] if info["notes"] else ""
        print(f"{name:<20} {g.robot}  {g.label()}  knee {g.knee_sign:+g}\n{'':<20} {first}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Walk the robot with a gait file",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="Gaits: " + ", ".join(list_gaits()))
    p.add_argument("gait", nargs="?", help="gait name in gaits/ (e.g. robot1_trot_cal) or a .json path")
    p.add_argument("--list", action="store_true", help="list the gaits and exit")
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--slow", type=float, default=1.0,
                   help="stretch the cycle by this factor (2 = half speed)")
    p.add_argument("--stride", type=float, help="override hip amplitude, deg")
    p.add_argument("--lift", type=float, help="override knee lift, deg")
    p.add_argument("--backward", action="store_true", help="walk backward")
    p.add_argument("--hz", type=float, default=50.0, help="command rate (default 50)")
    p.add_argument("--dry-run", action="store_true", help="no hardware")
    p.add_argument("--log", nargs="?", const="auto", metavar="CSV",
                   help="record actual servo angles (default file: logs/<gait>_<time>.csv)")
    p.add_argument("--save", metavar="NAME",
                   help="save the gait with these overrides as gaits/NAME.json, then exit")
    args = p.parse_args(argv)

    if args.list:
        print_list()
        return
    if not args.gait:
        p.error("give a gait name (see --list)")
    if not 1.0 <= args.slow <= 10:
        p.error("--slow must be between 1 and 10")
    if not 10 <= args.hz <= 100:
        p.error("--hz must be between 10 and 100")
    if not 0 < args.seconds <= 60:
        p.error("--seconds must be between 0 and 60")

    base, info = load_gait(args.gait)
    if base.kind == "ik":
        p.error("'ik' gaits only run in the simulation")
    gait = dataclasses.replace(
        base, period=base.period * args.slow,
        stride=base.stride if args.stride is None else args.stride,
        lift=base.lift if args.lift is None else args.lift,
        direction=-base.direction if args.backward else base.direction)
    if not 0 <= gait.stride <= MAX_STRIDE or not 0 <= gait.lift <= MAX_LIFT:
        p.error(f"stride must be 0-{MAX_STRIDE:g} deg and lift 0-{MAX_LIFT:g} deg")
    cfg = load_robot(gait.robot)
    try:
        lo, hi = check_envelope(cfg, gait)
    except ValueError as e:
        p.error(f"this gait would drive a servo out of range: {e}")

    changes = [f"{k} {getattr(base, k):g} -> {getattr(gait, k):g}"
               for k in ("period", "stride", "lift", "direction")
               if getattr(base, k) != getattr(gait, k)]
    if args.save:
        dest = gait_path(args.save)
        if dest.exists():
            p.error(f"{dest} already exists: pick another name")
        notes = [f"From {info['name']}" + (f" with {', '.join(changes)}." if changes else "."),
                 *info["notes"]]
        print(f"Saved {save_gait(dest, gait, notes)}")
        return

    name = info["name"]
    print(f"\n=== {gait.robot.upper()}: {name} ({gait.kind}/{gait.pattern}) ===")
    for line in info["notes"]:
        print(f"  {line}")
    if args.dry_run:
        print("*** DRY RUN: no servo will move. ***")
    if changes:
        print(f"Changed from the file: {', '.join(changes)}")
    print(f"Cycle {gait.period:.2f} s ({1 / gait.period:.1f} steps/s), stride {gait.stride:g} deg, "
          f"lift {gait.lift:g} deg (knee {'forward' if gait.knee_sign > 0 else 'backward'}), "
          f"{args.seconds:g} s at {args.hz:g} Hz{', BACKWARD' if gait.direction < 0 else ''}")
    print("Servo range over one cycle:")
    for sid in sorted(lo):
        print(f"  {sid} {cfg.name(sid):<17} {lo[sid]:6.1f} - {hi[sid]:6.1f} deg")

    print("\nSupport the robot (feet just touching, or held up) for the first run.")
    if input("Connect and move to neutral? (y/n): ").strip().lower() != "y":
        return
    servos = connect(cfg, args.dry_run)
    log_rows, log_path = None, None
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
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                log_path = (HERE / "logs" / f"{name}_{stamp}.csv" if args.log == "auto"
                            else Path(args.log))
                meta = {"robot": gait.robot, "gait": name, **dataclasses.asdict(gait),
                        "hz": args.hz, "slow": args.slow, "dry_run": args.dry_run,
                        "date": datetime.now().isoformat(timespec="seconds")}
                save_log(log_path, log_rows, cfg, meta)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        print("Returning to neutral...")
        ease_to(servos, cfg.neutral, 1.5)
    if log_path:
        try:
            import analyze_walk_log
        except ImportError:
            print("Copy analyze_walk_log.py here to get the summary.")
        else:
            print()
            analyze_walk_log.report(log_path)


if __name__ == "__main__":
    main()
