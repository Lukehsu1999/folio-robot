"""Robust gait search: fast AND stable across conditions, not just the best single point.

Stage 1 runs the sweep.py grid in ideal conditions and drops gaits that fall or barely move.
Stage 2 runs every survivor under CONDITIONS (slippery feet, slower servos, shorter back calves,
centre of mass shifted, heavier body, all combined) and ranks gaits by their mean speed
over all conditions, counting a fall as 0 m/s.

Usage (from sim/):
    ../.venv/bin/python robust_sweep.py --robot robot1
    ../.venv/bin/python robust_sweep.py --robot all          # robot1 then robot2
    ../.venv/bin/python robust_sweep.py --robot robot2 --report-only   # re-read the CSVs

Writes out/robust_<robot>.csv (one row per gait x condition) and prints a summary.
"""
import argparse
import csv
import dataclasses
import math
import multiprocessing as mp
import time
from pathlib import Path

import mujoco
import numpy as np

from folio_sim import ROBOTS, Env, Gait, build_model, get_robot, simulate, speed
from sweep import grid

OUT = Path(__file__).resolve().parent / "out"
DURATION = 8.0
MIN_SPEED = 0.03          # m/s: stage-1 survivors must at least walk

# Changes relative to the ideal model. s60 = servo seconds per 60 deg; short = back calves
# shorter by this many mm; com = centre of mass shift along the robot's forward axis (m);
# mass = factor on total mass (added to the body).
CONDITIONS = {
    "nominal": {},
    "slippery (mu 0.3)": {"mu": 0.3},
    "servo 0.25 s/60": {"s60": 0.25},
    "servo 0.35 s/60": {"s60": 0.35},
    "back calves -5mm": {"short": 5, "mu": 0.5},
    "CoM +15mm fwd": {"com": 0.015},
    "CoM -15mm back": {"com": -0.015},
    "heavy +25%": {"mass": 1.25},
    "combined": {"mu": 0.3, "s60": 0.3, "short": 5, "com": -0.015},
}
BACK_CALVES = {"robot1": ("LB_calf", "RB_calf"), "robot2": ("LeftBackCalf", "RightBackCalf")}


def make_model(robot: str, cond: dict) -> mujoco.MjModel:
    r = get_robot(robot)
    mu = cond.get("mu", 0.8)
    if not cond.get("short"):
        m = build_model(Env(friction=mu), r)
    else:
        spec = mujoco.MjSpec.from_file(str(r.xml))
        for leg, (body, pos) in r.foot_site_add.items():
            st = spec.body(body).add_site()
            st.name, st.pos = r.foot_sites[leg], list(pos)
        for g in spec.geoms:
            g.friction = [mu, 0.02, 0.001]
        for name in BACK_CALVES[robot]:          # move the shank up = shorter calf
            for g in spec.body(name).geoms:
                g.pos = [g.pos[0], g.pos[1], g.pos[2] + cond["short"] / 1000]
        m = spec.compile()
    base = m.body("base").id
    total = float(m.body_subtreemass[base])
    if cond.get("mass", 1.0) != 1.0:
        # Add mass at the robot's overall CoM (in the base frame), so only the weight changes.
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        com_local = d.xmat[base].reshape(3, 3).T @ (d.subtree_com[base] - d.xpos[base])
        extra = total * (cond["mass"] - 1.0)
        mb = m.body_mass[base]
        m.body_ipos[base] = (mb * m.body_ipos[base] + extra * com_local) / (mb + extra)
        m.body_inertia[base] *= (mb + extra) / mb
        m.body_mass[base] = mb + extra
        total += extra
    if cond.get("com"):
        # Shift the base's own mass centre so the whole robot's CoM moves by `com`.
        shift = cond["com"] * total / m.body_mass[base]
        m.body_ipos[base] += np.array(r.forward) * shift
    mujoco.mj_setConst(m, mujoco.MjData(m))     # refresh derived constants (subtree masses)
    return m


_cache = {}


def _run(job):
    gi, robot, gait, cname = job
    cond = CONDITIONS[cname]
    key = (robot, cname)
    if key not in _cache:
        _cache[key] = make_model(robot, cond)
    r = get_robot(robot)
    if "s60" in cond:
        r = dataclasses.replace(r, servo_max_speed=math.radians(60) / cond["s60"])
    log, _, _ = simulate(gait, max(DURATION, 5 * gait.period), model=_cache[key], robot=r)
    s = speed(log, gait.period, robot=robot)
    pitch = np.degrees(np.arccos(np.clip(np.asarray(log.up), -1, 1))).max()
    return {"gait_id": gi, "condition": cname, **{k: v for k, v in gait.__dict__.items()},
            **s, "max_tilt_deg": float(pitch)}


def pool_map(jobs, workers, label):
    rows, t0 = [], time.time()
    with mp.Pool(workers) as pool:
        for i, row in enumerate(pool.imap_unordered(_run, jobs, chunksize=4)):
            rows.append(row)
            if i % 500 == 0:
                print(f"  {label}: {i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    return rows


def search(robot: str, workers: int):
    gaits = grid(robot)
    print(f"\n=== {robot}: stage 1, {len(gaits)} gaits, ideal conditions ===", flush=True)
    stage1 = pool_map([(i, robot, g, "nominal") for i, g in enumerate(gaits)], workers, "stage 1")
    keep = sorted(r["gait_id"] for r in stage1 if not r["fell"] and r["speed"] >= MIN_SPEED)
    print(f"  {len(keep)} gaits walk without falling (>= {MIN_SPEED} m/s)", flush=True)
    conds = [c for c in CONDITIONS if c != "nominal"]
    print(f"=== {robot}: stage 2, {len(keep)} gaits x {len(conds)} conditions ===", flush=True)
    stage2 = pool_map([(i, robot, gaits[i], c) for i in keep for c in conds], workers, "stage 2")
    rows = [r for r in stage1 if r["gait_id"] in set(keep)] + stage2
    path = OUT / f"robust_{robot}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  -> {path}")
    return path


# ---------------------------------------------------------------------------
def summarize(path: Path, top: int = 10):
    rows = list(csv.DictReader(open(path)))
    robot = rows[0]["robot"]
    for r in rows:
        r["speed"] = float(r["speed"])
        r["fell"] = r["fell"] == "True"
        r["drift"] = abs(float(r["lateral"])) / max(abs(float(r["forward"])), 1e-9)
        r["max_tau"] = float(r["max_tau"])
        r["max_tilt_deg"] = float(r["max_tilt_deg"])
    by = {}
    for r in rows:
        by.setdefault(int(r["gait_id"]), {})[r["condition"]] = r
    gaits = []
    for gid, cs in by.items():
        if len(cs) < len(CONDITIONS):
            continue
        sp = np.array([0.0 if c["fell"] else c["speed"] for c in cs.values()])
        ok = [c for c in cs.values() if not c["fell"]]
        g = cs["nominal"]
        gaits.append({
            "id": gid, "g": g, "per": cs,
            "label": (f"{g['kind']}/{g['pattern']} T={float(g['period']):g} stride={float(g['stride']):g} "
                      f"lift={float(g['lift']):g}" + (f" duty={float(g['duty']):g}" if g["kind"] != "sine" else "")
                      + f" knee={float(g['knee_sign']):+g}"),
            "ideal": cs["nominal"]["speed"], "mean": sp.mean(), "p25": np.percentile(sp, 25),
            "worst": sp.min(), "falls": sum(c["fell"] for c in cs.values()),
            "drift": np.median([c["drift"] for c in ok]) if ok else 9.0,
            "tau": max(c["max_tau"] for c in cs.values()),
            "tilt": max(c["max_tilt_deg"] for c in ok) if ok else 90.0,
        })
    r = get_robot(robot)
    limit = {"robot1": 3.43, "robot2": 1.67}[robot]
    robust = [g for g in gaits if g["falls"] == 0 and g["drift"] < 0.15]
    best_ideal = max(gaits, key=lambda g: g["ideal"])
    print(f"\n################ {robot} ################")
    print(f"{len(gaits)} gaits tested in {len(CONDITIONS)} conditions; {len(robust)} never fell "
          f"and drift < 15% (median).")
    print(f"Fastest in ideal conditions: {best_ideal['label']}  {best_ideal['ideal']:.3f} m/s "
          f"-> mean {best_ideal['mean']:.3f}, worst {best_ideal['worst']:.3f}, "
          f"falls {best_ideal['falls']}/{len(CONDITIONS)}")

    print(f"\nTop {top} robust gaits (never fell, ranked by mean speed over all conditions):")
    print(f"  {'gait':<52} {'ideal':>5} {'mean':>5} {'p25':>5} {'worst':>5} {'drift':>5} "
          f"{'tilt':>5} {'torque':>9}")
    for g in sorted(robust, key=lambda g: -g["mean"])[:top]:
        print(f"  {g['label']:<52} {g['ideal']:5.2f} {g['mean']:5.2f} {g['p25']:5.2f} "
              f"{g['worst']:5.2f} {g['drift'] * 100:4.0f}% {g['tilt']:4.0f}° "
              f"{g['tau']:4.2f}/{limit:.2f}")

    print("\nBest robust gait per family (never fell):")
    fams = sorted({(g["g"]["kind"], g["g"]["pattern"]) for g in gaits})
    for fam in fams:
        fg = [g for g in gaits if (g["g"]["kind"], g["g"]["pattern"]) == fam]
        rob = [g for g in fg if g["falls"] == 0 and g["drift"] < 0.15]
        frac = len([g for g in fg if g["falls"] == 0]) / len(fg)
        if rob:
            b = max(rob, key=lambda g: g["mean"])
            print(f"  {fam[0]:8s} {fam[1]:6s} never-fall {frac * 100:3.0f}% of {len(fg):3d} | "
                  f"best mean {b['mean']:.3f} (worst {b['worst']:.3f}): {b['label']}")
        else:
            print(f"  {fam[0]:8s} {fam[1]:6s} never-fall {frac * 100:3.0f}% of {len(fg):3d} | none robust")

    if robust:
        top_r = sorted(robust, key=lambda g: -g["mean"])[:top]
        print(f"\nCondition effects (mean over the top {len(top_r)} robust gaits, vs nominal):")
        nom = np.mean([g["per"]["nominal"]["speed"] for g in top_r])
        for c in CONDITIONS:
            v = np.mean([g["per"][c]["speed"] for g in top_r])
            print(f"  {c:<20} {v:6.3f} m/s  ({(v / nom - 1) * 100:+4.0f}%)")
    hip_span = abs(r.hip_pivot["LF"][0] - r.hip_pivot["LB"][0])
    m = build_model(robot=r)
    d = mujoco.MjData(m)
    for _ in range(250):
        mujoco.mj_step(m, d)
    com_h = d.subtree_com[m.body("base").id][2] - m.geom("floor").pos[2]
    best = max((g["mean"] for g in robust), default=0.0)
    print(f"\nSize: {m.body_subtreemass[1]:.2f} kg, hips {hip_span * 1000:.0f} mm apart fore-aft, "
          f"standing CoM {com_h * 1000:.0f} mm high -> best robust mean = "
          f"{best / com_h:.1f} CoM-heights/s, {best / hip_span:.1f} hip-spans/s")
    return gaits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--robot", choices=[*ROBOTS, "all"], default="all")
    p.add_argument("--workers", type=int, default=mp.cpu_count())
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    robots = list(ROBOTS) if args.robot == "all" else [args.robot]
    for robot in robots:
        path = OUT / f"robust_{robot}.csv"
        if not args.report_only:
            search(robot, args.workers)
        summarize(path)


if __name__ == "__main__":
    main()
