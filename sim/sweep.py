"""Grid-search gait parameters for the fastest stable forward walk.

Usage (from sim/):
    ../.venv/bin/python sweep.py                  # robot2 -> out/sweep_robot2.csv
    ../.venv/bin/python sweep.py --robot robot1   # robot1 -> out/sweep_robot1.csv

Prints the best stable gait per (kind, pattern). Runs on all CPU cores.
"""
import argparse
import csv
import itertools
import multiprocessing as mp
import time
from pathlib import Path

from folio_sim import ROBOTS, Env, Gait, build_model, simulate, speed

OUT = Path(__file__).resolve().parent / "out"


def grid(robot: str) -> list[Gait]:
    """Same grid for every robot. Hardware-safe envelope from control/walk.py
    (stride <= 20 deg, lift <= 45 deg) for the joint-space gaits."""
    g = []
    for pattern in ["trot", "pace", "bound", "crawl"]:
        for period, stride, lift, ks in itertools.product(
            [0.25, 0.3, 0.4, 0.5, 0.6, 0.8], [10, 15, 20], [15, 25, 35, 45], [1, -1]
        ):
            g.append(Gait("sine", pattern, period, stride, lift, 0.5, ks, robot=robot))
        for period, stride, lift, duty in itertools.product(
            [0.25, 0.3, 0.4, 0.5, 0.6, 0.8], [10, 15, 20, 25], [5, 10, 15, 20], [0.5, 0.6, 0.75]
        ):
            if pattern == "crawl" and duty < 0.75:
                continue  # a crawl needs 3 feet down (duty >= 0.75)
            g.append(Gait("ik", pattern, period, stride, lift, duty, 1, robot=robot))
    for period, stride, lift in itertools.product([1.5, 2.0, 2.5, 3.0], [8, 12, 16, 20],
                                                  [20, 30, 45]):
        g.append(Gait("crawl_hw", "crawl", period, stride, lift, 0.8, 1, robot=robot))
    return g


_model = None


def _init(robot, friction):
    global _model
    _model = build_model(Env(friction=friction), robot)


def _run(g: Gait) -> dict:
    log, _, _ = simulate(g, duration=max(6.0, 5 * g.period), model=_model, robot=g.robot)
    return {**g.__dict__, **speed(log, g.period, robot=g.robot)}


def stable(rows):
    """Upright and drifting sideways less than 10% of the forward distance."""
    return [r for r in rows if not r["fell"] and abs(r["lateral"]) < 0.1 * max(r["forward"], 1e-9)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--robot", choices=ROBOTS, default="robot2")
    p.add_argument("--friction", type=float, default=0.8)
    p.add_argument("--workers", type=int, default=mp.cpu_count())
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)

    gaits = grid(args.robot)
    print(f"{args.robot}: {len(gaits)} runs on {args.workers} workers "
          f"(friction {args.friction})", flush=True)
    rows, t0 = [], time.time()
    with mp.Pool(args.workers, initializer=_init, initargs=(args.robot, args.friction)) as pool:
        for i, row in enumerate(pool.imap(_run, gaits, chunksize=4)):
            rows.append(row)
            if i % 200 == 0:
                print(f"  {i}/{len(gaits)}  {time.time() - t0:.0f}s", flush=True)

    path = OUT / f"sweep_{args.robot}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    ok = stable(rows)
    print(f"\n{len(rows)} runs, {len(ok)} stable ({time.time() - t0:.0f}s) -> {path}")
    print("Best per gait (forward speed):")
    for key in sorted({(r["kind"], r["pattern"]) for r in rows}):
        cand = [r for r in ok if (r["kind"], r["pattern"]) == key]
        if not cand:
            continue
        b = max(cand, key=lambda r: r["speed"])
        print(f"  {key[0]:8s} {key[1]:6s} {b['speed']*100:6.2f} cm/s  T={b['period']} "
              f"stride={b['stride']} lift={b['lift']} duty={b['duty']} knee={b['knee_sign']:+g}  "
              f"lat={b['lateral']*100:.1f}cm tau={b['max_tau']:.2f}")


if __name__ == "__main__":
    main()
