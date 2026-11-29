"""Grid-search gait parameters for the fastest stable forward walk.

Usage:  ../.venv/bin/python sweep.py            -> writes out/sweep.csv, prints the best per gait
"""
import csv
import itertools
import time
from pathlib import Path

from folio_sim import Gait, simulate, speed

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

# Hardware-safe envelope (control/walk.py allows stride <= 20 deg, lift <= 45 deg).
GRID = []
for pattern in ["trot", "pace", "bound", "crawl"]:
    for period, stride, lift, ks in itertools.product(
        [0.25, 0.3, 0.4, 0.5, 0.6, 0.8], [10, 15, 20], [15, 25, 35, 45], [1, -1]
    ):
        GRID.append(Gait("sine", pattern, period, stride, lift, 0.5, ks))
    for period, stride, lift, duty in itertools.product(
        [0.25, 0.3, 0.4, 0.5, 0.6, 0.8], [10, 15, 20, 25], [5, 10, 15, 20], [0.5, 0.6, 0.75]
    ):
        if pattern == "crawl" and duty < 0.75:
            continue  # a crawl needs 3 feet down (duty >= 0.75)
        GRID.append(Gait("ik", pattern, period, stride, lift, duty, 1))
for period, stride, lift in itertools.product([1.5, 2.0, 2.5, 3.0], [8, 12, 16, 20], [20, 30, 45]):
    GRID.append(Gait("crawl_hw", "crawl", period, stride, lift, 0.8, 1))

rows = []
t0 = time.time()
for i, g in enumerate(GRID):
    log, _, _ = simulate(g, duration=max(6.0, 5 * g.period))
    s = speed(log, g.period)
    rows.append({**g.__dict__, **s})
    if i % 100 == 0:
        print(f"{i}/{len(GRID)}  {time.time() - t0:.0f}s", flush=True)

with open(OUT / "sweep.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# Stable = upright and drifting sideways less than 10% of the forward distance.
ok = [r for r in rows if not r["fell"] and abs(r["lateral"]) < 0.1 * max(r["forward"], 1e-9)]
print(f"\n{len(rows)} runs, {len(ok)} stable.  Best per gait (forward speed):")
for key in sorted({(r["kind"], r["pattern"]) for r in rows}):
    cand = [r for r in ok if (r["kind"], r["pattern"]) == key]
    if not cand:
        continue
    b = max(cand, key=lambda r: r["speed"])
    print(f"  {key[0]:8s} {key[1]:6s} {b['speed']*100:6.2f} cm/s  T={b['period']} stride={b['stride']} "
          f"lift={b['lift']} duty={b['duty']} knee={b['knee_sign']:+g}  lat={b['lateral']*100:.1f}cm "
          f"tau={b['max_tau']:.2f}")
