"""Analyse a walk log from sim_gait.py --log / robot1_walk.py --log.

    python3 analyze_walk_log.py logs/robot1_r1_bound_20261211_153000.csv
    python3 analyze_walk_log.py logs/*.csv        # several logs, one after another

Each update of the walk read one servo's actual angle (servos in turn), so every servo is
sampled at a different point of the gait each time. For each servo the script fits the gait's
fundamental wave  c + a cos(wt) + b sin(wt)  (w = 2 pi / gait period) to the actual readings and
to the commands, and compares them:

    reach   actual swing / commanded swing (100% = the servo followed fully)
    lag     how far the actual motion trails the command (ms)
    centre  actual centre - commanded centre (deg): a steady offset, e.g. from load or neutral

Pure Python (no numpy), so it also runs on the Pi. The first two gait cycles (fade-in) are
skipped.
"""
import csv
import json
import math
import sys
from pathlib import Path


def load(path):
    with open(path) as f:
        first = f.readline()
        meta = json.loads(first[1:]) if first.startswith("#") else {}
        rows = list(csv.DictReader(f))
    return meta, rows


def fit(ts, ys, w):
    """Least-squares fit of y = c + a cos(wt) + b sin(wt). Returns (centre, amplitude, phase)."""
    n = len(ts)
    if n < 4:
        return None
    cols = [[1.0] * n, [math.cos(w * t) for t in ts], [math.sin(w * t) for t in ts]]
    ata = [[sum(x * y for x, y in zip(ci, cj)) for cj in cols] for ci in cols]
    aty = [sum(x * y for x, y in zip(ci, ys)) for ci in cols]
    # Solve the 3x3 normal equations (Gaussian elimination).
    m = [row[:] + [v] for row, v in zip(ata, aty)]
    for i in range(3):
        piv = max(range(i, 3), key=lambda r: abs(m[r][i]))
        if abs(m[piv][i]) < 1e-12:
            return None
        m[i], m[piv] = m[piv], m[i]
        for r in range(3):
            if r != i:
                f = m[r][i] / m[i][i]
                m[r] = [x - f * y for x, y in zip(m[r], m[i])]
    c, a, b = (m[i][3] / m[i][i] for i in range(3))
    return c, math.hypot(a, b), math.atan2(b, a)


def percentile_span(ys, lo=0.05, hi=0.95):
    s = sorted(ys)
    if not s:
        return float("nan")
    return s[int(hi * (len(s) - 1))] - s[int(lo * (len(s) - 1))]


def analyse(path):
    meta, rows = load(path)
    period = float(meta.get("period", 0.25))
    w = 2 * math.pi / period
    skip = 2 * period
    ids = sorted(int(k[4:]) for k in rows[0] if k.startswith("cmd_"))
    names = meta.get("names", {})
    out = {"meta": meta, "servos": {}, "updates": len(rows)}
    behind = [float(r["behind_ms"]) for r in rows]
    reads = [float(r["read_ms"]) for r in rows]
    out["late"] = sum(b > 0 for b in behind)
    out["worst_behind_ms"] = max(behind) if behind else 0.0
    out["read_ms_mean"] = sum(reads) / len(reads) if reads else 0.0
    out["read_ms_max"] = max(reads) if reads else 0.0
    out["failed_reads"] = sum(r["actual_deg"] in ("", None) for r in rows)
    for sid in ids:
        # Commands: every row has every servo's command. Actual: only rows that read this servo.
        tc = [float(r["gait_t"]) for r in rows if float(r["gait_t"]) >= skip]
        yc = [float(r[f"cmd_{sid}"]) for r in rows if float(r["gait_t"]) >= skip]
        act = [(float(r["gait_t"]), float(r["actual_deg"])) for r in rows
               if int(r["read_id"]) == sid and r["actual_deg"] not in ("", None)
               and float(r["gait_t"]) >= skip]
        ta, ya = [t for t, _ in act], [y for _, y in act]
        fc, fa = fit(tc, yc, w), fit(ta, ya, w)
        res = {"name": names.get(str(sid), str(sid)), "samples": len(act),
               "cmd_span": percentile_span(yc), "act_span": percentile_span(ya)}
        if fc and fa and fc[1] > 0.5:
            dphi = (fa[2] - fc[2] + math.pi) % (2 * math.pi) - math.pi
            res.update(reach=fa[1] / fc[1], lag_ms=dphi / w * 1000, centre=fa[0] - fc[0],
                       cmd_amp=fc[1], act_amp=fa[1])
        out["servos"][sid] = res
    return out


def report(path):
    r = analyse(path)
    meta = r["meta"]
    print(f"=== {Path(path).name} ===")
    if meta:
        print(f"{meta.get('robot')} {meta.get('gait')}: cycle {meta.get('period')} s, stride "
              f"{meta.get('stride')} deg, lift {meta.get('lift')} deg, {meta.get('hz')} Hz"
              f"{'  (DRY RUN: fake servos)' if meta.get('dry_run') else ''}")
    print(f"Timing: {r['updates']} updates, {r['late']} late (worst {r['worst_behind_ms']:.0f} ms), "
          f"reads {r['read_ms_mean']:.1f} ms avg / {r['read_ms_max']:.1f} max, "
          f"{r['failed_reads']} failed")
    print(f"\n{'ID':>2}  {'Servo':<17} {'samples':>7}  {'cmd swing':>9}  {'actual':>7}  "
          f"{'reach':>6}  {'lag':>7}  {'centre':>7}")
    for sid, s in r["servos"].items():
        if "reach" not in s:
            print(f"{sid:>2}  {s['name']:<17} {s['samples']:>7}  (not enough motion or samples)")
            continue
        print(f"{sid:>2}  {s['name']:<17} {s['samples']:>7}  {s['cmd_span']:7.1f}°  "
              f"{s['act_span']:5.1f}°  {s['reach'] * 100:5.0f}%  {s['lag_ms']:5.0f}ms  "
              f"{s['centre']:+6.1f}°")

    hips = {sid: s for sid, s in r["servos"].items() if "reach" in s and "Hip" in s["name"]}
    if hips:
        left = [s["reach"] for s in hips.values() if s["name"].startswith("Left")]
        right = [s["reach"] for s in hips.values() if s["name"].startswith("Right")]
        mean_hip = sum(s["act_amp"] for s in hips.values()) / len(hips)
        print(f"\nHips swing about ±{mean_hip:.1f}° on average (commanded "
              f"±{sum(s['cmd_amp'] for s in hips.values()) / len(hips):.1f}°).")
        if left and right:
            l, rr = sum(left) / len(left), sum(right) / len(right)
            print(f"Left hips reach {l * 100:.0f}%, right hips {rr * 100:.0f}%"
                  + ("  <-- uneven: that side takes shorter steps" if abs(l - rr) > 0.1 else ""))
        print("(robot1 sim, bound: hips ±14.5° -> 0.34 m/s, ±10.6° -> 0.13 m/s, ±8° -> 0.08 m/s)")
    return r


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for i, path in enumerate(sys.argv[1:]):
        if i:
            print()
        report(path)
