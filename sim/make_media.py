"""Render screenshots, gait videos, frame sequences and plots for the report.

Usage:  ../.venv/bin/python make_media.py          -> everything into out/
"""
import json
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from folio_sim import (FORWARD, LEGS, Env, Gait, build_model, fk, ik, joint_order,
                       simulate, speed)

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
W, H = 1280, 720

GAITS = {
    # name: (gait, seconds) -- parameters from sweep.py (damped servos)
    "hw_crawl": (Gait("crawl_hw", "crawl", 2.5, 16, 30, 0.8), 12.0),    # control/walk.py defaults
    "best_crawl": (Gait("crawl_hw", "crawl", 1.5, 20, 45, 0.8), 9.0),   # best walk.py-style crawl
    "sine_crawl": (Gait("sine", "crawl", 0.25, 20, 35, 0.5), 8.0),      # fastest robust gait
    "sine_trot": (Gait("sine", "trot", 0.25, 20, 35, 0.5), 8.0),
    "sine_bound": (Gait("sine", "bound", 0.3, 10, 45, 0.5), 8.0),
    "sine_pace": (Gait("sine", "pace", 0.4, 20, 45, 0.5), 8.0),
    "ik_trot": (Gait("ik", "trot", 0.3, 25, 20, 0.5), 8.0),
}


# ---------------------------------------------------------------------------
def screenshots():
    m = build_model()
    d = mujoco.MjData(m)
    for _ in range(500):
        mujoco.mj_step(m, d)
    r = mujoco.Renderer(m, 1080, 1920)
    for cam in ["persp", "side", "top"]:
        r.update_scene(d, camera=cam)
        imageio.imwrite(OUT / f"robot_{cam}.png", r.render())
    # Front view: free camera looking down +x (from the front).
    cam = mujoco.MjvCamera()
    cam.lookat[:] = d.subtree_com[1]
    cam.distance, cam.azimuth, cam.elevation = 0.6, 180, -10
    r.update_scene(d, camera=cam)
    imageio.imwrite(OUT / "robot_front.png", r.render())
    r.close()


def highlight_images():
    """One image per link and per joint, with that part highlighted (for the model slides)."""
    m = build_model()
    d = mujoco.MjData(m)
    for _ in range(500):
        mujoco.mj_step(m, d)
    r = mujoco.Renderer(m, 720, 1280)
    base_rgba = m.geom_rgba.copy()
    mat_rgba = m.mat_rgba.copy()
    dim = np.array([0.75, 0.75, 0.78, 0.25])
    cam = mujoco.MjvCamera()
    cam.lookat[:] = d.subtree_com[1]
    cam.distance, cam.azimuth, cam.elevation = 0.65, -130, -25
    hi = np.array([0.1, 0.45, 1.0, 1.0])

    base_matid = m.geom_matid.copy()
    robot = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0]

    def render(name, geoms, joint=None):
        # A geom's material color overrides geom_rgba, so detach robot materials first.
        for g in robot:
            m.geom_matid[g] = -1
            m.geom_rgba[g] = dim
        for g in geoms:
            m.geom_rgba[g] = hi
        # Look at the highlighted part from its own side of the robot so it isn't hidden.
        c = np.mean([d.geom_xpos[g] for g in geoms], axis=0) - d.subtree_com[1]
        cam.azimuth = -130 if np.hypot(c[0], c[1]) < 0.03 else np.degrees(np.arctan2(-c[1], -c[0]))
        r.update_scene(d, camera=cam)
        if joint is not None:
            # Draw the joint axis as a red arrow.
            j = m.joint(joint).id
            scn = r.scene
            p = d.xanchor[j]
            a = d.xaxis[j]
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW,
                                np.zeros(3), np.zeros(3), np.zeros(9),
                                np.array([1, 0.1, 0.1, 1], dtype=np.float32))
            mujoco.mjv_connector(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, 0.006,
                                 p - 0.06 * a, p + 0.06 * a)
            scn.ngeom += 1
        imageio.imwrite(OUT / f"hl_{name}.png", r.render())

    for b in range(1, m.nbody):
        render(f"link_{m.body(b).name}", [g for g in range(m.ngeom) if m.geom_bodyid[g] == b])
    for j in range(1, m.njnt):
        name = m.joint(j).name
        child = m.jnt_bodyid[j]
        render(f"joint_{name}", [g for g in range(m.ngeom) if m.geom_bodyid[g] == child], name)
    m.geom_rgba[:] = base_rgba
    m.mat_rgba[:] = mat_rgba
    m.geom_matid[:] = base_matid
    r.close()


# ---------------------------------------------------------------------------
def run_and_record(name, gait, seconds, env=None, camera="persp", strip_frames=6):
    m = build_model(env)
    r = mujoco.Renderer(m, H, W)
    # Frame sequence: evenly spaced over one gait cycle after the ramp-up (or 1 s for slow
    # gaits). Frames are streamed to the video file; only the strip frames are kept.
    t0 = max(2 * gait.period, 1.0)
    want = list(np.linspace(t0, t0 + max(gait.period, 1.0), strip_frames, endpoint=False))
    strip = []
    writer = imageio.get_writer(OUT / f"{name}.mp4", fps=30, quality=8, macro_block_size=8)

    def cb(m_, d_, t):
        r.update_scene(d_, camera=camera)
        img = r.render()
        writer.append_data(img)
        if want and t >= want[0] - 1e-9:
            want.pop(0)
            strip.append((t, img.copy()))

    log, m, d = simulate(gait, seconds, env=env, model=m, frame_cb=cb, frame_hz=30)
    writer.close()
    r.close()

    fig, axs = plt.subplots(1, len(strip), figsize=(3.2 * len(strip), 2.2))
    for ax, (t, img) in zip(axs, strip):
        ax.imshow(img[90:-90, 200:-200])
        ax.set_title(f"t = {t:.2f} s", fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_frames.png", dpi=130)
    plt.close(fig)

    s = speed(log, gait.period)
    plot_log(name, gait, log, m, s)
    return s


def plot_log(name, gait, log, m, s):
    a = log.arrays()
    t = a["t"]
    order = joint_order(m)
    names = [f"{leg} {j}" for leg, j in order]
    colors = plt.cm.tab10(np.arange(8))

    # Centroid trajectory and speed.
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    fwd = (a["com"] - a["com"][0]) @ FORWARD
    axs[0].plot(t, fwd * 100, color="#1f6feb", lw=2, label="forward")
    axs[0].plot(t, (a["com"][:, 1] - a["com"][0, 1]) * 100, color="#d97706", lw=1.5, label="lateral")
    axs[0].plot(t, (a["com"][:, 2] - a["com"][0, 2]) * 100, color="#6b7280", lw=1, label="height")
    axs[0].set(xlabel="time (s)", ylabel="centroid displacement (cm)",
               title=f"Centroid: {s['speed']*100:.1f} cm/s = {s['speed']:.3f} m/s")
    axs[0].legend()
    axs[0].grid(alpha=0.3)
    axs[1].plot(a["com"][:, 0] * 100 * -1, a["com"][:, 1] * 100, color="#1f6feb")
    axs[1].set(xlabel="forward position (cm)", ylabel="lateral position (cm)", title="Centroid path (top view)")
    axs[1].axis("equal")
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_centroid.png", dpi=130)
    plt.close(fig)

    # Motor angles / speeds / torques over two cycles (or 4 s for slow gaits).
    win = (t >= 2 * gait.period) & (t <= 2 * gait.period + max(2 * gait.period, 4.0 if gait.period > 1 else 1.2))
    fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for k in range(8):
        ls = "-" if "hip" in names[k] else "--"
        axs[0].plot(t[win], np.degrees(a["q"][win, k]), ls, color=colors[k], label=names[k])
        axs[1].plot(t[win], a["qd"][win, k], ls, color=colors[k])
        axs[2].plot(t[win], a["tau"][win, k], ls, color=colors[k])
    axs[0].set_ylabel("angle (deg)")
    axs[1].set_ylabel("speed (rad/s)")
    axs[2].set_ylabel("torque (N·m)")
    axs[2].axhline(1.67, color="r", lw=0.8, ls=":")
    axs[2].axhline(-1.67, color="r", lw=0.8, ls=":")
    axs[2].set_xlabel("time (s)")
    axs[0].legend(ncol=4, fontsize=9, loc="upper right")
    axs[0].set_title(f"Motor angle, speed and torque — {gait.label()}")
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_motors.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
def kinematics_figure():
    """FK workspace + IK-planned foot path for the IK trot."""
    g = GAITS["ik_trot"][0]
    leg = "LF"
    p0 = fk(leg, 0, 0)
    ts = np.linspace(2 * g.period, 3 * g.period, 200)
    target, reached, joints = [], [], []
    for t in ts:
        h, k = g(t)[leg]
        joints.append((h, k))
        p = fk(leg, h, k)
        reached.append(p)
    reached = np.array(reached)
    hs = np.radians(np.linspace(-40, 40, 41))
    ks = np.radians(np.linspace(-60, 60, 61))
    ws = np.array([fk(leg, h, k) for h in hs for k in ks])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    axs[0].scatter(-(ws[:, 0] - p0[0]) * 1000, (ws[:, 2] - p0[2]) * 1000, s=2, color="#cbd5e1",
                   label="FK workspace (hip ±40°, knee ±60°)")
    axs[0].plot(-(reached[:, 0] - p0[0]) * 1000, (reached[:, 2] - p0[2]) * 1000, color="#1f6feb", lw=2.5,
                label="IK-planned foot path")
    axs[0].set(xlabel="foot forward (mm)", ylabel="foot height (mm)", title="LF foot: FK workspace and IK path")
    axs[0].legend(fontsize=9)
    axs[0].axis("equal")
    axs[0].grid(alpha=0.3)
    j = np.degrees(np.array(joints))
    axs[1].plot((ts - ts[0]) / g.period, j[:, 0], label="hip (IK)", color="#1f6feb")
    axs[1].plot((ts - ts[0]) / g.period, j[:, 1], label="knee (IK)", color="#d97706")
    axs[1].set(xlabel="gait phase", ylabel="joint angle (deg)", title="Joint angles solved by IK")
    axs[1].legend()
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "kinematics.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
def jump(seconds=3.0):
    """Pronk/jump attempt: all knees crouch slowly, then snap straight together."""
    period = 1.0

    def ctrl(t):
        p = (t % period) / period
        k = np.radians(60) * (p / 0.8 if p < 0.8 else 0.0)  # slow crouch, then snap to 0
        return {leg: (0.0, k) for leg in LEGS}

    m = build_model()
    r = mujoco.Renderer(m, H, W)
    writer = imageio.get_writer(OUT / "jump.mp4", fps=30, quality=8, macro_block_size=8)
    log, m, d = simulate(ctrl, seconds, model=m, frame_hz=30,
                         frame_cb=lambda m_, d_, t: (r.update_scene(d_, camera="side"),
                                                     writer.append_data(r.render())))
    writer.close()
    r.close()
    a = log.arrays()
    feet = a["feet"]
    z = a["com"][:, 2] - a["com"][0, 2]
    return {"max_com_rise_mm": float(z.max() * 1000), "max_foot_clearance_mm": float((feet.min(1) - feet[:20].min()).max() * 1000)}


def main():
    results = {}
    print("screenshots")
    screenshots()
    highlight_images()
    kinematics_figure()
    for name, (g, sec) in GAITS.items():
        s = run_and_record(name, g, sec)
        results[name] = {"gait": g.label(), **s}
        print(f"{name:12s} {s['speed']:.3f} m/s  lateral {s['lateral']*100:.1f} cm")
    envs = {
        "env_obstacles": Env("obstacles", obstacles=True),
        "env_wind": Env("wind", wind=(0.0, 2.0, 0.0)),       # 2 N side wind
        "env_slope": Env("slope", slope_deg=8.0),             # 8 deg uphill
        "env_ice": Env("ice", friction=0.15),
    }
    g = GAITS["sine_crawl"][0]
    for name, env in envs.items():
        s = run_and_record(name, g, 8.0, env=env)
        results[name] = {"gait": g.label(), "env": env.__dict__, **s}
        print(f"{name:12s} {s['speed']:.3f} m/s  lateral {s['lateral']*100:.1f} cm  fell={s['fell']}")
    results["jump"] = jump()
    print("jump", results["jump"])
    (OUT / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
