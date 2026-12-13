"""Evaluate a PPO policy trained by train_ppo.py: speed, robustness, video, learning curve.

Usage (from sim/rl/):
    ../../.venv/bin/python eval_policy.py               # out/ppo -> results + video
    ../../.venv/bin/python eval_policy.py --name smoke --no-video
    ../../.venv/bin/mjpython eval_policy.py --view      # watch it live

Speed is measured exactly as for the hand-written gaits (folio_sim.speed): forward
center-of-mass speed over whole 1 s windows, skipping the first second.
"""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from folio_env import FolioEnv  # also puts sim/ on the import path
from folio_sim import Env, Gait, Log, simulate, speed

OUT = Path(__file__).resolve().parent / "out"


class _Trim(gym.ObservationWrapper):
    """Older policies saw fewer inputs; newer ones were appended at the end of the vector."""

    def __init__(self, env, n):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)

    def observation(self, obs):
        return obs[: self.observation_space.shape[0]]


def load(name: str, checkpoint: str | None = None):
    d = OUT / name
    model = PPO.load(d / (checkpoint or "model.zip"), device="cpu")
    n = model.observation_space.shape[0]
    vn_path = d / "vecnorm.pkl"
    if checkpoint:
        steps = checkpoint.split("_")[-2]
        vn_path = d / "checkpoints" / f"rl_model_vecnormalize_{steps}_steps.pkl"
    vn = VecNormalize.load(str(vn_path), DummyVecEnv([lambda: _Trim(FolioEnv(randomize=False), n)]))
    vn.training, vn.norm_reward = False, False
    return model, vn


def act(model, vn, obs):
    obs = obs[None, : model.observation_space.shape[0]]
    return model.predict(vn.normalize_obs(obs), deterministic=True)[0][0]


def rollout(model, vn, env: Env, duration: float = 10.0, frame_cb=None, frame_hz=30.0,
            mass_scale: float = 1.0):
    """Run the deterministic policy; return a folio_sim.Log at 50 Hz and the env."""
    e = FolioEnv(randomize=False, env=env, episode_s=duration + 1)
    if mass_scale != 1.0:
        e.nom_mass *= mass_scale
        e.nom_inertia *= mass_scale
    obs, _ = e.reset()
    log = Log()
    base = e.base
    frame_every = max(1, round(1 / (frame_hz * e.dt)))
    for k in range(int(duration / e.dt)):
        obs, _, term, _, _ = e.step(act(model, vn, obs))
        d = e.data
        log.t.append(k * e.dt)
        log.com.append(d.subtree_com[base].copy())
        log.q.append(d.qpos[7:].copy())
        log.qd.append(d.qvel[6:].copy())
        log.tau.append(d.actuator_force.copy())
        log.q_cmd.append(d.ctrl.copy())
        log.up.append(d.xmat[base].reshape(3, 3)[2, 2])
        if frame_cb is not None and k % frame_every == 0:
            frame_cb(e)
        if term:
            break
    return log, e


def gait_period(log: Log) -> float:
    """Dominant period of the hip motion (s), from its spectrum."""
    q = np.asarray(log.q)[:, 0]
    q = q[len(q) // 5:] - q[len(q) // 5:].mean()
    f = np.fft.rfftfreq(len(q), 0.02)
    p = np.abs(np.fft.rfft(q))
    p[f < 0.5] = 0
    return float(1 / f[np.argmax(p)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="ppo")
    p.add_argument("--checkpoint", help="e.g. rl_model_5000000_steps.zip")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--view", action="store_true", help="live viewer (run with mjpython)")
    args = p.parse_args()
    model, vn = load(args.name, args.checkpoint)
    out = OUT / args.name

    if args.view:
        import time
        import mujoco.viewer
        e = FolioEnv(randomize=False, episode_s=1e9)
        obs, _ = e.reset()
        with mujoco.viewer.launch_passive(e.model, e.data) as v:
            v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            v.cam.trackbodyid = e.base
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.8, -130, -20
            while v.is_running():
                t0 = time.time()
                obs, _, term, _, _ = e.step(act(model, vn, obs))
                if term:
                    obs, _ = e.reset()
                v.sync()
                time.sleep(max(0.0, e.dt - (time.time() - t0)))
        return

    results = {}
    # Nominal conditions, same as the README's results table.
    log, _ = rollout(model, vn, Env())
    s = speed(log, period=1.0)
    s["gait_period"] = gait_period(log)
    s["joint_range_deg"] = np.degrees(np.ptp(np.asarray(log.q), axis=0)).round(1).tolist()
    results["nominal"] = s
    print(f"nominal: {s['speed']:.3f} m/s, lateral {s['lateral']*100:+.1f} cm over "
          f"{s['time']:.0f} s, fell={s['fell']}, peak torque {s['max_tau']:.2f} N m, "
          f"gait period {s['gait_period']:.3f} s")

    # Same comparison for the best hand-tuned gait.
    g = Gait("sine", "crawl", 0.25, 20, 35, 0.5)
    hand = speed(simulate(g, 10.0)[0], g.period)
    results["sine_crawl_baseline"] = hand
    print(f"hand-tuned sine crawl: {hand['speed']:.3f} m/s")

    # Robustness: conditions the policy did or did not see in training.
    tests = {
        "friction 0.3": (Env(friction=0.3), 1.0),
        "friction 0.5": (Env(friction=0.5), 1.0),
        "friction 1.0": (Env(friction=1.0), 1.0),
        "uphill 5 deg": (Env(slope_deg=5), 1.0),
        "uphill 10 deg": (Env(slope_deg=10), 1.0),
        "side wind 3 N": (Env(wind=(0, 3, 0)), 1.0),
        "mass +30%": (Env(), 1.3),
        "mass -20%": (Env(), 0.8),
        "bumps": (Env(obstacles=True), 1.0),
    }
    results["robustness"] = {}
    for label, (env, ms) in tests.items():
        r = speed(rollout(model, vn, env, mass_scale=ms)[0], period=1.0)
        hr = speed(simulate(g, 10.0, env=env)[0], g.period) if ms == 1.0 else None
        results["robustness"][label] = {"ppo": r, "sine_crawl": hr}
        hs = f"{hr['speed']:.3f}" if hr else "  -  "
        print(f"  {label:<14} ppo {r['speed']:.3f} m/s fell={r['fell']!s:<5}   sine crawl {hs}")

    (out / "results.json").write_text(json.dumps(results, indent=2))

    # Learning curve.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import csv
    rows = list(csv.DictReader(open(out / "progress.csv")))
    steps = np.array([float(r["steps"]) for r in rows]) / 1e6
    v = np.array([float(r["mean_speed"]) for r in rows])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(steps, v, lw=1, color="#2a6fdb", label="PPO (training, randomized physics)")
    ax.axhline(hand["speed"], color="#888", ls="--", lw=1, label="hand-tuned sine crawl")
    ax.axhline(s["speed"], color="#d9480f", ls=":", lw=1, label="PPO final (nominal)")
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("forward speed (m/s)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=150)

    if not args.no_video:
        import imageio.v2 as imageio
        frames = []
        log, e = rollout(model, vn, Env(), duration=8.0,
                         frame_cb=lambda e: frames.append(e.render()))
        e.close()
        imageio.mimsave(out / "ppo_walk.mp4", frames, fps=30, quality=8)
        print("video:", out / "ppo_walk.mp4")


if __name__ == "__main__":
    main()
