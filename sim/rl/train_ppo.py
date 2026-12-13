"""Train a walking policy for Folio with PPO (stable-baselines3).

Usage (from sim/rl/):
    ../../.venv/bin/python train_ppo.py                 # 20M steps, ~1-2 h on an M2
    ../../.venv/bin/python train_ppo.py --steps 2e6 --name quick

Writes out/<name>/: model.zip, vecnorm.pkl, progress.csv, checkpoints/.
Then evaluate with eval_policy.py.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from folio_env import FolioEnv

OUT = Path(__file__).resolve().parent / "out"


class ProgressLog(BaseCallback):
    """Write mean forward speed and episode stats to progress.csv after each rollout."""

    def __init__(self, path: Path):
        super().__init__()
        self.path = path
        self.v, self.falls, self.ends = [], 0, 0
        self.t0 = time.time()

    def _on_training_start(self):
        self.f = open(self.path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["steps", "minutes", "mean_speed", "fall_rate", "ep_return", "ep_len"])

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            self.v.append(info["v_fwd"])
            if done:
                self.ends += 1
                self.falls += int(info["fell"])
        return True

    def _on_rollout_end(self):
        buf = self.model.ep_info_buffer
        ret = np.mean([e["r"] for e in buf]) if buf else np.nan
        length = np.mean([e["l"] for e in buf]) if buf else np.nan
        row = [self.num_timesteps, (time.time() - self.t0) / 60, np.mean(self.v),
               self.falls / max(1, self.ends), ret, length]
        self.w.writerow([f"{x:.4g}" if isinstance(x, float) else x for x in row])
        self.f.flush()
        print(f"{row[0]:>10,d} steps  {row[1]:5.1f} min  speed {row[2]:.3f} m/s  "
              f"falls {row[3]:.2f}  return {ret:7.1f}  len {length:5.0f}", flush=True)
        self.v, self.falls, self.ends = [], 0, 0

    def _on_training_end(self):
        self.f.close()


def make_env(rank: int, seed: int):
    def _init():
        return FolioEnv(randomize=True, seed=seed + rank)
    return _init


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=float, default=20e6)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--name", default="ppo")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    venv = SubprocVecEnv([make_env(i, args.seed * 100) for i in range(args.envs)])
    venv = VecMonitor(venv)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)

    model = PPO(
        "MlpPolicy", venv,
        n_steps=1024, batch_size=2048, n_epochs=5,
        learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
        clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=1.0,
        target_kl=0.03,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]),
                           activation_fn=torch.nn.ELU, log_std_init=-0.7),
        seed=args.seed, verbose=0, device="cpu",
    )
    callbacks = [
        ProgressLog(out / "progress.csv"),
        CheckpointCallback(save_freq=max(1, 1_000_000 // args.envs), save_path=str(out / "checkpoints"),
                           save_vecnormalize=True),
    ]
    try:
        model.learn(total_timesteps=int(args.steps), callback=callbacks)
    finally:
        model.save(out / "model.zip")
        venv.save(str(out / "vecnorm.pkl"))
        venv.close()
        print("saved", out)


if __name__ == "__main__":
    main()
