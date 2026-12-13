"""Gymnasium environment for training Folio to walk with reinforcement learning.

The robot, servo limits and speed measurement are the same as in folio_sim.py:
* Actions are 8 joint-angle targets (one per servo), scaled from [-1, 1].
* Targets pass through the LX-16A slew limit (6.5 rad/s) and the actuators' torque limit,
  exactly as `folio_sim.simulate` does for the hand-written gaits.
* The reward is mainly the forward (-x) speed of the robot's center of mass.

Observation (34 values, body frame unless noted):
    gravity direction (3), angular velocity (3), linear velocity (3),
    joint angles (8), joint speeds (8), previous action (8), body height (1),
    heading error sin/cos (2; on hardware this would come from integrating a gyro)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # sim/: folio_sim

import gymnasium as gym
import mujoco
import numpy as np

from folio_sim import FORWARD, SERVO_MAX_SPEED, Env, build_model

# Largest joint target the policy can ask for, relative to the CAD pose (rad).
HIP_RANGE = np.radians(45.0)
KNEE_RANGE = np.radians(75.0)


class FolioEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, control_hz: float = 50.0, episode_s: float = 10.0,
                 randomize: bool = True, env: Env | None = None,
                 render_mode: str | None = None, seed: int | None = None):
        env = env or Env()
        self.model = build_model(env)
        self.nom_wind = np.array(env.wind, dtype=float)
        self.wind = self.nom_wind.copy()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.frame_skip = int(round(1.0 / (control_hz * m.opt.timestep)))
        self.dt = self.frame_skip * m.opt.timestep
        self.max_steps = int(episode_s / self.dt)
        self.randomize = randomize
        self.render_mode = render_mode
        self._renderer = None

        self.base = m.body("base").id
        # Body parts that must never touch the floor (backbone and hip servos).
        self.base_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.base}
        self.floor = m.geom("floor").id
        names = [m.actuator(i).name for i in range(m.nu)]
        self.act_scale = np.array([HIP_RANGE if n.endswith("Hip") else KNEE_RANGE for n in names])
        self.lo, self.hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
        self.max_step = SERVO_MAX_SPEED * m.opt.timestep

        # Nominal physical parameters, to randomize around.
        self.nom_friction = m.geom_friction.copy()
        self.nom_mass = m.body_mass.copy()
        self.nom_inertia = m.body_inertia.copy()

        # Standing pose: let the robot settle for 0.5 s with all servos at 0, as simulate() does.
        mujoco.mj_resetData(m, self.data)
        for _ in range(int(0.5 / m.opt.timestep)):
            mujoco.mj_step(m, self.data)
        self.qpos0 = self.data.qpos.copy()
        self.stand_height = float(self.data.subtree_com[self.base][2])

        self.action_space = gym.spaces.Box(-1.0, 1.0, (m.nu,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (36,), np.float32)
        self.np_random_ = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    def _randomize(self):
        m, rng = self.model, self.np_random_
        m.geom_friction[:] = self.nom_friction
        m.body_mass[:] = self.nom_mass
        m.body_inertia[:] = self.nom_inertia
        self.wind = self.nom_wind.copy()
        if not self.randomize:
            return
        # A gentle random push (N) so the policy learns to hold its heading.
        self.wind[:2] += rng.uniform(-1.0, 1.0, 2)
        mu = rng.uniform(0.4, 1.1)
        m.geom_friction[:, 0] = mu
        # Masses are estimates from mesh volume: vary each part by +-20%.
        scale = rng.uniform(0.8, 1.2, m.nbody)
        scale[0] = 1.0
        m.body_mass[:] = self.nom_mass * scale
        m.body_inertia[:] = self.nom_inertia * scale[:, None]

    def _obs(self) -> np.ndarray:
        d = self.data
        R = d.xmat[self.base].reshape(3, 3)          # body -> world
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, self.base, vel, 1)
        height = d.subtree_com[self.base][2] - self.stand_height
        return np.concatenate([
            grav, vel[:3] * 0.25, vel[3:] * 2.0,
            d.qpos[7:], d.qvel[6:] * 0.05, self.prev_action, [height * 10.0],
            [np.sin(self._yaw()), np.cos(self._yaw())],
        ]).astype(np.float32)

    def _yaw(self) -> float:
        """Heading of the body relative to the start (0 = facing -x)."""
        R = self.data.xmat[self.base].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def _base_on_floor(self) -> bool:
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            pair = (c.geom1, c.geom2)
            if self.floor in pair and (pair[0] in self.base_geoms or pair[1] in self.base_geoms):
                return True
        return False

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options=None):
        if seed is not None:
            self.np_random_ = np.random.default_rng(seed)
        self._randomize()
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.qpos0
        if self.randomize:
            d.qpos[7:] += self.np_random_.normal(0, 0.05, m.nu)
        d.ctrl[:] = d.qpos[7:]
        mujoco.mj_forward(m, d)
        self.prev_action = np.zeros(m.nu)
        self.steps = 0
        return self._obs(), {}

    def step(self, action):
        m, d = self.model, self.data
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        target = np.clip(a * self.act_scale, self.lo, self.hi)
        com0 = d.subtree_com[self.base].copy()
        energy = 0.0
        for _ in range(self.frame_skip):
            d.ctrl[:] = d.ctrl + np.clip(target - d.ctrl, -self.max_step, self.max_step)
            d.xfrc_applied[self.base, :3] = self.wind
            mujoco.mj_step(m, d)
            energy += float(np.abs(d.actuator_force * d.qvel[6:]).sum()) * m.opt.timestep
        com1 = d.subtree_com[self.base].copy()
        v = (com1 - com0) / self.dt

        R = d.xmat[self.base].reshape(3, 3)
        up = R[2, 2]
        yaw_rate = d.qvel[5]
        v_fwd = float(v @ FORWARD)

        reward = (
            10.0 * v_fwd
            - 8.0 * abs(v[1])                      # sideways drift
            - 0.3 * yaw_rate ** 2                  # turning
            - 3.0 * self._yaw() ** 2               # pointing away from the course
            - 2.0 * (1.0 - up)                     # body tilt
            - 0.02 * np.sum((a - self.prev_action) ** 2)   # jerky commands
            - 0.5 * energy / self.dt * 0.01        # mechanical power (W) x 0.005
            + 0.2                                  # staying upright
        )
        self.prev_action = a
        self.steps += 1

        fell = up < 0.5 or self._base_on_floor()
        if fell:
            reward -= 10.0
        truncated = self.steps >= self.max_steps
        info = {"v_fwd": v_fwd, "fell": fell, "power": energy / self.dt}
        return self._obs(), float(reward), bool(fell), bool(truncated), info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 720, 1280)
        self._renderer.update_scene(self.data, camera="persp")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
