# Reinforcement learning (PPO) — experimental

`folio_env.py` wraps the model as a Gymnasium environment: the policy sets 8 joint targets at
50 Hz (hip within ±45°, knee within ±75°), through the same slew and torque limits as
`folio_sim.simulate`. The reward is forward centre-of-mass speed, minus penalties for sideways drift,
heading error, tilt, jerky commands and power. An episode ends if the robot tips over or the
backbone touches the floor. Each episode randomizes friction (0.4-1.1), part masses (±20%) and a
push of up to 1 N.

```bash
.venv/bin/pip install -r sim/rl/requirements-rl.txt
cd sim/rl
../../.venv/bin/python train_ppo.py --steps 20e6   # ~2 h on an idle M2; out/ppo/
../../.venv/bin/python eval_policy.py              # speed, robustness, video, learning curve
../../.venv/bin/mjpython eval_policy.py --view     # watch the policy live
```

Result after 20M steps, measured with `speed()` (flat floor, friction 0.8):

| Condition | PPO | Sine crawl |
|---|---|---|
| Nominal | **0.722 m/s** (14 cm sideways drift in 8 s) | 0.213 m/s |
| Friction 0.3 | 0.651 | 0.206 |
| Uphill 10° | 0.422 | 0.094 |
| Side wind 3 N | 0.615 | 0.207 |
| Bumps | 0.130 | 0.033 |

The learned gait is a fast bound at about 5 Hz with all feet off the ground about half the time.
Joint speeds peak at 7-10 rad/s, slightly above the servo's no-load rating, so it depends on the
servos running at full speed. It also observes body velocity and heading, which the hardware
cannot measure yet. Treat it as an upper bound, not a gait ready for the real robot.
