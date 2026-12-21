"""Sim-only test of a residual GraspEnv policy (40 observations, 5 actions).

    python test_grasp_policy.py
    python test_grasp_policy.py --script-only      # hand-written grasp, no policy corrections
"""
import argparse
import time

import grasp_env as ge          # must come before anything that imports main
import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import SAC

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="best_grasp_policy")
ap.add_argument("--x", type=float, default=0.075, help="cube x in sim world coordinates (m)")
ap.add_argument("--y", type=float, default=0.111, help="cube y in sim world coordinates (m)")
ap.add_argument("--yaw", type=float, default=0.0, help="degrees")
ap.add_argument("--script-only", action="store_true")
a = ap.parse_args()

env = ge.GraspEnv(task="grasp", residual=True, randomize=False, pregrasp_prob=0.0)
policy = SAC.load(a.model, device="cpu")
print(f"[Test] model expects obs {policy.observation_space.shape}, action {policy.action_space.shape}")
if policy.observation_space.shape != env.observation_space.shape or \
        policy.action_space.shape != env.action_space.shape:
    raise SystemExit("[Test] this model does not match the residual GraspEnv")

env.reset(seed=0)
ge.m.place_object(env.sim, env.name, np.array([a.x, a.y]), np.radians(a.yaw))
mujoco.mj_forward(env.model, env.data)
for _ in range(100):                                    # let the cube settle
    mujoco.mj_step(env.model, env.data)
obs = env._obs()

success, phase = False, None
with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
    viewer.cam.lookat[:] = [0.0, -0.02, 0.28]
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.0, 90, -30
    for step in range(env.max_steps):
        if a.script_only:
            action = np.zeros(5)
        else:
            action, _ = policy.predict(obs, deterministic=True)
        obs, _, fell, truncated, info = env.step(action)
        viewer.sync()
        time.sleep(env.dt)
        if env.script["phase"] != phase:
            phase = env.script["phase"]
            print(f"[Test] step {step}: {phase}, held={info['held']}, lift={info['lift'] * 100:.1f} cm")
        success = success or info["is_success"]
        if fell or truncated or not viewer.is_running():
            break
    print(f"[Test] end: held={info['held']}, lift={info['lift'] * 100:.1f} cm")
    print("[Test] PASS" if success and info["held"] else "[Test] FAIL")
    time.sleep(3)
