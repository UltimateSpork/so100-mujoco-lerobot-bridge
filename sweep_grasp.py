"""Compare scripted-grasp settings side by side without editing any file.

Each config is  depth:pitch:tol_down   (depth in m above the object's rest z, pitch in degrees, tol in m).

    python sweep_grasp.py                                    # the 2x2 that separates depth from pitch
    python sweep_grasp.py 0.005:-65:0.010 0.000:-65:0.010 -0.005:-65:0.010 --episodes 60
    python sweep_grasp.py 0.005:-70:0.010 0.005:-75:0.010 --object cyan_mug

Same seeds for every config, so differences are not luck of the draw. Settings are applied by overwriting the
module constants in grasp_env at runtime and restored when the script ends.
"""
import argparse
import os

os.environ["VISION_BACKEND"] = "off"

import numpy as np

import grasp_env as ge
import planner_actuators as pa

DEFAULTS = ["0.005:-65:0.010", "0.013:-65:0.008", "0.005:-75:0.010", "0.013:-75:0.008"]


def run(env, seed):
    env.reset(seed=seed)
    state = ge.new_scripted_state()
    prev, close_h = state["phase"], None
    ever_held, max_lift, done, info = False, 0.0, False, {}
    while not done:
        action = ge.scripted_action(env, state)
        if state["phase"] != prev:
            if state["phase"] == "close":
                tip = pa.fingertip(env.data, env.arm)
                close_h = float(tip[2] - env.data.body(env.name).xpos[2]) * 100
            prev = state["phase"]
        _, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        ever_held = ever_held or info["held"]
        max_lift = max(max_lift, info["lift"])
    return {"ok": bool(info["is_success"]), "held": ever_held, "max_lift": max_lift, "close_h": close_h}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*", default=DEFAULTS)
    ap.add_argument("--object", default="red_block")
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()

    saved = {k: getattr(ge, k, None) for k in ("SCRIPT_DEPTH", "GRASP_PITCH_DEG", "SCRIPT_TOL_DOWN", "SCRIPT_LIFT_SPEED")}
    env = ge.GraspEnv(task="grasp", objects=[args.object], randomize=True, residual=False)
    print(f"{args.object}, {args.episodes} episodes per config\n")
    print(f"{'depth(m)':>9} {'pitch':>6} {'tol':>6}   {'success':>12} {'ever held':>10} {'mean max lift':>14} {'tip height at close (cm)':>26}")
    try:
        for cfg in args.configs:
            parts = [float(v) for v in cfg.split(":")]
            depth, pitch, tol = parts[:3]
            ge.SCRIPT_DEPTH, ge.GRASP_PITCH_DEG, ge.SCRIPT_TOL_DOWN = depth, pitch, tol
            ge.SCRIPT_LIFT_SPEED = parts[3] if len(parts) > 3 else saved["SCRIPT_LIFT_SPEED"]
            res = [run(env, args.seed + i) for i in range(args.episodes)]
            k = sum(r["ok"] for r in res)
            heights = [r["close_h"] for r in res if r["close_h"] is not None]
            print(f"{depth:>9.3f} {pitch:>6.0f} {tol:>6.3f}   {k:>3d}/{len(res)} {k / len(res):>4.0%} "
                  f"{sum(r['held'] for r in res):>10d} {np.mean([r['max_lift'] for r in res]):>14.3f} "
                  f"{np.mean(heights):>14.2f} (sd {np.std(heights):.2f})", flush=True)
    finally:
        for k, v in saved.items():
            if v is not None:
                setattr(ge, k, v)


if __name__ == "__main__":
    main()
