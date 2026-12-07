"""Is grasp success a function of block yaw relative to the jaw? And why do some approaches never converge?

    python diagnose_grip.py                       # red_block, 120 episodes
    python diagnose_grip.py --object cyan_mug --episodes 120

Prints:
  1. outcome counts
  2. success rate per bin of RELATIVE yaw (block yaw minus the direction from the arm base to the block,
     mod 90 degrees, so a cube looks the same every quarter turn)
  3. for every approach phase that timed out: remaining fingertip error and height error
"""
import argparse
import os

os.environ["VISION_BACKEND"] = "off"

import numpy as np

import grasp_env as ge
import planner_actuators as pa

BIN_DEG = 15


def run(env, seed):
    env.reset(seed=seed)
    data, arm = env.data, env.arm
    w, x, y, z = data.body(env.name).xquat
    yaw = np.degrees(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    d = data.body(env.name).xpos[:2] - arm["base_xy"]
    azimuth = np.degrees(np.arctan2(d[1], d[0]))
    rel = float((yaw - azimuth) % 90.0)

    state = ge.new_scripted_state()
    prev, phase_steps, approach = state["phase"], 0, {}
    steps, lift_start, max_lift, done, info = 0, None, 0.0, False, {}
    while not done:
        action = ge.scripted_action(env, state)
        phase_steps += 1
        if state["phase"] != prev:
            if prev in ("above", "down"):
                rest = pa.object_rest_z(env.name)
                goal_z = rest + (0.06 if prev == "above" else ge.SCRIPT_DEPTH)
                obj = data.body(env.name).xpos
                tip = pa.fingertip(data, arm)
                goal = np.array([obj[0], obj[1], goal_z])
                limit = 110 if prev == "above" else 50
                approach[prev] = {"err": float(np.linalg.norm(tip - goal)), "dz": float(tip[2] - goal_z),
                                  "timed_out": phase_steps > limit}
            prev, phase_steps = state["phase"], 0
        _, _, terminated, truncated, info = env.step(action)
        steps += 1
        if lift_start is None and state["phase"] == "lift":
            lift_start = steps
        max_lift = max(max_lift, info["lift"])
        done = terminated or truncated
    return {"seed": seed, "ok": bool(info["is_success"]), "rel": rel, "max_lift": max_lift,
            "lift_start": lift_start, "approach": approach, "final_lift": info["lift"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="red_block")
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()

    env = ge.GraspEnv(task="grasp", objects=[args.object], randomize=True, residual=False)
    results = [run(env, args.seed + i) for i in range(args.episodes)]
    n_ok = sum(r["ok"] for r in results)
    print(f"\n{args.object}: {n_ok}/{len(results)} = {n_ok / len(results):.0%} success")

    print(f"\nSuccess by relative yaw (block yaw - arm-to-block direction, mod 90 deg):")
    print(f"  {'bin (deg)':>10} {'n':>4} {'success':>9}")
    for lo in range(0, 90, BIN_DEG):
        sel = [r for r in results if lo <= r["rel"] < lo + BIN_DEG]
        if sel:
            k = sum(r["ok"] for r in sel)
            print(f"  {lo:>4}-{lo + BIN_DEG:<5} {len(sel):>4} {k / len(sel):>8.0%}  {'#' * int(20 * k / len(sel))}")

    print("\nApproach phases that timed out:")
    print(f"  {'seed':>5} {'phase':>6} {'rel yaw':>8} {'err(cm)':>8} {'tip above goal (cm)':>20} {'outcome':>8}")
    timeouts = 0
    for r in results:
        for phase, a in r["approach"].items():
            if a["timed_out"]:
                timeouts += 1
                print(f"  {r['seed']:>5} {phase:>6} {r['rel']:>8.0f} {a['err'] * 100:>8.1f} "
                      f"{a['dz'] * 100:>20.1f} {'ok' if r['ok'] else 'FAIL':>8}")
    if timeouts == 0:
        print("  none")
    else:
        ok_to = sum(1 for r in results if r["ok"] and any(a["timed_out"] for a in r["approach"].values()))
        print(f"\n  {timeouts} timed-out phases; {ok_to} of those episodes still succeeded")


if __name__ == "__main__":
    main()
