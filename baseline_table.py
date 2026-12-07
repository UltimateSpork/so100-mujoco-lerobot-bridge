"""Baseline table: how well does each grasp controller do on each catalog object?

Put this next to train_rl.py and run:

    python baseline_table.py                                   # scripted controller, all objects
    python baseline_table.py --model sac_resid_grasp           # + your residual policy
    python baseline_table.py --keyframe                        # + the IK keyframe grab the agent uses today
    python baseline_table.py --model sac_resid_grasp --keyframe --episodes 40 --csv baseline.csv
    python baseline_table.py --objects red_block cyan_mug      # subset

Every controller sees the SAME seeds per object (same object pose, yaw and physics randomisation),
so differences between columns are not luck of the draw. The keyframe grab uses its own spawn sampler,
so it is seeded the same way but not pose-identical.

Success rule (same as grasp_env): object held by the gripper sensors AND lifted > 4 cm at episode end.

Failure categories (cartesian runs):
    missed   the gripper never held the object at any step
    dropped  it was held at some point but the episode did not end in success
    fell     the object left the table (episode terminated)
"""
import argparse
import csv
import math
import os

os.environ["VISION_BACKEND"] = "off"        # must be set before main.py is imported

import numpy as np

import grasp_env as ge
import planner_actuators as pa


# ---------- helpers ----------

def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def classify(res):
    if res["success"]:
        return "ok"
    if res["fell"]:
        return "fell"
    return "dropped" if res["ever_held"] else "missed"


def fmt(results):
    if not results:
        return "-"
    n = len(results)
    k = sum(r["success"] for r in results)
    lo, hi = wilson(k, n)
    return f"{k}/{n} {k / n:4.0%} [{lo:.0%}-{hi:.0%}]"


# ---------- episode runners ----------

def run_scripted(env, seed):
    env.reset(seed=seed)
    state = ge.new_scripted_state()
    ever_held, max_lift, done = False, 0.0, False
    info, terminated = {}, False
    while not done:
        _, _, terminated, truncated, info = env.step(ge.scripted_action(env, state))
        done = terminated or truncated
        ever_held = ever_held or info["held"]
        max_lift = max(max_lift, info["lift"])
    return {"success": info["is_success"], "ever_held": ever_held, "max_lift": max_lift,
            "fell": bool(terminated), "final_lift": info["lift"]}


def run_policy(env, model, seed):
    obs, _ = env.reset(seed=seed)
    ever_held, max_lift, done = False, 0.0, False
    info, terminated = {}, False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        ever_held = ever_held or info["held"]
        max_lift = max(max_lift, info["lift"])
    return {"success": info["is_success"], "ever_held": ever_held, "max_lift": max_lift,
            "fell": bool(terminated), "final_lift": info["lift"]}


def run_keyframe(sim, csg, name, seed):
    sim["rng"] = np.random.default_rng(seed)
    out = csg.run_trial(sim, name)
    if out is None:
        return None
    held, lift = out
    ok = bool(held and lift > ge.LIFT_NEEDED)
    return {"success": ok, "ever_held": held, "max_lift": lift, "fell": lift < -0.03,
            "final_lift": lift}


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", nargs="+", default=list(pa.OBJECT_SPECS))
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--model", default=None, help="residual SAC model (path without .zip)")
    ap.add_argument("--keyframe", action="store_true", help="also run the IK keyframe grab")
    ap.add_argument("--no-randomize", action="store_true", help="turn off physics randomisation")
    ap.add_argument("--csv", default=None, help="write per-episode results here")
    args = ap.parse_args()

    policy = None
    if args.model:
        from stable_baselines3 import SAC
        policy = SAC.load(args.model, device="cpu")

    kf_sim, csg = None, None
    if args.keyframe:
        import io
        from contextlib import redirect_stdout
        import main as m
        import check_scripted_grab as csg
        with redirect_stdout(io.StringIO()):
            _, _, kf_sim = m.make_simulation()

    columns = ["scripted"] + (["residual"] if policy else []) + (["keyframe"] if args.keyframe else [])
    rows, table = [], {}

    for name in args.objects:
        print(f"\n=== {name} ===", flush=True)
        results = {c: [] for c in columns}
        seeds = [args.seed + i for i in range(args.episodes)]

        env = ge.GraspEnv(task="grasp", objects=[name], randomize=not args.no_randomize, residual=False)
        for s in seeds:
            results["scripted"].append(run_scripted(env, s))
        print(f"  scripted : {fmt(results['scripted'])}", flush=True)

        if policy:
            renv = ge.GraspEnv(task="grasp", objects=[name], randomize=not args.no_randomize, residual=True)
            for s in seeds:
                results["residual"].append(run_policy(renv, policy, s))
            print(f"  residual : {fmt(results['residual'])}", flush=True)

        if args.keyframe:
            for s in seeds:
                r = run_keyframe(kf_sim, csg, name, s)
                if r is not None:
                    results["keyframe"].append(r)
            print(f"  keyframe : {fmt(results['keyframe'])}", flush=True)

        table[name] = results
        for c in columns:
            for s, r in zip(seeds, results[c]):
                rows.append({"object": name, "controller": c, "seed": s, "success": int(r["success"]),
                             "failure": classify(r), "max_lift": round(r["max_lift"], 4),
                             "final_lift": round(r["final_lift"], 4)})

    # ---- summary table ----
    width = 24
    print("\n" + "=" * (18 + width * len(columns)))
    print(f"{'object':18s}" + "".join(f"{c:<{width}s}" for c in columns))
    print("-" * (18 + width * len(columns)))
    totals = {c: [] for c in columns}
    for name, res in table.items():
        print(f"{name:18s}" + "".join(f"{fmt(res[c]):<{width}s}" for c in columns))
        for c in columns:
            totals[c] += res[c]
    print("-" * (18 + width * len(columns)))
    print(f"{'ALL':18s}" + "".join(f"{fmt(totals[c]):<{width}s}" for c in columns))

    # ---- failure breakdown ----
    print("\nFailure breakdown (counts of missed / dropped / fell):")
    for c in columns:
        print(f"  {c}")
        for name, res in table.items():
            cats = [classify(r) for r in res[c]]
            if cats:
                print(f"    {name:18s} missed={cats.count('missed'):2d}  "
                      f"dropped={cats.count('dropped'):2d}  fell={cats.count('fell'):2d}")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nPer-episode results written to {args.csv}")


if __name__ == "__main__":
    main()
