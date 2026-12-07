"""Why does the scripted grasp fail? Splits failures into timeout / slipped / dropped and checks
which randomised physics parameters (or object pose) correlate with failing.

    python diagnose_failures.py                              # red_block, 60 episodes, randomised physics
    python diagnose_failures.py --no-randomize               # same poses, nominal physics
    python diagnose_failures.py --object cyan_mug --episodes 90
"""
import argparse
import os

os.environ["VISION_BACKEND"] = "off"

import numpy as np

import grasp_env as ge


def physics_factors(env):
    """How far this episode's randomised values are from nominal (1.0 = nominal)."""
    mdl, nom = env.model, env.nominal
    body = mdl.body(env.name)
    g0 = int(body.geomadr[0])
    jaw = env.arm["grip_act"]
    w, x, y, z = env.data.body(env.name).xquat
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    obj_xy = env.data.body(env.name).xpos[:2]
    return {
        "obj_friction": mdl.geom_friction[g0, 0] / nom["friction"][g0, 0],
        "obj_mass": mdl.body_mass[body.id] / nom["mass"][body.id],
        "grip_friction": mdl.geom_friction[env.arm_geoms, 0].mean() / nom["friction"][env.arm_geoms, 0].mean(),
        "arm_gain": (mdl.actuator_gainprm[env.act_idx, 0] / nom["gain"][env.act_idx, 0]).mean(),
        "jaw_gain": mdl.actuator_gainprm[jaw, 0] / nom["gain"][jaw, 0],
        "damping": mdl.dof_damping[env.dof_idx].mean() / nom["damping"][env.dof_idx].mean(),
        "yaw_mod90_deg": float(np.degrees(yaw) % 90.0),
        "reach_m": float(np.linalg.norm(obj_xy - env.arm["base_xy"])),
    }


def run(env, seed):
    env.reset(seed=seed)
    factors = physics_factors(env)
    state = ge.new_scripted_state()
    steps, lift_start = 0, None
    ever_held, max_lift, done, info = False, 0.0, False, {}
    while not done:
        _, _, terminated, truncated, info = env.step(ge.scripted_action(env, state))
        steps += 1
        if lift_start is None and state["phase"] == "lift":
            lift_start = steps
        done = terminated or truncated
        ever_held = ever_held or info["held"]
        max_lift = max(max_lift, info["lift"])
    arm, data = env.arm, env.data
    squeeze = float(data.qpos[arm["grip_qpos_adr"]] - data.ctrl[arm["grip_act"]])   # finger gap beyond command
    if info["is_success"]:
        kind = "ok"
    elif lift_start is None:
        kind = "timeout_before_lift"
    elif steps - lift_start < 15 and max_lift < ge.LIFT_NEEDED:
        kind = "timeout_during_lift"
    elif max_lift < 0.01:
        kind = "slipped_at_lift_start"
    elif max_lift >= ge.LIFT_NEEDED:
        kind = "dropped_mid_lift"
    else:
        kind = "partial_lift_then_lost"
    return {"seed": seed, "kind": kind, "steps": steps, "lift_start": lift_start,
            "max_lift": max_lift, "final_lift": info["lift"], "squeeze": squeeze,
            "final_phase": state["phase"], **factors}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="red_block")
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--no-randomize", action="store_true")
    args = ap.parse_args()

    env = ge.GraspEnv(task="grasp", objects=[args.object], randomize=not args.no_randomize, residual=False)
    results = [run(env, args.seed + i) for i in range(args.episodes)]

    print(f"\nObject: {args.object}   randomised physics: {not args.no_randomize}")
    print("\nFailures:")
    print(f"  {'seed':>5} {'kind':24s} {'steps':>5} {'lift@':>6} {'maxlift':>8} {'final':>7} {'squeeze':>8}")
    for r in results:
        if r["kind"] != "ok":
            ls = "-" if r["lift_start"] is None else str(r["lift_start"])
            print(f"  {r['seed']:>5} {r['kind']:24s} {r['steps']:>5} {ls:>6} "
                  f"{r['max_lift']:>8.3f} {r['final_lift']:>7.3f} {r['squeeze']:>8.4f}")

    kinds = {}
    for r in results:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print("\nOutcome counts:", kinds)

    ok = [r for r in results if r["kind"] == "ok"]
    bad = [r for r in results if r["kind"] != "ok"]
    if ok and bad:
        print("\nParameter means, successes vs failures (corr = correlation with failing):")
        fail = np.array([0.0 if r["kind"] == "ok" else 1.0 for r in results])
        keys = ["obj_friction", "obj_mass", "grip_friction", "arm_gain", "jaw_gain", "damping",
                "yaw_mod90_deg", "reach_m", "squeeze"]
        print(f"  {'param':15s} {'ok':>9} {'fail':>9} {'corr':>7}")
        for k in keys:
            vals = np.array([r[k] for r in results])
            corr = np.corrcoef(vals, fail)[0, 1] if vals.std() > 1e-9 else 0.0
            flag = "  <--" if abs(corr) > 0.3 else ""
            print(f"  {k:15s} {np.mean([r[k] for r in ok]):>9.3f} {np.mean([r[k] for r in bad]):>9.3f} "
                  f"{corr:>7.2f}{flag}")
        ls_ok = [r["lift_start"] for r in ok if r["lift_start"]]
        print(f"\n  lift starts at step: ok mean {np.mean(ls_ok):.0f}" +
              (f", failures mean {np.mean([r['lift_start'] for r in bad if r['lift_start']]):.0f}"
               if any(r["lift_start"] for r in bad) else ""), f"(episode limit {env.max_steps})")
    print("\nA correlation above ~0.3 in magnitude (marked <--) is worth acting on; with 60 episodes anything smaller is noise.")


if __name__ == "__main__":
    main()
