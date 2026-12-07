"""Step-by-step trace of the scripted approach, to see WHY the fingertip doesn't follow its target.

    python trace_approach.py                                  # default seeds: 6 bad ones + 2 good ones
    python trace_approach.py --seeds 1002 1035 --every 5 --steps 160

Each line shows (all in cm unless noted):
    tip-obj  : fingertip minus object position (x, y, z)
    tgt-tip  : commanded tip target minus actual tip  (how far the arm lags its command)
    lag      : largest |joint command - joint angle| in radians, and which joint
    LIMIT    : joints whose commanded angle sits at its limit (IK is saturated there)
Below it, any contact between an arm geom and something that is not the arm.
"""
import argparse
import os

os.environ["VISION_BACKEND"] = "off"

import mujoco
import numpy as np

import grasp_env as ge
import planner_actuators as pa

JOINTS = ["Rot", "Pitch", "Elbow", "WPitch", "WRoll"]


def contacts_with_arm(env):
    model, data = env.model, env.data
    arm_geoms = set(env.arm_geoms)
    pairs = set()
    for i in range(data.ncon):
        c = data.contact[i]
        a, b = int(c.geom1), int(c.geom2)
        if (a in arm_geoms) == (b in arm_geoms):
            continue                                   # both arm, or neither
        mine, other = (a, b) if a in arm_geoms else (b, a)

        def label(g):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
            if name:
                return name
            body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g]))
            return f"{body}#{g}"
        pairs.add(f"{label(mine)} <-> {label(other)}")
    return sorted(pairs)


def trace(env, seed, steps, every):
    env.reset(seed=seed)
    state = ge.new_scripted_state()
    arm, data = env.arm, env.data
    print(f"\n===== seed {seed} =====")
    for i in range(steps):
        action = ge.scripted_action(env, state)
        phase = state["phase"]
        env.step(action)
        if i % every != 0:
            continue
        tip = pa.fingertip(data, arm)
        obj = data.body(env.name).xpos
        rel = (tip - obj) * 100
        lead = (env.tip_target - tip) * 100
        cmd = data.ctrl[arm["act_ids"]]
        q = data.qpos[arm["qpos_adr"]]
        diff = np.abs(cmd - q)
        j = int(np.argmax(diff))
        at_limit = [JOINTS[k] for k in range(5)
                    if min(abs(cmd[k] - arm["q_lo"][k]), abs(cmd[k] - arm["q_hi"][k])) < 1e-3]
        print(f"  step {i:3d} {phase:>5s}  tip-obj ({rel[0]:5.1f},{rel[1]:5.1f},{rel[2]:5.1f})  "
              f"tgt-tip ({lead[0]:5.1f},{lead[1]:5.1f},{lead[2]:5.1f})  "
              f"lag {diff[j]:.3f} {JOINTS[j]:6s} LIMIT {','.join(at_limit) or '-'}")
        pairs = contacts_with_arm(env)
        if pairs:
            print("           contacts: " + "; ".join(pairs[:4]) + (" ..." if len(pairs) > 4 else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="red_block")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1002, 1008, 1035, 1112, 1000, 1003])
    ap.add_argument("--steps", type=int, default=130)
    ap.add_argument("--every", type=int, default=10)
    args = ap.parse_args()
    env = ge.GraspEnv(task="grasp", objects=[args.object], randomize=True, residual=False)
    for s in args.seeds:
        trace(env, s, args.steps, args.every)


if __name__ == "__main__":
    main()
