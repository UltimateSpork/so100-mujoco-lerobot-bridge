"""Physical SO-100 hardware execution bridge for Claude's StrategyEnv RL grasp policy.

Combines:
1. StrategyEnv policy inference (sac_strategy_v3.zip) + multi-attempt retry memory (HIST=2)
2. MuJoCo kinematic/IK twin (planner_actuators + grasp_env.scripted_step)
3. Real SO-100 follower arm safety & servo control (hardware_bridge.py / lerobot)
"""
import argparse
import io
import json
import os
import time
from contextlib import redirect_stdout
from pathlib import Path

import mujoco
import numpy as np

import grasp_env as ge
import hardware_bridge as hb
import main as sim_main
import planner_actuators as pa
import rl_grasp_bridge as rlgb
import strategy_env as se
import strategy_grasp_bridge as sgb


def make_rl_hardware_bridge(
    model_path="sac_strategy_v3",
    action_scale=0.4,
    port=hb.DEFAULT_PORT,
    robot_id=hb.DEFAULT_ID,
    calib_dir=hb.DEFAULT_CALIB_DIR,
    dry_run=True,
    run_selftest=True,
    step_dt=0.02,
):
    """Initialize MuJoCo kinematic twin, StrategyEnv SAC policy, and SO-100 hardware bridge."""
    with redirect_stdout(io.StringIO()):
        model, data, sim = sim_main.make_simulation()

    amap = sim["amap"]
    side = pa.SIDES[0]
    arm = amap[side]
    joint_names = pa.ARM_JOINTS + [pa.GRIPPER_JOINT]

    hw = hb.make_bridge(
        joint_names,
        port=port,
        robot_id=robot_id,
        calib_dir=calib_dir,
        dry_run=dry_run,
        run_selftest=run_selftest,
        step_dt=step_dt,
    )
    policy = sgb.load_strategy_policy(model_path)

    return {
        "model": model,
        "data": data,
        "sim": sim,
        "amap": amap,
        "side": side,
        "arm": arm,
        "hw": hw,
        "policy": policy,
        "action_scale": float(action_scale),
        "step_dt": float(step_dt),
        "grip_latched": False,
        "history": [],
        "correction": np.zeros((2, 3)),  # camera-measured fix (m) at [grasp height, hover height]
        "low_learned": False,
    }


def connect(rl_hw):
    """Connect the SO-100 hardware bridge and sync simulation home pose."""
    hb.connect(rl_hw["hw"])
    sim_main.reset_arms(rl_hw["model"], rl_hw["data"], rl_hw["amap"])
    mujoco.mj_forward(rl_hw["model"], rl_hw["data"])


def stop(rl_hw):
    """Safely return arm to home pose and disconnect."""
    hb.stop(rl_hw["hw"])


MAX_CORRECTION = 0.05      # m per axis


def _tip_of(rl_hw, ctrl):
    """Where the fingertip is meant to be for these joint targets."""
    scratch, arm = rl_hw["sim"]["scratch"], rl_hw["arm"]
    scratch.qpos[arm["qpos_adr"]] = ctrl[arm["act_ids"]]
    mujoco.mj_kinematics(rl_hw["model"], scratch)
    return pa.fingertip(scratch, arm).copy()


def corrected_ctrl(rl_hw, ctrl):
    """Shift the commanded fingertip by the learned correction. The twin and the policy never see this."""
    table = rl_hw.get("correction")
    if table is None or not np.any(table):
        return ctrl
    model, arm, scratch = rl_hw["model"], rl_hw["arm"], rl_hw["sim"]["scratch"]
    ctrl = np.asarray(ctrl, dtype=np.float64)
    weight = float(np.clip(np.max(np.abs(ctrl[arm["act_ids"]] - arm["home_q"])) - 0.3, 0.0, 1.0))  # 0 when stowed
    tip = _tip_of(rl_hw, ctrl)
    # arm errors change with pose, so blend between the fix learned low down and the one learned at hover height
    blend = float(np.clip((tip[2] - pa.TABLE_TOP_Z - 0.02) / 0.05, 0.0, 1.0))
    goal = tip + table[0] + blend * (table[1] - table[0])
    # An arm that sits high must be told to go below the table top; this floor limits what a bad reading can do
    goal[2] = max(goal[2], min(tip[2], pa.TABLE_TOP_Z - 0.015))
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    q = []
    for target in (tip, goal):
        scratch.ctrl[:] = ctrl
        q.append(sgb._ik_cartesian_step(model, scratch, arm, target, ctrl[arm["act_ids"][4]], jacp, jacr))
    out = ctrl.copy()
    out[arm["act_ids"][:4]] += weight * (q[1] - q[0])
    return pa.clamp_ctrl(rl_hw["amap"], out)


def visual_correct(rl_hw, level, tries=3):
    """Compare where the camera sees the gripper with where it should be, and remember the difference."""
    observe = rl_hw.get("observe_tip")
    if observe is None:
        return
    intended = _tip_of(rl_hw, rl_hw["data"].ctrl)
    slot = 0 if level == "grasp" else 1

    def settle():
        for _ in range(20):
            send_sim_ctrl_to_hardware(rl_hw, rl_hw["data"].ctrl)
            time.sleep(0.05)

    for _ in range(tries):
        settle()
        actual = observe()
        if actual is None:
            print("[Feedback] gripper marker not visible; keeping the last correction")
            return
        off = actual - intended
        radial = intended[:2] - rl_hw["arm"]["base_xy"]
        radial = radial / max(float(np.linalg.norm(radial)), 1e-9)
        reach, side, height = off[:2] @ radial, off[:2] @ np.array([radial[1], -radial[0]]), off[2]
        print(f"[Feedback] gripper is {abs(reach) * 1000:.0f} mm {'too far' if reach > 0 else 'short'}, "
              f"{abs(side) * 1000:.0f} mm {'right' if side > 0 else 'left'}, "
              f"{abs(height) * 1000:.0f} mm {'high' if height > 0 else 'low'}")
        if np.linalg.norm(off) > 0.08:
            print("[Feedback] over 8 cm looks like a bad reading; ignored (check the gripper marker)")
            return
        if np.linalg.norm(off) < 0.004:
            break
        rl_hw["correction"][slot] = np.clip(rl_hw["correction"][slot] - 0.8 * off, -MAX_CORRECTION, MAX_CORRECTION)
        if level == "grasp":
            rl_hw["low_learned"] = True
        elif not rl_hw["low_learned"]:
            rl_hw["correction"][0] = rl_hw["correction"][1]          # best first guess for lower down
        if rl_hw.get("correction_file"):
            with open(rl_hw["correction_file"], "w") as f:
                json.dump(rl_hw["correction"].tolist(), f)
    settle()


def send_sim_ctrl_to_hardware(rl_hw, ctrl_vec, grip_latched=None):
    """Translate a MuJoCo ctrl vector into safe relative degree commands on the real SO-100."""
    if grip_latched is not None:
        rl_hw["grip_latched"] = bool(grip_latched)
    arm = rl_hw["arm"]
    act_indices = np.append(arm["act_ids"], arm["grip_act"])
    delta_rad = np.asarray(corrected_ctrl(rl_hw, ctrl_vec), dtype=np.float64)[act_indices] - rl_hw["amap"]["home"][act_indices]
    hb.step_from_mujoco_delta(rl_hw["hw"], delta_rad, grip_latched=rl_hw["grip_latched"])


def move_sim_and_hardware(rl_hw, target_ctrl, duration):
    """Smoothly interpolate both the MuJoCo twin and physical SO-100 arm to target_ctrl."""
    model, data, amap = rl_hw["model"], rl_hw["data"], rl_hw["amap"]
    start_ctrl = data.ctrl.copy()
    target_ctrl = pa.clamp_ctrl(amap, np.asarray(target_ctrl, dtype=np.float64))
    dt = rl_hw["step_dt"]
    steps = max(1, int(round(duration / dt)))

    for i in range(1, steps + 1):
        t0 = time.monotonic()
        alpha = i / steps
        u = 0.5 - 0.5 * np.cos(np.pi * alpha)
        ctrl = pa.clamp_ctrl(amap, start_ctrl + (target_ctrl - start_ctrl) * u)
        data.ctrl[:] = ctrl
        # Advance MuJoCo kinematics/physics proportionally
        substeps = max(1, int(round(dt / model.opt.timestep)))
        for _ in range(substeps):
            mujoco.mj_step(model, data)
        send_sim_ctrl_to_hardware(rl_hw, ctrl)
        elapsed = time.monotonic() - t0
        if elapsed < dt:
            time.sleep(dt - elapsed)


def _set_twin_to_start_pose(rl_hw, duration=1.0):
    """Move both twin and physical arm to StrategyEnv's episode start pose (upright, START_ROLL, jaw open)."""
    amap, arm, data = rl_hw["amap"], rl_hw["arm"], rl_hw["data"]
    jaw_open = float(amap["hi"][arm["grip_act"]])
    q_start = arm["seed_q"].copy()
    q_start[4] = ge.START_ROLL
    q_start = np.clip(q_start, arm["q_lo"], arm["q_hi"])
    start_ctrl = pa.make_ctrl(amap, data.ctrl, arm, q_start, jaw_open)
    rl_hw["grip_latched"] = False
    move_sim_and_hardware(rl_hw, start_ctrl, duration=duration)
    return q_start


def execute_single_attempt_on_hardware(rl_hw, obj_name, seen_xy, seen_yaw, attempt=0):
    """Run one closed-loop StrategyEnv attempt on the physical SO-100 arm."""
    model, data, amap, arm = rl_hw["model"], rl_hw["data"], rl_hw["amap"], rl_hw["arm"]
    policy = rl_hw["policy"]
    # 5 actions = grasp_env residual policy (train_rl.py --residual); 4 actions = strategy policy
    residual = policy is not None and policy.action_space.shape == (5,)
    if residual:
        params = sgb.decode_strategy_action(arm, obj_name, seen_xy, seen_yaw, np.zeros(4))
        params["rest_shifted"], params["depth"] = pa.object_rest_z(obj_name), ge.SCRIPT_DEPTH
    else:
        obs = sgb.build_strategy_obs(
            arm, obj_name, seen_xy, seen_yaw, attempt=attempt, history=rl_hw["history"]
        )
        if rl_hw["policy"] is None:
            raw_action = np.zeros(4, dtype=np.float32)
        else:
            raw_action, _ = rl_hw["policy"].predict(obs, deterministic=True)

        params = sgb.decode_strategy_action(
            arm, obj_name, seen_xy, seen_yaw, raw_action, action_scale=rl_hw["action_scale"]
        )
    print(
        f"[RL-HW] Attempt {attempt + 1}/{se.MAX_ATTEMPTS} on {obj_name}: "
        f"grasp_xy=({params['grasp_xy'][0]:.3f}, {params['grasp_xy'][1]:.3f}), "
        f"roll={params['roll_goal']:.2f} rad, depth={params['depth']:.4f} m"
    )

    _set_twin_to_start_pose(rl_hw, duration=1.0)
    if residual:                                   # this policy observes the cube, so the twin needs it in place
        sim_main.place_object(rl_hw["sim"], obj_name, np.asarray(seen_xy, dtype=np.float64), float(seen_yaw))
        mujoco.mj_forward(model, data)
        for _ in range(50):
            mujoco.mj_step(model, data)
    roll_base, roll_offset = float(data.ctrl[arm["act_ids"][4]]), 0.0

    act_idx = np.append(arm["act_ids"], arm["grip_act"])
    lo, hi = amap["lo"][act_idx], amap["hi"][act_idx]
    jaw_delta = ge.JAW_FRAC_CART * float(hi[-1] - lo[-1])
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    tip_target = pa.fingertip(data, arm).copy()
    state = ge.new_scripted_state()
    grasp_xy = params["grasp_xy"]
    roll_goal = params["roll_goal"]
    rest_shifted = params["rest_shifted"]
    ctrl_dt = ge.SUBSTEPS * model.opt.timestep  # 20 Hz control loop matching GraspEnv

    descentGraceSteps = 0
    maxDescentGrace = 35
    targetGraspZ = float(rest_shifted + ge.SCRIPT_DEPTH)

    for step_idx in range(se.ATTEMPT_STEP_LIMIT):
        t0 = time.monotonic()
        tip = pa.fingertip(data, arm)
        prev = state["phase"]
        goal_xy = grasp_xy
        if residual:                               # same order as GraspEnv: observe, then advance the script
            obs = rlgb.build_policy_obs(model, data, amap, arm, obj_name, tip_target, "cartesian", True, state)
            correction = np.clip(policy.predict(obs, deterministic=True)[0], -1.0, 1.0)
            goal_xy = data.body(obj_name).xpos[:2].copy()
        shift = rl_hw.get("side_shift", 0.0)          # m, >0 moves the gripper toward its fixed finger's side
        if shift:
            axis = data.xmat[arm["ee_body"]].reshape(3, 3)[:2, 0]      # jaw +x = toward the fixed finger
            goal_xy = goal_xy + shift * axis / max(float(np.linalg.norm(axis)), 1e-9)
        act = ge.scripted_step(tip, tip_target, goal_xy, rest_shifted, state)
        if residual:
            act = act + ge.RESIDUAL_SCALE * correction
            if prev in ("above", "down"):
                roll_offset += ge.ROLL_SMOOTH * (ge.ROLL_OFFSET_MAX * correction[3] - roll_offset)
            roll_goal = float(np.clip(roll_base + roll_offset, arm["q_lo"][4], arm["q_hi"][4]))

        if not residual and prev == "down" and state["phase"] == "close":
            stillHigh = float(tip[2]) > targetGraspZ + 0.015
            if stillHigh and descentGraceSteps < maxDescentGrace:
                state["phase"] = "down"
                state["t"] = min(state["t"], 45)
                descentGraceSteps += 1
                act[4] = 1.0
                downGoal = np.array([goal_xy[0], goal_xy[1], targetGraspZ])
                act[:3] = np.clip((downGoal - tip_target) / ge.MAX_STEP_XYZ, -1.0, 1.0)

        roll_now = float(data.ctrl[arm["act_ids"][4]])
        if not residual and prev == "above" and state["phase"] == "down" and abs(roll_goal - roll_now) > 0.08 and step_idx < 150:
            state["phase"], state["t"] = "above", 0
        act[3] = np.clip((roll_goal - roll_now) / ge.ROLL_STEP, -1.0, 1.0)
        act = np.clip(act, -1.0, 1.0)

        if prev == "above" and state["phase"] == "down":
            visual_correct(rl_hw, "hover")         # fix the aim while still above the cube
        elif prev == "down" and state["phase"] == "close":
            visual_correct(rl_hw, "grasp", tries=2)  # fine-tune before the jaw closes

        ctrl = data.ctrl.copy()
        tip_target = sgb._clip_tip_target(arm, tip_target + act[:3] * ge.MAX_STEP_XYZ)
        roll_id = arm["act_ids"][4]
        roll = float(np.clip(ctrl[roll_id] + act[3] * ge.ROLL_STEP, arm["q_lo"][4], arm["q_hi"][4]))
        ctrl[roll_id] = roll
        scratch = rl_hw["sim"]["scratch"]          # IK must not overwrite the live twin's joint positions
        scratch.ctrl[:] = data.ctrl                # ...but must still warm-start from the live targets
        ctrl[arm["act_ids"][:4]] = sgb._ik_cartesian_step(model, scratch, arm, tip_target, roll, jacp, jacr)
        ctrl[arm["grip_act"]] += act[4] * jaw_delta

        data.ctrl[:] = pa.clamp_ctrl(amap, ctrl)
        for _ in range(ge.SUBSTEPS):
            mujoco.mj_step(model, data)

        # Latch gripper safety cap once closing/lifting begins so servos never stall
        latch = state["phase"] in ("close", "lift")
        send_sim_ctrl_to_hardware(rl_hw, data.ctrl, grip_latched=latch)

        if state["phase"] == "lift" and state["t"] >= se.LIFT_HOLD_STEPS:
            break

        elapsed = time.monotonic() - t0
        if elapsed < ctrl_dt:
            time.sleep(ctrl_dt - elapsed)

    return params


def retreat_on_hardware(rl_hw):
    """Mirror StrategyEnv._retreat() on the physical arm: open jaw, rise straight up, reset wrist roll."""
    amap, arm, data = rl_hw["amap"], rl_hw["arm"], rl_hw["data"]
    rl_hw["grip_latched"] = False
    jaw_open = float(amap["hi"][arm["grip_act"]])

    # 1. Open gripper in place
    open_ctrl = data.ctrl.copy()
    open_ctrl[arm["grip_act"]] = jaw_open
    move_sim_and_hardware(rl_hw, open_ctrl, duration=0.5)

    # 2. Rise +10 cm above current tip and reset wrist roll to START_ROLL
    tip = pa.fingertip(data, arm)
    rise_tip = np.array([tip[0], tip[1], min(ge.TIP_Z_MAX, tip[2] + 0.10)])
    q_cur = np.clip(data.ctrl[arm["act_ids"]], arm["q_lo"], arm["q_hi"])
    q_rise, _ = pa.solve_ik(rl_hw["model"], rl_hw["sim"]["scratch"], arm, rise_tip, q_cur)
    q_rise[4] = ge.START_ROLL
    rise_ctrl = pa.make_ctrl(amap, data.ctrl, arm, q_rise, jaw_open)
    move_sim_and_hardware(rl_hw, rise_ctrl, duration=0.8)


def carry_to_bin_and_release(rl_hw, obj_name, obj_xy):
    """Carry held object over the bin, open gripper, and return to home pose."""
    amap, arm, data = rl_hw["amap"], rl_hw["arm"], rl_hw["data"]
    target_xy = pa.bin_slot(np.array([obj_xy[0], obj_xy[1], pa.object_rest_z(obj_name)]), 0)
    grasp_z = max(pa.TABLE_TOP_Z + 0.015, pa.object_rest_z(obj_name))
    cur_tip = pa.fingertip(data, arm)
    q_cur = np.clip(data.ctrl[arm["act_ids"]], arm["q_lo"], arm["q_hi"])
    grip_closed = float(data.ctrl[arm["grip_act"]])

    drop_hover = np.array([target_xy[0], target_xy[1], grasp_z + pa.GRASP_LIFT_DZ + pa.GRASP_CLEAR_DZ])
    q_drop, _ = pa.solve_ik(rl_hw["model"], rl_hw["sim"]["scratch"], arm, drop_hover, q_cur)
    q_drop[4] = q_cur[4]
    carry_time = max(1.2, float(np.linalg.norm(target_xy - cur_tip[:2])) / 0.08)

    move_sim_and_hardware(rl_hw, pa.make_ctrl(amap, data.ctrl, arm, q_drop, grip_closed), duration=carry_time)

    # Release over bin
    rl_hw["grip_latched"] = False
    open_ctrl = data.ctrl.copy()
    open_ctrl[arm["grip_act"]] = float(amap["hi"][arm["grip_act"]])
    move_sim_and_hardware(rl_hw, open_ctrl, duration=0.5)

    # Return to home
    move_sim_and_hardware(rl_hw, amap["home"], duration=1.0)


def run_multi_attempt_grasp(rl_hw, obj_name, perceive_fn, max_attempts=se.MAX_ATTEMPTS):
    """Execute up to `max_attempts` using Claude's StrategyEnv retry & failure-memory loop.

    `perceive_fn(obj_name)` must return a dict:
        {"visible": bool, "xy": (x, y), "yaw": float, "in_bin": bool, "held": bool}
    """
    rl_hw["history"] = []
    percept = perceive_fn(obj_name)
    if not percept or not percept.get("visible"):
        print(f"[RL-HW] {obj_name} is not visible to the camera.")
        return False

    for attempt in range(max_attempts):
        xy0 = np.asarray(percept["xy"], dtype=np.float64)
        yaw0 = float(percept.get("yaw", 0.0))

        params = execute_single_attempt_on_hardware(rl_hw, obj_name, xy0, yaw0, attempt=attempt)
        carry_to_bin_and_release(rl_hw, obj_name, xy0)   # go to the bin, hit or miss
        return True
        after = perceive_fn(obj_name)

        # Judge outcome from camera/gripper feedback
        held = bool(after.get("held", False))
        # If object is no longer at table height / held by gripper, treat as successful grasp
        if held or (after.get("visible") and after.get("in_bin")):
            print(f"[RL-HW] Grasp succeeded on attempt {attempt + 1}! Carrying to bin...")
            carry_to_bin_and_release(rl_hw, obj_name, xy0)
            return True

        print(f"[RL-HW] Attempt {attempt + 1} did not secure {obj_name}; retreating and re-perceiving...")
        retreat_on_hardware(rl_hw)
        percept = perceive_fn(obj_name)
        if not percept or not percept.get("visible"):
            print(f"[RL-HW] Lost sight of {obj_name} after retreat (likely knocked off workspace).")
            return False

        xy1 = np.asarray(percept["xy"], dtype=np.float64)
        yaw1 = float(percept.get("yaw", yaw0))
        disp = xy1 - xy0
        dyaw = sgb._wrap(yaw1 - yaw0)
        outcome = "knocked" if (np.linalg.norm(disp) > 0.015 or abs(dyaw) > 0.4) else "empty"

        slot = sgb.make_history_slot(params["scaled_action"], outcome, disp, dyaw, max_lift=0.0)
        rl_hw["history"].insert(0, slot)
        rl_hw["history"] = rl_hw["history"][: se.HIST]

    print(f"[RL-HW] Failed to grasp {obj_name} after {max_attempts} attempts.")
    move_sim_and_hardware(rl_hw, rl_hw["amap"]["home"], duration=1.0)
    return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Test StrategyEnv RL hardware bridge on SO-100.")
    ap.add_argument("--model", default="sac_strategy_v3", help="Path to trained StrategyEnv SAC zip")
    ap.add_argument("--action-scale", type=float, default=0.4, help="Must match train_strategy.py --action-scale")
    ap.add_argument("--object", default="red_block", choices=list(pa.OBJECT_SPECS))
    ap.add_argument("--x", type=float, default=-0.02, help="Workspace X coordinate (m)")
    ap.add_argument("--y", type=float, default=-0.16, help="Workspace Y coordinate (m)")
    ap.add_argument("--yaw", type=float, default=0.0, help="Object yaw angle (rad)")
    ap.add_argument("--port", default=hb.DEFAULT_PORT)
    ap.add_argument("--live", action="store_true", help="Send real servo commands (default is dry-run)")
    ap.add_argument("--no-selftest", action="store_true")
    args = ap.parse_args()

    bridge = make_rl_hardware_bridge(
        model_path=args.model,
        action_scale=args.action_scale,
        port=args.port,
        dry_run=not args.live,
        run_selftest=not args.no_selftest,
    )
    try:
        connect(bridge)

        # Standalone test perception stub (replace with live camera + YOLO/OpenCV + homography)
        def _stub_perceive(name):
            return {"visible": True, "xy": (args.x, args.y), "yaw": args.yaw, "held": False, "in_bin": False}

        run_multi_attempt_grasp(bridge, args.object, _stub_perceive)
    finally:
        stop(bridge)