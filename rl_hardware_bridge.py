"""Physical SO-100 hardware execution bridge for Claude's StrategyEnv RL grasp policy.

Combines:
1. StrategyEnv policy inference (sac_strategy_v3.zip) + multi-attempt retry memory (HIST=2)
2. MuJoCo kinematic/IK twin (planner_actuators + grasp_env.scripted_step)
3. Real SO-100 follower arm safety & servo control (hardware_bridge.py / lerobot)
"""
import argparse
import io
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

# --- Reach adaptation: fix overshoot / undershoot on the next attempt via elbow_flex / wrist_flex ---
ELBOW_IDX, WRIST_IDX = 2, 3         # positions in pa.ARM_JOINTS (Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll)
MIN_ERR_M = 0.004                   # ignore radial errors smaller than 4 mm
ELBOW_THRESH_M = 0.010              # |error| >= 1.5 cm -> elbow_flex (coarse), otherwise wrist_flex (fine)
MAX_CORR_STEP_DEG = 8.0             # max bias change per retry, per joint
MAX_BIAS_DEG = 30.0                 # max total bias, per joint
MIN_SENS_M_PER_RAD = 0.04           # joint must move the fingertip at least this much radially per rad to be useful
PUSH_GAIN, PUSH_CAP_M = 1.0, 0.04   # camera fallback: how much of the cube's radial shove counts as tip error
PUSH_SIGN = 1.0                     # +1: cube shoved outward -> move the tip IN   (-1: move OUT)

def make_rl_hardware_bridge(
    model_path="sac_strategy_v3",
    action_scale=0.4,
    port=hb.DEFAULT_PORT,
    robot_id=hb.DEFAULT_ID,
    calib_dir=hb.DEFAULT_CALIB_DIR,
    dry_run=True,
    run_selftest=True,
    step_dt=0.02,
    adapt_reach=True,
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
        "model_path": model_path,
        "action_scale": float(action_scale),
        "step_dt": float(step_dt),
        "grip_latched": False,
        "history": [],
        "adapt_reach": bool(adapt_reach),
        "joint_bias": {"elbow": 0.0, "wrist": 0.0},   # rad, added to the REAL arm only while a grasp attempt runs
        "bias_active": False,
    }


def connect(rl_hw):
    """Connect the SO-100 hardware bridge and sync simulation home pose."""
    hb.connect(rl_hw["hw"])
    sim_main.reset_arms(rl_hw["model"], rl_hw["data"], rl_hw["amap"])
    mujoco.mj_forward(rl_hw["model"], rl_hw["data"])


def stop(rl_hw):
    """Safely return arm to home pose and disconnect."""
    hb.stop(rl_hw["hw"])


def send_sim_ctrl_to_hardware(rl_hw, ctrl_vec, grip_latched=None):
    """Translate a MuJoCo ctrl vector into safe relative degree commands on the real SO-100."""
    if grip_latched is not None:
        rl_hw["grip_latched"] = bool(grip_latched)
    arm = rl_hw["arm"]
    act_indices = np.append(arm["act_ids"], arm["grip_act"])
    delta_rad = np.asarray(ctrl_vec, dtype=np.float64)[act_indices] - rl_hw["amap"]["home"][act_indices]
    if rl_hw.get("bias_active"):
        delta_rad[ELBOW_IDX] += rl_hw["joint_bias"]["elbow"]
        delta_rad[WRIST_IDX] += rl_hw["joint_bias"]["wrist"]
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


def fk_tip(rl_hw, q):
    """Fingertip world position for arm joint angles q (5 values), computed on the scratch data."""
    model, scratch, arm = rl_hw["model"], rl_hw["sim"]["scratch"], rl_hw["arm"]
    scratch.qpos[arm["qpos_adr"]] = q
    mujoco.mj_kinematics(model, scratch)
    return pa.fingertip(scratch, arm).copy()


def pan_axis_xy(rl_hw, q):
    """World xy of the base's vertical (pan) rotation axis."""
    model, scratch, arm = rl_hw["model"], rl_hw["sim"]["scratch"], rl_hw["arm"]
    scratch.qpos[arm["qpos_adr"]] = q
    mujoco.mj_kinematics(model, scratch)
    jid = int(model.actuator_trnid[arm["act_ids"][0], 0])
    return scratch.xanchor[jid][:2].copy()


def measured_arm_q(rl_hw):
    """Real arm joint angles in the simulator's convention (rad), or None in dry-run."""
    hw = rl_hw["hw"]
    if hw.get("robot") is None:
        return None
    offs = hb.read_follower_offsets(hw)
    arm, amap = rl_hw["arm"], rl_hw["amap"]
    q = np.empty(len(pa.ARM_JOINTS))
    for i, joint in enumerate(pa.ARM_JOINTS):
        key = hb.SIM_TO_ACTION_KEY[joint]
        q[i] = amap["home"][arm["act_ids"][i]] + np.radians(offs[key]) * hb.JOINT_SIGN.get(key, 1.0)
    return q


def _measure_grasp_pose(rl_hw, q_cmd):
    """Where the twin intended the fingertip to be vs. where the real servos actually put it."""
    q_cmd = np.asarray(q_cmd, dtype=np.float64).copy()
    q_real = measured_arm_q(rl_hw)
    return {
        "q_grasp_cmd": q_cmd,
        "tip_cmd": fk_tip(rl_hw, q_cmd),
        "tip_real": None if q_real is None else fk_tip(rl_hw, q_real),
    }


def _radial_sensitivity(rl_hw, q, idx, radial, eps=0.02):
    """d(fingertip radial position)/d(joint idx), in m/rad, by finite differences on the twin."""
    q2 = np.asarray(q, dtype=np.float64).copy()
    q2[idx] += eps
    return float((fk_tip(rl_hw, q2)[:2] - fk_tip(rl_hw, q)[:2]) @ radial) / eps


def update_reach_bias(rl_hw, params, disp, outcome):
    """After a failed attempt, estimate radial overshoot (+) / undershoot (-) and trim elbow_flex or wrist_flex.

    Error source, in order of preference:
      1. servo: FK(measured joints) - FK(commanded joints) at the moment the jaw closed (live arm only)
      2. camera: if the cube was knocked, its radial shove (pushed outward => fingertip was short => undershoot)
    The correction is incremental (the error is measured with the previous bias already applied).
    """
    q = params.get("q_grasp_cmd")
    if q is None:
        return
    grasp_xy = np.asarray(params["grasp_xy"], dtype=np.float64)
    radial = grasp_xy - pan_axis_xy(rl_hw, q)
    radial /= max(float(np.linalg.norm(radial)), 1e-9)

    e, src = 0.0, "none"
    if params.get("tip_real") is not None:
        e, src = float((params["tip_real"] - params["tip_cmd"])[:2] @ radial), "servo"
    if abs(e) < MIN_ERR_M and outcome == "knocked":
        e = PUSH_SIGN * PUSH_GAIN * float(np.clip(np.asarray(disp, dtype=np.float64) @ radial, -PUSH_CAP_M, PUSH_CAP_M))
        src = "camera"
    if abs(e) < MIN_ERR_M:
        print(f"[RL-HW] Reach error {e * 1000:+.1f} mm ({src}): below threshold, bias unchanged.")
        return

    kind = "overshoot" if e > 0 else "undershoot"
    order = [("elbow", ELBOW_IDX), ("wrist", WRIST_IDX)]
    if abs(e) < ELBOW_THRESH_M:
        order.reverse()                                   # small error: wrist first, elbow as fallback
    for name, idx in order:
        sens = _radial_sensitivity(rl_hw, q, idx, radial)
        if abs(sens) < MIN_SENS_M_PER_RAD:
            continue
        step = float(np.clip(-e / sens, -np.radians(MAX_CORR_STEP_DEG), np.radians(MAX_CORR_STEP_DEG)))
        lim = np.radians(MAX_BIAS_DEG)
        b = rl_hw["joint_bias"]
        b[name] = float(np.clip(b[name] + step, -lim, lim))
        print(f"[RL-HW] {kind} of {abs(e) * 1000:.1f} mm ({src}) -> {name}_flex bias "
              f"{np.degrees(step):+.1f} deg (total {np.degrees(b[name]):+.1f} deg)")
        return
    print(f"[RL-HW] {kind} of {abs(e) * 1000:.1f} mm ({src}) but neither elbow nor wrist can move the tip radially here.")


def execute_single_attempt_on_hardware(rl_hw, obj_name, seen_xy, seen_yaw, attempt=0, override_params=None):
    """Run one closed-loop StrategyEnv attempt on the physical SO-100 arm."""
    model, data, amap, arm = rl_hw["model"], rl_hw["data"], rl_hw["amap"], rl_hw["arm"]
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

    rl_hw["bias_active"] = rl_hw.get("adapt_reach", True)   # trim elbow/wrist on the real arm only
    close_snap, measured = None, None

    descentGraceSteps = 0
    maxDescentGrace = 35
    targetGraspZ = float(rest_shifted + ge.SCRIPT_DEPTH)

    for step_idx in range(se.ATTEMPT_STEP_LIMIT):
        t0 = time.monotonic()
        tip = pa.fingertip(data, arm)
        prev = state["phase"]
        act = ge.scripted_step(tip, tip_target, grasp_xy, rest_shifted, state)

        if prev == "down" and state["phase"] == "close":
            stillHigh = float(tip[2]) > targetGraspZ + 0.015
            if stillHigh and descentGraceSteps < maxDescentGrace:
                state["phase"] = "down"
                state["t"] = min(state["t"], 45)
                descentGraceSteps += 1
                act[4] = 1.0
                downGoal = np.array([grasp_xy[0], grasp_xy[1], targetGraspZ])
                act[:3] = np.clip((downGoal - tip_target) / ge.MAX_STEP_XYZ, -1.0, 1.0)

        roll_now = float(data.ctrl[arm["act_ids"][4]])
        if prev == "above" and state["phase"] == "down" and abs(roll_goal - roll_now) > 0.08 and step_idx < 150:
            state["phase"], state["t"] = "above", 0
        act[3] = np.clip((roll_goal - roll_now) / ge.ROLL_STEP, -1.0, 1.0)

        ctrl = data.ctrl.copy()
        tip_target = sgb._clip_tip_target(arm, tip_target + act[:3] * ge.MAX_STEP_XYZ)
        roll_id = arm["act_ids"][4]
        roll = float(np.clip(ctrl[roll_id] + act[3] * ge.ROLL_STEP, arm["q_lo"][4], arm["q_hi"][4]))
        ctrl[roll_id] = roll
        ctrl[arm["act_ids"][:4]] = sgb._ik_cartesian_step(model, data, arm, tip_target, roll, jacp, jacr)
        ctrl[arm["grip_act"]] += act[4] * jaw_delta

        data.ctrl[:] = pa.clamp_ctrl(amap, ctrl)
        for _ in range(ge.SUBSTEPS):
            mujoco.mj_step(model, data)

        # Latch gripper safety cap once closing/lifting begins so servos never stall
        latch = state["phase"] in ("close", "lift")
        send_sim_ctrl_to_hardware(rl_hw, data.ctrl, grip_latched=latch)

        if state["phase"] == "close":
            close_snap = data.ctrl[arm["act_ids"]].copy()
        if prev == "close" and state["phase"] == "lift" and measured is None:
            measured = _measure_grasp_pose(rl_hw, close_snap if close_snap is not None else data.ctrl[arm["act_ids"]])

        if state["phase"] == "lift" and state["t"] >= se.LIFT_HOLD_STEPS:
            break

        elapsed = time.monotonic() - t0
        if elapsed < ctrl_dt:
            time.sleep(ctrl_dt - elapsed)

    rl_hw["bias_active"] = False
    if measured is None:
        measured = _measure_grasp_pose(rl_hw, close_snap if close_snap is not None else data.ctrl[arm["act_ids"]])
    params.update(measured)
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

def _apply_post_miss_tweak(params, outcome, disp_xy, attempt, obj_name, base_xy):
    """Apply radical post-miss adjustments to grasp_xy, depth, and wrist_flex_bias."""
    tweaked = dict(params)
    xy = np.asarray(params["grasp_xy"], dtype=np.float64).copy()
    depth = float(params["depth"])
    wristFlexBias = float(params.get("wrist_flex_bias", 0.0))
    baseArr = np.asarray(base_xy[:2], dtype=np.float64)

    radialVec = xy - baseArr
    norm = float(np.linalg.norm(radialVec))
    radialDir = (radialVec / norm) if norm > 1e-6 else np.array([1.0, 0.0])

    radSign = 1.0 if (attempt % 2 == 0) else -1.0
    if outcome == "knocked":
        xy = xy + np.asarray(disp_xy[:2], dtype=np.float64) * 1.35 - radialDir * (0.018 * radSign)
        wristFlexBias = float(np.clip(wristFlexBias - 0.28 * radSign, -0.65, 0.65))
        depth = float(np.clip(depth + (0.009 if attempt == 0 else -0.006), se.DEPTH_LO, se.DEPTH_HI))
    else:
        xy = xy + radialDir * (0.022 * radSign)
        wristFlexBias = float(np.clip(wristFlexBias + 0.32 * radSign, -0.65, 0.65))
        depth = float(np.clip(depth + (0.012 if attempt == 0 else -0.008), se.DEPTH_LO, se.DEPTH_HI))

    tweaked["grasp_xy"] = xy
    tweaked["depth"] = depth
    tweaked["wrist_flex_bias"] = wristFlexBias
    tweaked["rest_shifted"] = float(pa.object_rest_z(str(obj_name))) + (depth - float(ge.SCRIPT_DEPTH))
    return tweaked


def run_multi_attempt_grasp(rl_hw, obj_name, perceive_fn, max_attempts=se.MAX_ATTEMPTS):
    """Execute up to `max_attempts` using StrategyEnv retry memory + post-miss parameter tweaks."""
    rl_hw["history"] = []
    percept = perceive_fn(obj_name)
    if not percept or not percept.get("visible"):
        print(f"[RL-HW] {obj_name} is not visible to the camera.")
        return False

    pendingTweak = None
    for attempt in range(max_attempts):
        xy0 = np.asarray(percept["xy"], dtype=np.float64)
        yaw0 = float(percept.get("yaw", 0.0))

        params = execute_single_attempt_on_hardware(
            rl_hw, obj_name, xy0, yaw0, attempt=attempt, override_params=pendingTweak
        )
        pendingTweak = None
        if not params or "scaled_action" not in params:
            print(f"[RL-HW] Attempt {attempt + 1} returned no params; stopping retry loop.")
            break

        after = perceive_fn(obj_name) or {}
        held = bool(after.get("held", False))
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

        pendingTweak = _apply_post_miss_tweak(
            params, outcome, disp, attempt, obj_name, rl_hw["arm"]["base_xy"]
        )
        print(
            f"[RL-HW] Post-miss tweak ({outcome}) for attempt {attempt + 2}: "
            f"grasp_xy=({pendingTweak['grasp_xy'][0]:.3f}, {pendingTweak['grasp_xy'][1]:.3f}), "
            f"depth={pendingTweak['depth']:.4f} m, wflex_bias={pendingTweak['wrist_flex_bias']:+.3f} rad"
        )

    print(f"[RL-HW] Failed to grasp {obj_name} after {max_attempts} attempts.")
    move_sim_and_hardware(rl_hw, rl_hw["amap"]["home"], duration=1.0)
    return False


def run_grasp_policy(rl_hw, obj_name, perceive_fn):
    """Residual GraspEnv policy: plan the grasp in simulation, then replay it on the arm only if it lifted."""
    model, data, amap, arm = rl_hw["model"], rl_hw["data"], rl_hw["amap"], rl_hw["arm"]
    percept = perceive_fn(obj_name)
    if not percept or not percept.get("visible"):
        print(f"[RL-HW] {obj_name} is not visible to the camera.")
        return False
    xy = np.asarray(percept["xy"], dtype=np.float64)
    sim_main.place_object(rl_hw["sim"], obj_name, xy, float(percept.get("yaw", 0.0)))
    mujoco.mj_forward(model, data)

    positions = {obj_name: np.array([xy[0], xy[1], pa.object_rest_z(obj_name)])}
    plan, messages = rlgb.plan_rl_grab(
        model, data, mujoco.MjData(model), amap, {"skill": "grab", "object": obj_name}, positions,
        data.ctrl.copy(), model_path=rl_hw["model_path"], action_mode="cartesian", residual=True)
    if plan is None or ("(lifted)" not in plan["description"] and not rl_hw["hw"]["dry_run"]):
        print(f"[RL-HW] The planned grasp did not lift the cube, so the arm will not move. {messages}")
        return False

    frames = plan["keyframes"]
    move_sim_and_hardware(rl_hw, frames[0]["ctrl"], frames[0]["duration"])
    rl_hw["grip_latched"] = False
    dt = rl_hw["step_dt"]
    substeps = max(1, int(round(dt / model.opt.timestep)))
    for frame in frames[1:-2]:                      # the grasp itself: constant speed, no stop at each sample
        start, steps = data.ctrl.copy(), max(1, int(round(frame["duration"] / dt)))
        for i in range(1, steps + 1):
            t0 = time.monotonic()
            data.ctrl[:] = start + (frame["ctrl"] - start) * (i / steps)
            for _ in range(substeps):
                mujoco.mj_step(model, data)
            latch = pa.gripper_is_closed(amap, arm, data.ctrl)
            send_sim_ctrl_to_hardware(rl_hw, data.ctrl, grip_latched=latch)
            time.sleep(max(0.0, dt - (time.monotonic() - t0)))

    lift, carry = frames[-2], frames[-1]
    move_sim_and_hardware(rl_hw, lift["ctrl"], lift["duration"])
    if not perceive_fn(obj_name).get("held"):
        print("[RL-HW] The cube was not picked up.")
        retreat_on_hardware(rl_hw)
        move_sim_and_hardware(rl_hw, amap["home"], 1.0)
        return False
    move_sim_and_hardware(rl_hw, carry["ctrl"], carry["duration"])
    rl_hw["grip_latched"] = False
    open_ctrl = data.ctrl.copy()
    open_ctrl[arm["grip_act"]] = float(amap["hi"][arm["grip_act"]])
    move_sim_and_hardware(rl_hw, open_ctrl, 0.5)
    move_sim_and_hardware(rl_hw, amap["home"], 1.0)
    return True


def run_multi_attempt_grasp(rl_hw, obj_name, perceive_fn, max_attempts=se.MAX_ATTEMPTS):
    """Execute up to `max_attempts` using StrategyEnv retry memory + post-miss parameter tweaks."""
    policy = rl_hw["policy"]
    if policy is not None and policy.observation_space.shape == (40,):
        return run_grasp_policy(rl_hw, obj_name, perceive_fn)
    rl_hw["history"] = []
    percept = perceive_fn(obj_name)
    if not percept or not percept.get("visible"):
        print(f"[RL-HW] {obj_name} is not visible to the camera.")
        return False

    pendingTweak = None
    for attempt in range(max_attempts):
        xy0 = np.asarray(percept["xy"], dtype=np.float64)
        yaw0 = float(percept.get("yaw", 0.0))

        params = execute_single_attempt_on_hardware(
            rl_hw, obj_name, xy0, yaw0, attempt=attempt, override_params=pendingTweak
        )
        pendingTweak = None
        if not params or "scaled_action" not in params:
            print(f"[RL-HW] Attempt {attempt + 1} returned no params; stopping retry loop.")
            break

        after = perceive_fn(obj_name) or {}
        held = bool(after.get("held", False))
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

        pendingTweak = _apply_post_miss_tweak(
            params, outcome, disp, attempt, obj_name, rl_hw["arm"]["base_xy"]
        )
        print(
            f"[RL-HW] Post-miss tweak ({outcome}) for attempt {attempt + 2}: "
            f"grasp_xy=({pendingTweak['grasp_xy'][0]:.3f}, {pendingTweak['grasp_xy'][1]:.3f}), "
            f"depth={pendingTweak['depth']:.4f} m, wflex_bias={pendingTweak['wrist_flex_bias']:+.3f} rad"
        )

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
    ap.add_argument("--no-reach-adapt", action="store_true", help="disable elbow/wrist correction between attempts")
    args = ap.parse_args()

    bridge = make_rl_hardware_bridge(
        model_path=args.model,
        action_scale=args.action_scale,
        port=args.port,
        dry_run=not args.live,
        run_selftest=not args.no_selftest,
        adapt_reach=not args.no_reach_adapt,
    )
    try:
        connect(bridge)

        # Standalone test perception stub (replace with live camera + YOLO/OpenCV + homography)
        def _stub_perceive(name):
            return {"visible": True, "xy": (args.x, args.y), "yaw": args.yaw, "held": False, "in_bin": False}

        run_multi_attempt_grasp(bridge, args.object, _stub_perceive)
    finally:
        stop(bridge)