"""Bridge Claude's StrategyEnv SAC policy (sac_strategy_v3) into MuJoCo & real SO-100 hardware."""
from pathlib import Path

import mujoco
import numpy as np
from stable_baselines3 import SAC

import grasp_env as ge
import planner_actuators as pa
import strategy_env as se

_STRATEGY_CACHE = {}


def _wrap(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def load_strategy_policy(model_path):
    """Load and cache a trained StrategyEnv SAC policy (None/empty -> zero baseline)."""
    if not model_path:
        return None
    p = Path(model_path)
    if not p.exists() and not p.with_suffix(".zip").exists():
        raise FileNotFoundError(f"Strategy policy not found: {model_path}")
    key = str(p.resolve())
    if key not in _STRATEGY_CACHE:
        _STRATEGY_CACHE[key] = SAC.load(key, device="cpu")
    return _STRATEGY_CACHE[key]


def build_strategy_obs(arm, obj_name, seen_xy, seen_yaw, attempt=0, max_attempts=se.MAX_ATTEMPTS, history=None):
    """Build the exact observation vector expected by StrategyEnv._strategy_obs()."""
    catalog = list(pa.OBJECT_SPECS)
    if obj_name not in catalog:
        raise ValueError(f"Unknown object {obj_name!r}; expected one of {catalog}")

    cfg = pa.OBJECT_SPECS[obj_name]
    onehot = np.zeros(len(catalog), dtype=np.float64)
    onehot[catalog.index(obj_name)] = 1.0

    desc = np.array([cfg["height"] / 0.04, cfg["radius"] / 0.05], dtype=np.float64)
    rel = (np.asarray(seen_xy[:2], dtype=np.float64) - arm["base_xy"]) / 0.3

    y = float(seen_yaw)
    yaw_feats = np.array(
        [np.sin(y), np.cos(y), np.sin(2.0 * y), np.cos(2.0 * y), np.sin(4.0 * y), np.cos(4.0 * y)],
        dtype=np.float64,
    )
    progress = np.array(
        [attempt / max_attempts, (max_attempts - attempt) / max_attempts],
        dtype=np.float64,
    )

    hist_vec = np.zeros(se.HIST * se.SLOT, dtype=np.float64)
    for k, slot in enumerate((history or [])[: se.HIST]):
        hist_vec[k * se.SLOT : (k + 1) * se.SLOT] = np.asarray(slot, dtype=np.float64)

    return np.concatenate([onehot, desc, rel, yaw_feats, progress, hist_vec]).astype(np.float32)


def decode_strategy_action(arm, obj_name, seen_xy, seen_yaw, raw_action, action_scale=0.4):
    """Convert StrategyEnv 4D action [ox, oy, droll, ddepth] into physical grasp parameters."""
    scaled = np.clip(np.asarray(raw_action, dtype=np.float64), -1.0, 1.0) * float(action_scale)
    ox, oy, droll, ddepth = [float(v) for v in scaled]

    c, s = np.cos(seen_yaw), np.sin(seen_yaw)
    off = np.array([ox, oy]) * se.OFFSET_MAX
    grasp_xy = np.asarray(seen_xy[:2], dtype=np.float64) + np.array([
        c * off[0] - s * off[1],
        s * off[0] + c * off[1],
    ])
    roll_goal = float(np.clip(ge.START_ROLL + droll * se.ROLL_RANGE, arm["q_lo"][4], arm["q_hi"][4]))
    depth = se.DEPTH_LO + 0.5 * (ddepth + 1.0) * (se.DEPTH_HI - se.DEPTH_LO)
    rest_shifted = pa.object_rest_z(obj_name) + (depth - ge.SCRIPT_DEPTH)

    return {
        "scaled_action": scaled,
        "grasp_xy": grasp_xy,
        "roll_goal": roll_goal,
        "depth": depth,
        "rest_shifted": rest_shifted,
    }


def make_history_slot(scaled_action, outcome, disp_xy, dyaw, max_lift):
    """Encode one failed attempt into StrategyEnv's 13-float history slot."""
    if outcome not in se.OUTCOMES:
        raise ValueError(f"outcome must be one of {se.OUTCOMES}, got {outcome!r}")
    onehot = np.zeros(len(se.OUTCOMES), dtype=np.float64)
    onehot[se.OUTCOMES.index(outcome)] = 1.0
    return np.concatenate([
        np.asarray(scaled_action, dtype=np.float64),
        onehot,
        np.clip(np.asarray(disp_xy[:2], dtype=np.float64) / 0.05, -1.0, 1.0),
        [np.sin(dyaw), np.cos(dyaw)],
        [float(max_lift) / 0.08],
    ])


def _clip_tip_target(arm, target):
    base = arm["base_xy"]
    offset = target[:2] - base
    r = float(np.linalg.norm(offset))
    if r < 1e-9:
        offset, r = (np.array([-1.0, 0.0]) if base[0] > 0 else np.array([1.0, 0.0])), 1.0
    safeMaxR = min(float(ge.TIP_R_MAX), 0.24)
    safeMinZ = max(float(ge.TIP_Z_MIN), float(pa.TABLE_TOP_Z) + 0.018)
    rClipped = float(np.clip(r, ge.TIP_R_MIN, safeMaxR))
    xy = base + offset / r * rClipped
    return np.array([xy[0], xy[1], float(np.clip(target[2], safeMinZ, ge.TIP_Z_MAX))])


def _ik_cartesian_step(model, scratch, arm, target, roll, jacp, jacr):
    q = np.clip(scratch.ctrl[arm["act_ids"]], arm["q_lo"], arm["q_hi"])
    q[4] = roll
    dofs = arm["dof_adr"][:4]
    pitch = np.radians(ge.GRASP_PITCH_DEG)

    for _ in range(ge.IK_ITERS):
        scratch.qpos[arm["qpos_adr"]] = q
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)

        rotation = scratch.xmat[arm["ee_body"]].reshape(3, 3)
        r = rotation @ arm["tip_local"]
        pos_error = target - (scratch.xpos[arm["ee_body"]] + r)

        forward = rotation @ arm["forward_local"]
        flat = np.array([forward[0], forward[1], 0.0])
        norm = np.linalg.norm(flat)
        if norm > 1e-6:
            wanted = np.append(np.cos(pitch) * flat[:2] / norm, np.sin(pitch))
            level_error = np.cross(forward, wanted)
        else:
            level_error = np.zeros(3)

        mujoco.mj_jacBody(model, scratch, jacp, jacr, arm["ee_body"])
        j_rot = jacr[:, dofs]
        j_pos = jacp[:, dofs] - pa.skew(r) @ j_rot
        jac = np.vstack([j_pos, pa.LEVEL_WEIGHT * j_rot])
        err = np.concatenate([pos_error, pa.LEVEL_WEIGHT * level_error])

        j_pinv = jac.T @ np.linalg.inv(jac @ jac.T + (0.04 ** 2) * np.eye(6))
        dq = j_pinv @ err + (np.eye(4) - j_pinv @ jac) @ (0.15 * (arm["seed_q"][:4] - q[:4]))
        step_norm = np.linalg.norm(dq)
        if step_norm > 0.25:
            dq = dq * (0.25 / step_norm)
        q[:4] = np.clip(q[:4] + dq, arm["q_lo"][:4], arm["q_hi"][:4])
    return q[:4]


def rollout_strategy_attempt(model, scratch, amap, arm, obj_name, start_ctrl, params,
                             sample_every=4, max_steps=se.ATTEMPT_STEP_LIMIT):
    """Roll out one StrategyEnv attempt on scratch MjData and return sampled ctrl vectors."""
    jaw_open = float(amap["hi"][arm["grip_act"]])
    q_start = arm["seed_q"].copy()
    q_start[4] = ge.START_ROLL
    q_start = np.clip(q_start, arm["q_lo"], arm["q_hi"])
    start_pose_ctrl = pa.make_ctrl(amap, start_ctrl, arm, q_start, jaw_open)

    scratch.qpos[arm["qpos_adr"]] = q_start
    scratch.qpos[arm["grip_qpos_adr"]] = jaw_open
    scratch.qvel[:] = 0.0
    scratch.ctrl[:] = start_pose_ctrl
    mujoco.mj_forward(model, scratch)
    for _ in range(50):
        mujoco.mj_step(model, scratch)

    act_idx = np.append(arm["act_ids"], arm["grip_act"])
    lo, hi = amap["lo"][act_idx], amap["hi"][act_idx]
    jaw_delta = ge.JAW_FRAC_CART * float(hi[-1] - lo[-1])
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    tip_target = pa.fingertip(scratch, arm).copy()
    state = ge.new_scripted_state()
    grasp_xy = params["grasp_xy"]
    roll_goal = params["roll_goal"]
    rest_shifted = params["rest_shifted"]

    sampled_ctrls = []
    held_ever = False
    max_lift = 0.0
    lifted = False

    for step_idx in range(max_steps):
        tip = pa.fingertip(scratch, arm)
        prev = state["phase"]
        act = ge.scripted_step(tip, tip_target, grasp_xy, rest_shifted, state)
        roll_now = float(scratch.ctrl[arm["act_ids"][4]])
        if prev == "above" and state["phase"] == "down" and abs(roll_goal - roll_now) > 0.08 and step_idx < 150:
            state["phase"], state["t"] = "above", 0
        act[3] = np.clip((roll_goal - roll_now) / ge.ROLL_STEP, -1.0, 1.0)

        ctrl = scratch.ctrl.copy()
        tip_target = _clip_tip_target(arm, tip_target + act[:3] * ge.MAX_STEP_XYZ)
        roll_id = arm["act_ids"][4]
        roll = float(np.clip(ctrl[roll_id] + act[3] * ge.ROLL_STEP, arm["q_lo"][4], arm["q_hi"][4]))
        ctrl[roll_id] = roll
        ctrl[arm["act_ids"][:4]] = _ik_cartesian_step(model, scratch, arm, tip_target, roll, jacp, jacr)
        ctrl[arm["grip_act"]] += act[4] * jaw_delta

        scratch.ctrl[:] = pa.clamp_ctrl(amap, ctrl)
        for _ in range(ge.SUBSTEPS):
            mujoco.mj_step(model, scratch)

        if step_idx % sample_every == 0 or step_idx == max_steps - 1:
            sampled_ctrls.append(scratch.ctrl.copy())

        obj_pos = scratch.body(obj_name).xpos
        dist = float(np.linalg.norm(pa.fingertip(scratch, arm) - obj_pos))
        lift = float(obj_pos[2] - pa.object_rest_z(obj_name))
        held = bool(dist < ge.NEAR and pa.gripper_holding(scratch, amap, arm["side"]))
        if held:
            held_ever = True
            max_lift = max(max_lift, lift)
        if held and lift > ge.LIFT_NEEDED:
            lifted = True
            sampled_ctrls.append(scratch.ctrl.copy())
            break

    return {
        "start_pose_ctrl": start_pose_ctrl,
        "q_start": q_start,
        "sampled_ctrls": sampled_ctrls,
        "lifted": lifted,
        "held_ever": held_ever,
        "max_lift": max_lift,
        "step_dt": ge.SUBSTEPS * model.opt.timestep,
    }


def plan_strategy_grab(model, data, scratch, amap, skill, positions, start_ctrl,
                       model_path="sac_strategy_v3", action_scale=0.4,
                       seen_yaw=0.0, attempt=0, history=None):
    """Drop-in replacement for rl_grasp_bridge.plan_rl_grab using Claude's StrategyEnv policy."""
    if "object" not in skill:
        return None, ["No target object specified for grab."]
    obj_name = skill["object"]
    if obj_name not in positions:
        return None, [f"Unknown object {obj_name}."]
    if not pa.on_table(positions[obj_name]):
        return None, [f"{obj_name} is not on the table any more."]

    p_obj = positions[obj_name]
    side = skill.get("arm") or skill.get("side")
    if side not in pa.SIDES:
        side = pa.SIDES[0] if len(pa.SIDES) == 1 else ("left" if p_obj[0] < pa.TABLE_CENTER_XY[0] else "right")
    arm = amap[side]

    # Sync scratch scene with current live state
    mujoco.mj_resetData(model, scratch)
    scratch.qpos[:] = data.qpos
    scratch.qvel[:] = data.qvel
    scratch.ctrl[:] = data.ctrl
    joint = model.joint(obj_name + "_joint")
    q_adr, d_adr = joint.qposadr[0], joint.dofadr[0]
    quat = data.qpos[q_adr + 3 : q_adr + 7].copy()
    if np.linalg.norm(quat) < 1e-9:
        quat = np.array([1.0, 0.0, 0.0, 0.0])
    scratch.qpos[q_adr : q_adr + 3] = [p_obj[0], p_obj[1], pa.object_rest_z(obj_name)]
    scratch.qpos[q_adr + 3 : q_adr + 7] = quat
    scratch.qvel[d_adr : d_adr + 6] = 0.0
    mujoco.mj_forward(model, scratch)

    policy = load_strategy_policy(model_path)
    obs = build_strategy_obs(arm, obj_name, p_obj[:2], seen_yaw, attempt=attempt, history=history)
    if policy is None:
        raw_action = np.zeros(4, dtype=np.float32)
    else:
        raw_action, _ = policy.predict(obs, deterministic=True)

    params = decode_strategy_action(arm, obj_name, p_obj[:2], seen_yaw, raw_action, action_scale=action_scale)
    rollout = rollout_strategy_attempt(model, scratch, amap, arm, obj_name, start_ctrl, params)

    q_start = rollout["q_start"]
    start_pose_ctrl = rollout["start_pose_ctrl"]
    sampled_ctrls = rollout["sampled_ctrls"]
    replay_dt = 4 * rollout["step_dt"]

    keyframes = [
        pa.make_keyframe(
            start_pose_ctrl,
            pa.duration_for(start_ctrl[arm["act_ids"]], q_start, 0.8, 0.8),
            f"{side}: move to strategy start pose",
        )
    ]
    prev_q = q_start.copy()
    for idx, c_vec in enumerate(sampled_ctrls):
        keyframes.append(pa.make_keyframe(c_vec, replay_dt, f"{side}: strategy grasp step {idx + 1}"))
        prev_q = c_vec[arm["act_ids"]].copy()

    # Append lift + carry-to-bin keyframes matching planner_actuators contract
    n_in_bin = sum(1 for other in positions if other != obj_name and pa.in_bin(positions[other]))
    target_xy = pa.bin_slot(p_obj, n_in_bin)
    grasp_z = max(pa.TABLE_TOP_Z + 0.015, float(p_obj[2]))
    cur_ctrl = sampled_ctrls[-1] if sampled_ctrls else start_ctrl.copy()
    grip_closed = float(cur_ctrl[arm["grip_act"]])
    cur_tip = pa.fingertip(scratch, arm)

    lift_tip = np.array([cur_tip[0], cur_tip[1], grasp_z + pa.GRASP_LIFT_DZ])
    drop_hover_tip = np.array([target_xy[0], target_xy[1], grasp_z + pa.GRASP_LIFT_DZ + pa.GRASP_CLEAR_DZ])

    q_lift, err_lift = pa.solve_ik(model, scratch, arm, lift_tip, prev_q)
    q_drop, err_drop = pa.solve_ik(model, scratch, arm, drop_hover_tip, q_lift)
    q_lift[4] = prev_q[4]
    q_drop[4] = prev_q[4]
    carry_time = max(1.2, float(np.linalg.norm(target_xy - cur_tip[:2])) / 0.08)

    keyframes.append(pa.make_keyframe(pa.make_ctrl(amap, cur_ctrl, arm, q_lift, grip_closed), 0.7, f"{side}: lift"))
    keyframes.append(
        pa.make_keyframe(pa.make_ctrl(amap, cur_ctrl, arm, q_drop, grip_closed), carry_time, f"{side}: carry to bin")
    )

    worst_err = max(err_lift, err_drop)
    status = "lifted" if rollout["lifted"] else "rollout finished"
    return {
        "keyframes": keyframes,
        "arm": side,
        "max_err": worst_err,
        "approximate": (not rollout["lifted"]) or (worst_err > pa.REACH_TOL),
        "reset_objects": False,
        "strategy_params": params,
        "description": (
            f"Strategy RL grab ({status}) {obj_name} "
            f"[xy={np.round(params['grasp_xy'], 3)}, roll={params['roll_goal']:.2f}, depth={params['depth']:.4f}]"
        ),
    }, []