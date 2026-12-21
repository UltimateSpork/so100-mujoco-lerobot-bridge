"""Bridge a trained RL grasp policy from grasp_env.py into main.py's skill loop."""
from pathlib import Path

import mujoco
import numpy as np
from stable_baselines3 import SAC

import grasp_env as ge
import planner_actuators as pa

_MODEL_CACHE = {}


def load_grasp_policy(model_path):
    """Load and cache an SB3 SAC policy from disk."""
    key = str(Path(model_path).resolve())
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = SAC.load(key, device="cpu")
    return _MODEL_CACHE[key]


def _select_arm(skill, amap, p_obj, start_ctrl):
    """Choose the target arm using the same preference logic as planner_actuators.plan_skill."""
    forced = skill.get("arm") or skill.get("side")
    if forced in pa.SIDES:
        return forced
    if len(pa.SIDES) == 1:
        return pa.SIDES[0]
    preferred = "left" if p_obj[0] < pa.TABLE_CENTER_XY[0] else "right"
    if preferred in pa.SIDES:
        return preferred
    return max(pa.SIDES, key=lambda s: pa.arm_displacement(amap, s, start_ctrl))


def _sync_scratch_from_live(model, scratch, data, amap, arm, obj_name, p_obj):
    """Copy live arm state and target object pose into scratch MjData for rollout planning."""
    mujoco.mj_resetData(model, scratch)
    scratch.qpos[:] = data.qpos
    scratch.qvel[:] = data.qvel
    scratch.ctrl[:] = data.ctrl

    joint = model.joint(obj_name + "_joint")
    q_adr = joint.qposadr[0]
    d_adr = joint.dofadr[0]
    quat = data.qpos[q_adr + 3 : q_adr + 7].copy()
    if np.linalg.norm(quat) < 1e-9:
        quat = np.array([1.0, 0.0, 0.0, 0.0])
    scratch.qpos[q_adr : q_adr + 3] = [p_obj[0], p_obj[1], pa.object_rest_z(obj_name)]
    scratch.qpos[q_adr + 3 : q_adr + 7] = quat
    scratch.qvel[d_adr : d_adr + 6] = 0.0

    # Keep gripper joints aligned with current ctrl on the active arm
    scratch.qpos[arm["qpos_adr"]] = np.clip(data.ctrl[arm["act_ids"]], arm["q_lo"], arm["q_hi"])
    scratch.qpos[arm["grip_qpos_adr"]] = float(data.ctrl[arm["grip_act"]])
    mujoco.mj_forward(model, scratch)


def build_policy_obs(model, data, amap, arm, obj_name, tip_target,
                     action_mode="cartesian", residual=False, script_state=None):
    """Build the observation vector matching GraspEnv._obs()."""
    act_idx = np.append(arm["act_ids"], arm["grip_act"])
    jaw_joint = model.actuator_trnid[arm["grip_act"], 0]
    jaw_dof = int(model.jnt_dofadr[jaw_joint])
    dof_idx = np.append(arm["dof_adr"], jaw_dof)

    q = np.append(data.qpos[arm["qpos_adr"]], data.qpos[arm["grip_qpos_adr"]])
    qd = data.qvel[dof_idx] * 0.1
    lo, hi = amap["lo"][act_idx], amap["hi"][act_idx]
    targets = 2.0 * (data.ctrl[act_idx] - lo) / np.maximum(hi - lo, 1e-9) - 1.0

    tip = pa.fingertip(data, arm)
    obj = data.body(obj_name).xpos
    held = float(pa.gripper_holding(data, amap, arm["side"]))
    lift = float(obj[2] - pa.object_rest_z(obj_name))

    parts = [q, qd, targets, tip, obj, obj - tip, [held, lift]]
    if action_mode == "cartesian":
        parts.append(np.asarray(tip_target, dtype=np.float64) - tip)
        w, x, y, z = data.body(obj_name).xquat
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        parts.append([np.sin(yaw), np.cos(yaw), np.sin(4.0 * yaw), np.cos(4.0 * yaw)])
    if residual:
        phase = (script_state or {}).get("phase", "above")
        parts.append([float(phase == p) for p in ge.PHASES])
    return np.concatenate(parts).astype(np.float32)


def _clip_tip_target(arm, target):
    """Match GraspEnv._clip_tip_target workspace bounds."""
    base = arm["base_xy"]
    offset = target[:2] - base
    r = float(np.linalg.norm(offset))
    if r < 1e-9:
        offset, r = (np.array([-1.0, 0.0]) if base[0] > 0 else np.array([1.0, 0.0])), 1.0
    r_clipped = float(np.clip(r, ge.TIP_R_MIN, ge.TIP_R_MAX))
    xy = base + offset / r * r_clipped
    return np.array([xy[0], xy[1], float(np.clip(target[2], ge.TIP_Z_MIN, ge.TIP_Z_MAX))])


def _ik_cartesian_step(model, scratch, arm, target, roll, jacp, jacr):
    """Match GraspEnv._ik_joints for the first 4 arm joints while holding wrist roll."""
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


def _scripted_correction_target(scratch, arm, obj_name, tip_target, state):
    """Compute scripted grasp action on scratch state for residual mode."""
    obj = scratch.body(obj_name).xpos
    rest = pa.object_rest_z(obj_name)
    tip = pa.fingertip(scratch, arm)
    state["t"] += 1
    phase = state["phase"]
    act = np.zeros(5, dtype=np.float64)

    if phase in ("above", "down"):
        goal = np.array([obj[0], obj[1], rest + (0.06 if phase == "above" else ge.SCRIPT_DEPTH)])
        act[:3] = np.clip((goal - tip_target) / ge.MAX_STEP_XYZ, -1.0, 1.0)
        act[4] = 1.0
        limit = 110 if phase == "above" else 50
        tol = ge.SCRIPT_TOL_HOVER if phase == "above" else ge.SCRIPT_TOL_DOWN
        if np.linalg.norm(tip - goal) < tol or state["t"] > limit:
            state["phase"], state["t"] = ("down" if phase == "above" else "close"), 0
            if state["phase"] == "close":
                state["hold"] = tip_target.copy()
    elif phase == "close":
        act[:3] = np.clip((state["hold"] - tip_target) / ge.MAX_STEP_XYZ, -1.0, 1.0)
        act[4] = -1.0
        if state["t"] >= 25:
            state["phase"], state["t"] = "lift", 0
    else:
        act[:2] = np.clip((state["hold"][:2] - tip_target[:2]) / ge.MAX_STEP_XYZ, -1.0, 1.0)
        act[4] = -1.0
        if tip[2] < rest + 0.12 and "top" not in state:
            act[2] = ge.SCRIPT_LIFT_SPEED
        else:
            state.setdefault("top", float(tip_target[2]))
            act[2] = np.clip((state["top"] - tip_target[2]) / ge.MAX_STEP_XYZ, -1.0, 1.0)

    return np.clip(act, -1.0, 1.0)

def plan_rl_grab(model, data, scratch, amap, skill, positions, start_ctrl,
                 model_path, action_mode="cartesian", residual=False, max_steps=200):
    """Roll out an RL grasp policy on a scratch copy, then append lift + carry-to-bin keyframes."""
    if "object" not in skill:
        return None, ["No target object specified for grab."]
    obj_name = skill["object"]
    if obj_name not in positions:
        return None, ["Unknown object " + str(obj_name) + "."]
    if not pa.on_table(positions[obj_name]):
        return None, [obj_name + " is not on the table any more."]

    p_obj = positions[obj_name]
    side = _select_arm(skill, amap, p_obj, start_ctrl)
    arm = amap[side]
    policy = load_grasp_policy(model_path)
    
    _sync_scratch_from_live(model, scratch, data, amap, arm, obj_name, p_obj)

    # Put the scratch arm in the same pose training episodes start from (upright, roll = START_ROLL, jaw open)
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
    for _ in range(50):                     # same settle as GraspEnv.reset
        mujoco.mj_step(model, scratch)

    act_idx = np.append(arm["act_ids"], arm["grip_act"])
    lo, hi = amap["lo"][act_idx], amap["hi"][act_idx]
    joint_delta = ge.DELTA_FRAC * (hi - lo)
    jaw_delta = ge.JAW_FRAC_CART * float(hi[-1] - lo[-1])
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    tip_target = pa.fingertip(scratch, arm).copy()
    script_state = ge.new_scripted_state()
    roll_base = float(scratch.ctrl[arm["act_ids"][4]])
    roll_offset = 0.0
    step_dt = ge.SUBSTEPS * model.opt.timestep
    sampled_ctrls = []
    ik_data = mujoco.MjData(model)
    lifted = False

    for step_idx in range(max_steps):
        obs = build_policy_obs(
            model, scratch, amap, arm, obj_name, tip_target,
            action_mode=action_mode, residual=residual, script_state=script_state,
        )
        raw_action, _ = policy.predict(obs, deterministic=True)
        action = np.clip(np.asarray(raw_action, dtype=np.float64), -1.0, 1.0)
        policy_action = action.copy()

        if residual:
            approaching = script_state["phase"] in ("above", "down")
            base_act = _scripted_correction_target(scratch, arm, obj_name, tip_target, script_state)
            action = base_act + ge.RESIDUAL_SCALE * policy_action
            if approaching:
                roll_offset += ge.ROLL_SMOOTH * (ge.ROLL_OFFSET_MAX * policy_action[3] - roll_offset)
            roll_goal = np.clip(roll_base + roll_offset, arm["q_lo"][4], arm["q_hi"][4])
            action[3] = (roll_goal - scratch.ctrl[arm["act_ids"][4]]) / ge.ROLL_STEP
            action = np.clip(action, -1.0, 1.0)

        ctrl = scratch.ctrl.copy()
        if action_mode == "cartesian":
            tip_target = _clip_tip_target(arm, tip_target + action[:3] * ge.MAX_STEP_XYZ)
            roll_id = arm["act_ids"][4]
            roll = float(np.clip(ctrl[roll_id] + action[3] * ge.ROLL_STEP, arm["q_lo"][4], arm["q_hi"][4]))
            ctrl[roll_id] = roll
            ik_data.ctrl[:] = scratch.ctrl
            ctrl[arm["act_ids"][:4]] = _ik_cartesian_step(model, ik_data, arm, tip_target, roll, jacp, jacr)
            ctrl[arm["grip_act"]] += action[4] * jaw_delta
        else:
            ctrl[act_idx] += action * joint_delta

        scratch.ctrl[:] = pa.clamp_ctrl(amap, ctrl)
        for _ in range(ge.SUBSTEPS):
            mujoco.mj_step(model, scratch)

        if step_idx % 4 == 0 or step_idx == max_steps - 1:
            sampled_ctrls.append(scratch.ctrl.copy())

        tip = pa.fingertip(scratch, arm)
        obj_pos = scratch.body(obj_name).xpos
        dist = float(np.linalg.norm(tip - obj_pos))
        lift = float(obj_pos[2] - pa.object_rest_z(obj_name))
        held = bool(dist < ge.NEAR and pa.gripper_holding(scratch, amap, side))
        if held and lift > ge.LIFT_NEEDED:
            lifted = True
            sampled_ctrls.append(scratch.ctrl.copy())
            break

    keyframes = [
        pa.make_keyframe(start_pose_ctrl,
                         pa.duration_for(start_ctrl[arm["act_ids"]], q_start, 0.8, 0.8),
                         f"{side}: move to RL start pose")
    ]
    prev_q = q_start.copy()
    replay_dt = 4 * step_dt                 # rollout samples every 4th step, so replay at the same speed
    for idx, c_vec in enumerate(sampled_ctrls):
        keyframes.append(pa.make_keyframe(c_vec, replay_dt, f"{side}: rl grasp step {idx + 1}"))
        prev_q = c_vec[arm["act_ids"]].copy()

    # Append lift and carry-to-bin keyframes matching plan_grab_for_arm's carry contract
    n_in_bin = sum(1 for other in positions if other != obj_name and pa.in_bin(positions[other]))
    target_xy = pa.bin_slot(p_obj, n_in_bin)
    grasp_z = max(pa.TABLE_TOP_Z + 0.015, float(p_obj[2]))
    cur_ctrl = sampled_ctrls[-1] if sampled_ctrls else start_ctrl.copy()
    grip_closed = float(cur_ctrl[arm["grip_act"]])
    cur_tip = pa.fingertip(scratch, arm)

    lift_tip = np.array([cur_tip[0], cur_tip[1], grasp_z + pa.GRASP_LIFT_DZ])
    drop_hover_tip = np.array([target_xy[0], target_xy[1], grasp_z + pa.GRASP_LIFT_DZ + pa.GRASP_CLEAR_DZ])

    old_pitch = pa.GRIPPER_PITCH_DEG
    pa.GRIPPER_PITCH_DEG = ge.GRASP_PITCH_DEG
    try:
        q_lift, err_lift = pa.solve_ik(model, scratch, arm, lift_tip, prev_q)
        q_drop, err_drop = pa.solve_ik(model, scratch, arm, drop_hover_tip, q_lift)
    finally:
        pa.GRIPPER_PITCH_DEG = old_pitch
    q_lift[4] = prev_q[4]                   # don't let IK posture drift rotate the wrist while holding
    q_drop[4] = prev_q[4]
    carry_time = max(1.2, float(np.linalg.norm(target_xy - cur_tip[:2])) / 0.08)

    keyframes.append(
        pa.make_keyframe(pa.make_ctrl(amap, cur_ctrl, arm, q_lift, grip_closed), 0.7, f"{side}: lift")
    )
    keyframes.append(
        pa.make_keyframe(
            pa.make_ctrl(amap, cur_ctrl, arm, q_drop, grip_closed),
            carry_time,
            f"{side}: carry to bin",
        )
    )

    worst_err = max(err_lift, err_drop)
    status = "lifted" if lifted else "rollout finished"
    return {
        "keyframes": keyframes,
        "arm": side,
        "max_err": worst_err,
        "approximate": (not lifted) or (worst_err > pa.REACH_TOL),
        "reset_objects": False,
        "description": f"RL grab ({status}) {obj_name} and carry to bin with {side} arm",
    }, []


class _ZeroPolicy:
    """Stand-in for 'no learned correction': the scripted grasp runs untouched."""
    def predict(self, obs, deterministic=True):
        return np.zeros(5, dtype=np.float32), None


def load_grasp_policy(model_path):
    """Load and cache an SB3 SAC policy from disk (no path = zero correction)."""
    if not model_path:
        return _ZeroPolicy()
    key = str(Path(model_path).resolve())
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = SAC.load(key, device="cpu")
    return _MODEL_CACHE[key]