import mujoco
import numpy as np
import os

TABLE_CENTER_XY = np.array([0.0, -0.019])
TABLE_TOP_Z = 0.24
TABLE_HALF_XY = (0.24, 0.30)
TABLE_THICKNESS = 0.04
GRASP_LIFT_DZ = 0.08      # height lifted above object center during carry
GRASP_CLEAR_DZ = 0.02     # small clearance above grasp center on approach
BIN_CENTER_XY = np.array([-0.03, -0.019])
BIN_RADIUS = 0.09  # an object is "in the bin" if its centre is within this distance

# Random start layout (used by main.reset_objects)
SPAWN_X = (-0.20, 0.15)    # object x range (m)
SPAWN_DY = (-0.17, 0.17)   # object y range, relative to the table centre (m)
MIN_BIN_GAP = 0.03        # free space between an object's edge and the bin edge at the start
MIN_OBJ_GAP = 0.04         # free space between two objects at the start
HOLD_WIDTH = 0.008         # finger opened this much wider than commanded => something is held
GRIP_LATCH_MARGIN = 0.05   # rad: once at the bin, command the jaw this much tighter than it is, so the squeeze stays gentle but non-zero

# Objects: the full catalog lives in objects.py. ACTIVE_OBJECTS is the subset currently on the table;
# it is changed IN PLACE (ACTIVE_OBJECTS[:] = ...) by main.reset_objects / spawn_object / despawn_object.
from objects import OBJECT_SPECS
ACTIVE_OBJECTS = ["red_block", "blue_ball"]

# Planner settings
PUSH_TIP_Z = TABLE_TOP_Z + 0.025    # fingertip height while pushing
HOVER_DZ = 0.07                     # extra height when approaching / lifting
WINDUP_GAP = 0.06                   # gap between fingertip and object at the windup pose
REACH_TOL = 0.02                    # IK error (m) that still counts as "reached"
MAX_ACCEPT_ERR = 0.05               # worse than this -> arm can't do the skill
LEVEL_WEIGHT = 0.35                 # weight of the "hold the gripper pitch" term
GRIPPER_PITCH_DEG = -65.0           # gripper points this far below horizontal (a level SO-ARM100 cannot reach the middle of the table)
BIN_ENTRY_FRAC = 0.4                # landing spot = this fraction of the bin radius from the centre
SETTLE_TIME = 0.6                   # seconds to wait before checking the bin

# ---- Standard Open Arm-100 (SO-ARM100, 5 DOF + jaw), mujoco_menagerie "trs_so_arm100" ----
NUM_ARMS = int(os.environ.get("NUM_ARMS", "1"))
SINGLE_ARM_SIDE = os.environ.get("SINGLE_ARM_SIDE", "right").lower()
if SINGLE_ARM_SIDE not in ("left", "right"):
    SINGLE_ARM_SIDE = "right"

SIDES = [SINGLE_ARM_SIDE] if NUM_ARMS == 1 else ["left", "right"]
ARM_JOINTS = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]   # 5 arm joints
GRIPPER_JOINT = "Jaw"                    # one actuated jaw (the other jaw is fixed to the wrist)
BASE_BODY = "Base"
EE_BODY = "Fixed_Jaw"                    # last body that carries the wrist roll
# Stowed pose = menagerie "rest" keyframe (folded up). The arms must NOT use the upright "home" keyframe as
# their parking pose: each one reaches ~0.24 m from a base, so the two would collide in the middle of the table.
HOME_ARM_Q = np.array([0.0, -3.32, 3.11, 1.18, 0.0])
HOME_JAW = -0.174
# Upright working pose (menagerie "home" keyframe): starting guess and posture target for the IK solver.
SEED_ARM_Q = np.array([0.0, -1.57, 1.57, 1.57, -1.57])
# Grasp point in the Fixed_Jaw frame: between the pads, a bit toward the fixed pad so an object that is
# squeezed against it ends up centred here. The jaw tip points along -y of this frame.
TIP_LOCAL = np.array([-0.012, -0.080, 0.0])
FORWARD_LOCAL = np.array([0.0, -1.0, 0.0])               # direction the gripper points, in the Fixed_Jaw frame

# Where each base is bolted onto the table: (x, y, yaw in degrees). With yaw 0 the arm reaches toward -y
# of the world; yaw +90 makes it reach toward +x, yaw -90 toward -x.
ARM_MOUNT = {
    "left":  (-0.215, TABLE_CENTER_XY[1], 90.0),
    "right": (0.215, TABLE_CENTER_XY[1], -90.0),
}

SYNONYMS = {"cube": "block", "box": "block", "sphere": "ball"}


def object_rest_z(name):
    """Centre height of an object sitting on the table (body origin is at mid-height)."""
    return TABLE_TOP_Z + OBJECT_SPECS[name]["height"] / 2 + 0.001


# Actuator map
def build_actuator_map(model, home_ctrl):
    """Look at model.nu / actuator_ctrlrange and build a dict describing both arms.

    Returns a dict with keys: "lo", "hi", "home", "left", "right".
    Each arm entry is a dict with the actuator ids, joint addresses, limits and end-effector body.
    """
    expected_nu = 6 * len(SIDES)
    if model.nu != expected_nu:
        raise RuntimeError("Expected 12 actuators for two SO-ARM100 arms, found " + str(model.nu))

    lo = model.actuator_ctrlrange[:, 0].copy()
    hi = model.actuator_ctrlrange[:, 1].copy()
    home = np.clip(home_ctrl, lo, hi)
    scratch = mujoco.MjData(model)
    mujoco.mj_forward(model, scratch)

    amap = {"lo": lo, "hi": hi, "home": home}
    for side in SIDES:
        act_ids = []
        for joint in ARM_JOINTS:
            name = side + "/" + joint
            index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if index < 0:
                raise RuntimeError("Actuator not found: " + name)
            act_ids.append(index)
        grip_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, side + "/" + GRIPPER_JOINT)
        if grip_act < 0:
            raise RuntimeError("Actuator not found: " + side + "/" + GRIPPER_JOINT)
        act_ids = np.array(act_ids)
        joint_ids = model.actuator_trnid[act_ids, 0]
        grip_joint = model.actuator_trnid[grip_act, 0]

        ee_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, side + "/" + EE_BODY)
        if ee_body < 0:
            raise RuntimeError("Body not found: " + side + "/" + EE_BODY)
        base_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, side + "/" + BASE_BODY)
        amap[side] = {
            "side": side,
            "act_ids": act_ids,
            "grip_act": grip_act,
            "grip_qpos_adr": int(model.jnt_qposadr[grip_joint]),
            "qpos_adr": model.jnt_qposadr[joint_ids],
            "dof_adr": model.jnt_dofadr[joint_ids],
            # joint limits, also limited by the actuator control range
            "q_lo": np.maximum(model.jnt_range[joint_ids, 0], lo[act_ids]),
            "q_hi": np.minimum(model.jnt_range[joint_ids, 1], hi[act_ids]),
            "home_q": home[act_ids].copy(),                      # stowed pose (return / reset)
            "seed_q": np.clip(SEED_ARM_Q, np.maximum(model.jnt_range[joint_ids, 0], lo[act_ids]),
                              np.minimum(model.jnt_range[joint_ids, 1], hi[act_ids])),
            "ee_body": ee_body,
            "tip_local": TIP_LOCAL,
            "forward_local": FORWARD_LOCAL,
            "base_xy": scratch.xpos[base_body][:2].copy(),
        }
    return amap


def make_home_ctrl(model):
    """Home control vector (one entry per actuator) built from actuator names."""
    home = np.zeros(model.nu)
    for side in SIDES:
        for joint, value in zip(ARM_JOINTS, HOME_ARM_Q):
            index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, side + "/" + joint)
            home[index] = value
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, side + "/" + GRIPPER_JOINT)
        home[index] = HOME_JAW
    return home


def clamp_ctrl(amap, ctrl):
    """Clamp a control vector to actuator_ctrlrange."""
    return np.clip(ctrl, amap["lo"], amap["hi"])


# Object positions
def read_positions(data, names):
    """Return {object name: xyz position}."""
    positions = {}
    for name in names:
        positions[name] = data.body(name).xpos.copy()
    return positions


def dist_to_bin(pos):
    return float(np.linalg.norm(pos[:2] - BIN_CENTER_XY))


def in_bin(pos):
    return dist_to_bin(pos) <= BIN_RADIUS


def on_table(pos):
    return pos[2] > TABLE_TOP_Z - 0.03


def fingertip(data, arm):
    """World position of an arm's fingertip, from the robot's own joint state (proprioception)."""
    rotation = data.xmat[arm["ee_body"]].reshape(3, 3)
    return data.xpos[arm["ee_body"]] + rotation @ arm["tip_local"]


def gripper_holding(data, amap, side):
    """True if the gripper is commanded closed but the fingers are held apart by something.

    This uses only the robot's own sensors (finger position vs. command), not object positions.
    """
    arm = amap[side]
    cmd = float(data.ctrl[arm["grip_act"]])
    mid = 0.5 * (amap["lo"][arm["grip_act"]] + amap["hi"][arm["grip_act"]])
    if cmd >= mid:
        return False                                    # commanded open
    return float(data.qpos[arm["grip_qpos_adr"]]) > cmd + HOLD_WIDTH


def held_objects(data, amap, grasped):
    """{side: object name} for every arm that is holding something.

    `grasped` is {side: name} of what each arm last tried to grab; "unknown object" if none.
    """
    held = {}
    for side in SIDES:
        if gripper_holding(data, amap, side):
            held[side] = grasped.get(side, "unknown object")
    return held


def arm_displacement(amap, side, ctrl):
    """How far an arm's joints are from home (larger = the arm that has been moved)."""
    arm = amap[side]
    return float(np.max(np.abs(ctrl[arm["act_ids"]] - arm["home_q"])))


# Prompt parsing (rule-based fallback)
def has_word(words, options):
    """True if any of the options appears in the list of words."""
    for option in options:
        if option in words:
            return True
    return False


def match_objects(words, names):
    """Return the object names that best match the words (e.g. 'red', 'block')."""
    best_score = 0
    scores = {}
    for name in names:
        score = 0
        for token in name.split("_"):
            token = SYNONYMS.get(token, token)      # "green_box" is matched as "green block"
            if token in words:
                score = score + 1
        scores[name] = score
        if score > best_score:
            best_score = score
    matches = []
    for name in names:
        if best_score > 0 and scores[name] == best_score:
            matches.append(name)
    return matches


def make_push(name, arm, follow):
    return {"skill": "push", "object": name, "arm": arm, "follow": follow, "attempt": 0}


def make_grab(name, arm, follow):
    return {"skill": "grab", "object": name, "arm": arm, "follow": follow, "attempt": 0}


def sort_by_bin_distance(names, positions):
    """Nearest-to-bin first."""
    return sorted(names, key=lambda n: dist_to_bin(positions[n]))


def side_from_words(words):
    if "left" in words:
        return "left"
    if "right" in words:
        return "right"
    return None


def parse_prompt(text, positions):
    """Turn a prompt into (skills, notes).

    Skill dicts look like:
      {"skill": "push", "object": name, "arm": None / "left" / "right", "follow": 0.0, "attempt": 0}
      {"skill": "grab", "object": name, "arm": None / "left" / "right", "follow": 0.0, "attempt": 0}
      {"skill": "sweep", "side": "left" / "right"}     (empty sweep stroke)
      {"skill": "drop", "arm": None / "left" / "right"}
      {"skill": "return", "arm": None / "left" / "right"}
      {"skill": "reset"}
    "tidy everything" and "sweep <side>" are expanded using the current object positions.
    """
    skills = []
    notes = []
    names = list(positions.keys())

    # Make every separator a comma, then split into clauses ("sweep left and then sweep right").
    text = text.lower().strip()
    for separator in [" and then ", " then ", " and ", ";"]:
        text = text.replace(separator, ",")

    last_verb = None
    for clause in text.split(","):
        clause = clause.strip()
        if clause == "":
            continue
        words = []
        for w in clause.split():
            words.append(SYNONYMS.get(w, w))
        objs = match_objects(words, names)

        if has_word(words, ["reset", "restart"]):
            skills.append({"skill": "reset"})
            last_verb = "reset"
            continue

        # Decide what the clause wants to do.
        verb = None
        if "sweep" in words:
            verb = "sweep"
        elif has_word(words, ["tidy", "clean", "clear", "everything", "all", "both"]) and len(objs) == 0:
            verb = "tidy"
        elif has_word(words, ["push", "move", "shove", "nudge", "slide", "put", "bring", "knock"]):
            verb = "push"
        elif has_word(words, ["tidy", "clean", "clear"]):
            verb = "push"
        elif has_word(words, ["grab", "pick", "take"]):
            verb = "grab"
        elif has_word(words, ["drop", "release", "let"]):
            verb = "drop"
        elif has_word(words, ["return", "back", "home", "reposition"]):
            verb = "return"
        elif len(objs) > 0 and last_verb in ["push", "sweep", "tidy"]:
            verb = "push"       # e.g. "push red block and blue ball"
        if verb is None:
            notes.append("Didn't understand '" + clause + "'. Try: push red block | sweep left | "
                         "tidy everything | grab blue ball | drop | return | reset")
            continue
        last_verb = verb

        if verb == "tidy":
            loose = []
            for n in names:
                if on_table(positions[n]) and not in_bin(positions[n]):
                    loose.append(n)
            if len(loose) == 0:
                notes.append("Everything is already in the bin.")
            for n in sort_by_bin_distance(loose, positions):
                skills.append(make_push(n, None, 0.0))

        elif verb == "sweep":
            side = side_from_words(words)
            if len(objs) > 0:
                for n in objs:
                    if not in_bin(positions[n]):
                        skills.append(make_push(n, side, 0.03))
            elif side is None:
                notes.append("Sweep which side? For example: sweep left")
            else:
                # The left arm owns the table half with x < centre, the right arm the other half.
                mine = []
                for n in names:
                    left_half = positions[n][0] < TABLE_CENTER_XY[0]
                    if (side == "left") == left_half and on_table(positions[n]) and not in_bin(positions[n]):
                        mine.append(n)
                if len(mine) == 0:
                    notes.append("No loose objects on the " + side + " side; doing an empty sweep.")
                    skills.append({"skill": "sweep", "side": side})
                for n in sort_by_bin_distance(mine, positions):
                    skills.append(make_push(n, side, 0.03))

        elif verb == "push":
            if len(objs) == 0:
                loose = []
                for n in names:
                    if not in_bin(positions[n]):
                        loose.append(n)
                if len(loose) == 1:
                    objs = loose
                else:
                    notes.append("Which object? Known objects: " + ", ".join(names))
                    continue
            for n in objs:
                if in_bin(positions[n]):
                    notes.append(n + " is already in the bin.")
                else:
                    skills.append(make_push(n, None, 0.0))

        elif verb == "grab":
            side = side_from_words(words)
            if len(objs) == 0 and side is not None:
                # "grab left": take the loose objects on that arm's half of the table
                for n in names:
                    left_half = positions[n][0] < TABLE_CENTER_XY[0]
                    if (side == "left") == left_half and on_table(positions[n]) and not in_bin(positions[n]):
                        objs.append(n)
            if len(objs) == 0:
                notes.append("Grab which object? Known objects: " + ", ".join(names))
                continue
            for n in sort_by_bin_distance(objs, positions):
                if not on_table(positions[n]):
                    notes.append(n + " is not on the table.")
                elif in_bin(positions[n]):
                    notes.append(n + " is already in the bin.")
                else:
                    skills.append(make_grab(n, side, 0.0))

        elif verb == "drop":
            skills.append({"skill": "drop", "arm": side_from_words(words)})

        elif verb == "return":
            skills.append({"skill": "return", "arm": side_from_words(words)})

    return skills, notes


# Damped least-squares IK
def skew(v):
    """Matrix form of the cross product: skew(a) @ b == cross(a, b)."""
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]])


def solve_ik(model, scratch, arm, target, q_seed):
    """Move the fingertip of `arm` to `target` (xyz) using damped least squares.

    Works on a scratch MjData so the real simulation is never disturbed.
    Returns (q, error): the 6 arm joint angles and the final fingertip error in metres.
    Results stay inside the joint limits / actuator ctrlrange.
    """
    damping = 0.04
    posture_gain = 0.15
    q = np.clip(q_seed, arm["q_lo"], arm["q_hi"])
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    error = 999.0

    for i in range(200):
        scratch.qpos[arm["qpos_adr"]] = q
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)

        rotation = scratch.xmat[arm["ee_body"]].reshape(3, 3)
        r = rotation @ arm["tip_local"]
        tip = scratch.xpos[arm["ee_body"]] + r
        pos_error = target - tip
        error = float(np.linalg.norm(pos_error))

        # "Hold pitch": rotate the gripper's forward axis toward GRIPPER_PITCH_DEG below horizontal,
        # keeping whatever heading it already has.
        forward = rotation @ arm["forward_local"]
        flat = np.array([forward[0], forward[1], 0.0])
        pitch = np.radians(GRIPPER_PITCH_DEG)
        if np.linalg.norm(flat) > 1e-6:
            wanted = np.append(np.cos(pitch) * flat[:2] / np.linalg.norm(flat), np.sin(pitch))
            level_error = np.cross(forward, wanted)
        else:
            level_error = np.zeros(3)

        if error < 0.002 and np.linalg.norm(level_error) < 0.03:
            break

        mujoco.mj_jacBody(model, scratch, jacp, jacr, arm["ee_body"])
        J_rot = jacr[:, arm["dof_adr"]]
        J_pos = jacp[:, arm["dof_adr"]] - skew(r) @ J_rot     # Jacobian of the fingertip point

        J = np.vstack([J_pos, LEVEL_WEIGHT * J_rot])
        e = np.concatenate([pos_error, LEVEL_WEIGHT * level_error])

        n = len(arm["dof_adr"])
        J_pinv = J.T @ np.linalg.inv(J @ J.T + damping ** 2 * np.eye(6))      # damped pseudo-inverse
        dq = J_pinv @ e
        null_space = np.eye(n) - J_pinv @ J
        dq = dq + null_space @ (posture_gain * (arm["seed_q"] - q))           # drift toward the upright working pose

        step = np.linalg.norm(dq)
        if step > 0.25:
            dq = dq * (0.25 / step)                           # limit the step size
        q = np.clip(q + dq, arm["q_lo"], arm["q_hi"])
    return q, error


def make_keyframe(ctrl, duration, label, via=None):
    """A keyframe: reach `ctrl` in `duration` seconds, optionally passing through `via` poses."""
    if via is None:
        via = []
    return {"ctrl": ctrl, "duration": duration, "label": label, "via": via}


def duration_for(q_from, q_to, speed, minimum):
    """Time needed to move between two joint vectors at a given max joint speed (rad/s)."""
    return max(minimum, float(np.max(np.abs(q_to - q_from))) / speed)


def make_ctrl(amap, base_ctrl, arm, q, gripper):
    """Copy base_ctrl and set one arm's six joints and gripper."""
    ctrl = base_ctrl.copy()
    ctrl[arm["act_ids"]] = q
    ctrl[arm["grip_act"]] = gripper
    return clamp_ctrl(amap, ctrl)


def bin_slot(p_obj, n_in_bin):
    """Where an object should end up inside the bin.

    Just inside the bin edge on the side it comes from, shifted sideways by the number of objects that
    are already in the bin, so later pushes don't shove earlier objects back out.
    """
    d = BIN_CENTER_XY - p_obj[:2]
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    sideways = np.array([-d[1], d[0]])
    offsets = [0, 1, -1, 2, -2]
    lateral = offsets[n_in_bin % 5] * 0.03
    return BIN_CENTER_XY - d * BIN_ENTRY_FRAC * BIN_RADIUS + sideways * lateral


def plan_push_for_arm(model, scratch, amap, arm, p_obj, r_obj, follow, attempt, start_ctrl, target_xy):
    """Plan approach -> windup -> push -> lift -> retract for ONE arm.

    If the windup pose is hard to reach, retry with a smaller gap behind the object.
    Returns a plan dict (the best one found) or None.
    """
    vec = target_xy - p_obj[:2]
    dist = float(np.linalg.norm(vec))
    if dist < 1e-4:
        return None
    d = vec / dist                                    # direction: object -> bin
    gripper_closed = amap["lo"][arm["grip_act"]]
    best = None

    for gap in [WINDUP_GAP, 0.04, 0.025]:
        windup_xy = p_obj[:2] - d * (r_obj + gap)                       # behind the object
        end_xy = target_xy - d * r_obj + d * (follow + 0.02 * attempt)  # object centre ends at the slot

        hover_tip = np.array([windup_xy[0], windup_xy[1], PUSH_TIP_Z + HOVER_DZ])
        windup_tip = np.array([windup_xy[0], windup_xy[1], PUSH_TIP_Z])
        end_tip = np.array([end_xy[0], end_xy[1], PUSH_TIP_Z])
        lift_tip = np.array([end_xy[0], end_xy[1], PUSH_TIP_Z + HOVER_DZ])

        # Solve IK for each waypoint, using the previous answer as the starting guess.
        q_hover, err1 = solve_ik(model, scratch, arm, hover_tip, arm["seed_q"])
        q_windup, err2 = solve_ik(model, scratch, arm, windup_tip, q_hover)
        worst = max(err1, err2)
        q_guess = q_windup
        via_q = []
        for k in range(1, 5):                                           # points along the push line
            point = windup_tip + (end_tip - windup_tip) * (k / 5.0)
            q_point, err = solve_ik(model, scratch, arm, point, q_guess)
            via_q.append(q_point)
            q_guess = q_point
            worst = max(worst, err)
        q_end, err3 = solve_ik(model, scratch, arm, end_tip, q_guess)
        q_lift, err4 = solve_ik(model, scratch, arm, lift_tip, q_end)
        worst = max(worst, err3, err4)

        # Turn joint angles into full 14-value control vectors.
        via_ctrl = []
        for q in via_q:
            via_ctrl.append(make_ctrl(amap, start_ctrl, arm, q, gripper_closed))
        home_ctrl = start_ctrl.copy()
        home_ctrl[arm["act_ids"]] = amap["home"][arm["act_ids"]]
        home_ctrl[arm["grip_act"]] = amap["home"][arm["grip_act"]]
        push_time = max(1.5, float(np.linalg.norm(end_xy - windup_xy)) / 0.07)

        keyframes = [
            make_keyframe(make_ctrl(amap, start_ctrl, arm, q_hover, gripper_closed),
                          duration_for(arm["home_q"], q_hover, 0.8, 0.8), arm["side"] + ": approach"),
            make_keyframe(make_ctrl(amap, start_ctrl, arm, q_windup, gripper_closed), 0.9,
                          arm["side"] + ": windup"),
            make_keyframe(make_ctrl(amap, start_ctrl, arm, q_end, gripper_closed), push_time,
                          arm["side"] + ": push", via_ctrl),
            make_keyframe(make_ctrl(amap, start_ctrl, arm, q_lift, gripper_closed), 0.8,
                          arm["side"] + ": lift"),
            make_keyframe(clamp_ctrl(amap, home_ctrl), duration_for(q_lift, arm["home_q"], 0.9, 1.0),
                          arm["side"] + ": retract"),
        ]
        plan = {"keyframes": keyframes, "arm": arm["side"], "max_err": worst,
                "approximate": worst > REACH_TOL, "reset_objects": False, "description": ""}
        if best is None or worst < best["max_err"]:
            best = plan
        if worst <= REACH_TOL:
            break
    return best


def plan_grab_for_arm(model, scratch, amap, arm, p_obj, r_obj, follow, attempt, start_ctrl, target_xy):
    """Plan pre-grasp -> descend -> close -> lift -> carry above the bin.

    The gripper stays closed at the end. Use a "drop" skill to release the object and a "return"
    skill to send the arm home. (To make grab a single atomic action, append a release keyframe and
    a retract keyframe here.)
    """
    grip_open = amap["hi"][arm["grip_act"]]
    grip_closed = amap["lo"][arm["grip_act"]]

    xy = p_obj[:2]
    grasp_z = max(TABLE_TOP_Z + 0.015, float(p_obj[2]))
    hover_tip = np.array([xy[0], xy[1], grasp_z + HOVER_DZ])
    grasp_tip = np.array([xy[0], xy[1], grasp_z])
    lift_tip = np.array([xy[0], xy[1], grasp_z + GRASP_LIFT_DZ])
    drop_hover_tip = np.array([target_xy[0], target_xy[1], grasp_z + GRASP_LIFT_DZ + GRASP_CLEAR_DZ])

    q_hover, err1 = solve_ik(model, scratch, arm, hover_tip, arm["seed_q"])
    q_grasp, err2 = solve_ik(model, scratch, arm, grasp_tip, q_hover)
    q_lift, err3 = solve_ik(model, scratch, arm, lift_tip, q_grasp)
    q_drop_hover, err4 = solve_ik(model, scratch, arm, drop_hover_tip, q_lift)

    worst = max(err1, err2, err3, err4)
    carry_time = max(1.2, float(np.linalg.norm(target_xy - xy)) / 0.08)

    keyframes = [
        make_keyframe(make_ctrl(amap, start_ctrl, arm, q_hover, grip_open),
                      duration_for(arm["home_q"], q_hover, 0.8, 0.8), arm["side"] + ": pre-grasp"),
        make_keyframe(make_ctrl(amap, start_ctrl, arm, q_grasp, grip_open), 0.7,
                      arm["side"] + ": descend"),
        make_keyframe(make_ctrl(amap, start_ctrl, arm, q_grasp, grip_closed), 0.5,
                      arm["side"] + ": close gripper"),
        make_keyframe(make_ctrl(amap, start_ctrl, arm, q_lift, grip_closed), 0.7,
                      arm["side"] + ": lift"),
        make_keyframe(make_ctrl(amap, start_ctrl, arm, q_drop_hover, grip_closed), carry_time,
                      arm["side"] + ": carry to bin"),
    ]

    return {
        "keyframes": keyframes,
        "arm": arm["side"],
        "max_err": worst,
        "approximate": worst > REACH_TOL,
        "reset_objects": False,
        "description": "",
    }


def gripper_is_closed(amap, arm, ctrl):
    mid = 0.5 * (amap["lo"][arm["grip_act"]] + amap["hi"][arm["grip_act"]])
    return float(ctrl[arm["grip_act"]]) < mid


def plan_drop_for_arm(amap, arm, start_ctrl):
    """Open the gripper in place (releases whatever it holds)."""
    grip_open = amap["hi"][arm["grip_act"]]
    hold_q = start_ctrl[arm["act_ids"]].copy()

    keyframes = [
        make_keyframe(make_ctrl(amap, start_ctrl, arm, hold_q, grip_open), 0.5, arm["side"] + ": open gripper"),
        make_keyframe(make_ctrl(amap, start_ctrl, arm, hold_q, grip_open), 1.4, arm["side"] + ": hold open"),
    ]

    return {
        "keyframes": keyframes,
        "arm": arm["side"],
        "max_err": 0.0,
        "approximate": False,
        "reset_objects": False,
        "description": "drop/release with " + arm["side"] + " arm",
    }


def plan_return_for_arm(amap, start_ctrl, side=None):
    """Return one arm (or both arms if side is None) back to home."""
    home_ctrl = start_ctrl.copy()
    sides_to_move = [side] if side in SIDES else SIDES
    max_delta = 0.0

    for s in sides_to_move:
        arm = amap[s]
        q_now = start_ctrl[arm["act_ids"]]
        delta = float(np.max(np.abs(arm["home_q"] - q_now)))
        if delta > max_delta:
            max_delta = delta
        home_ctrl[arm["act_ids"]] = arm["home_q"]
        home_ctrl[arm["grip_act"]] = amap["home"][arm["grip_act"]]

    target_ctrl = clamp_ctrl(amap, home_ctrl)
    dur = max(0.8, max_delta / 0.9)
    label_side = side if side in SIDES else "both arms"
    keyframes = [make_keyframe(target_ctrl, dur, "return: " + label_side)]

    return {
        "keyframes": keyframes,
        "arm": side,
        "max_err": 0.0,
        "approximate": False,
        "reset_objects": False,
        "description": "return " + label_side + " to home",
    }


def plan_skill(model, scratch, amap, skill, positions, start_ctrl):
    """Turn one skill dict into a plan using the CURRENT object positions.

    Returns (plan, messages); plan is None if the skill is impossible.

    Arm selection: if the skill doesn't force an arm, candidate arms in SIDES are planned and the
    one with the smaller IK error wins (the arm on the object's side gets a small bonus). If the best
    arm can only reach the windup pose approximately, a message says so; if it is way off, the skill
    is rejected.
    """
    messages = []
    kind = skill["skill"]

    if kind == "reset":
        keyframes = [make_keyframe(amap["home"].copy(), 1.8, "reset: home")]
        plan = {
            "keyframes": keyframes,
            "arm": None,
            "max_err": 0.0,
            "approximate": False,
            "reset_objects": True,
            "description": "reset",
        }
        return plan, messages

    if kind == "drop":
        side = skill.get("arm") or skill.get("side")
        if side not in SIDES:
            # No active arm given: use the active arm furthest from its home pose (the one carrying).
            side = max(SIDES, key=lambda s: arm_displacement(amap, s, start_ctrl))
        return plan_drop_for_arm(amap, amap[side], start_ctrl), messages

    if kind == "return":
        side = skill.get("arm") or skill.get("side")
        active_side = side if side in SIDES else (SIDES[0] if len(SIDES) == 1 else None)
        return plan_return_for_arm(amap, start_ctrl, side=active_side), messages

    if kind == "sweep" and "object" not in skill:  # empty sweep: a push stroke with no object
        side = skill.get("side")
        if side not in SIDES:
            side = SIDES[0]
        sign = -1.0 if side == "left" else 1.0
        # Start the stroke off to the side of the arm's own base (an SO-ARM100 cannot reach the strip
        # right in front of its base), then sweep it toward the bin.
        p_obj = np.array([sign * 0.06, TABLE_CENTER_XY[1] + 0.10, 0.0])
        r_obj, follow, attempt = 0.0, 0.0, 0
        forced_arm = side
        name = "empty " + side + " sweep"
        n_in_bin = 0
        kind = "push"
    else:
        if "object" not in skill:
            return None, ["No target object specified for " + kind + "."]
        name = skill["object"]
        if name not in positions:
            return None, ["Unknown object " + str(name) + "."]
        if not on_table(positions[name]):
            return None, [name + " is not on the table any more."]
        p_obj = positions[name]
        r_obj = OBJECT_SPECS[name]["radius"]
        follow = skill.get("follow", 0.0)
        attempt = skill.get("attempt", 0)
        forced_arm = skill.get("arm") or skill.get("side")
        n_in_bin = sum(1 for other in positions if other != name and in_bin(positions[other]))
        if kind == "sweep":
            kind = "push"

    target_xy = bin_slot(p_obj, n_in_bin)
    preferred = "left" if p_obj[0] < TABLE_CENTER_XY[0] else "right"
    candidates = [forced_arm] if forced_arm in SIDES else list(SIDES)

    best_plan = None
    best_score = 999.0
    for side in candidates:
        if kind == "grab":
            plan = plan_grab_for_arm(
                model, scratch, amap, amap[side], p_obj, r_obj, follow, attempt, start_ctrl, target_xy
            )
        else:
            plan = plan_push_for_arm(
                model, scratch, amap, amap[side], p_obj, r_obj, follow, attempt, start_ctrl, target_xy
            )
        if plan is None:
            continue
        score = plan["max_err"]
        if len(SIDES) > 1 and side != preferred:
            score = score + 0.015
        if score < best_score:
            best_score = score
            best_plan = plan

    if best_plan is None:
        return None, ["Could not plan a " + kind + " for " + name + "."]
    if best_plan["max_err"] > MAX_ACCEPT_ERR:
        return None, [
            name + ": neither arm can reach (IK error " + str(round(best_plan["max_err"] * 100, 1)) + " cm)."
            if len(SIDES) > 1
            else name + ": " + best_plan["arm"] + " arm cannot reach (IK error "
            + str(round(best_plan["max_err"] * 100, 1)) + " cm)."
        ]
    if best_plan["approximate"]:
        messages.append(
            name + ": the " + best_plan["arm"] + " arm only approximately reaches (IK error "
            + str(round(best_plan["max_err"] * 100, 1)) + " cm)."
        )
    best_plan["description"] = kind + " " + name + " with " + best_plan["arm"] + " arm"
    return best_plan, messages