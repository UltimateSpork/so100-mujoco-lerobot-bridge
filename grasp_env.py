"""Gymnasium environment: a single SO-100 arm learns to reach and pick up an object in MuJoCo.

Reuses your scene (main.make_simulation), actuator map and helpers from planner_actuators.
Gymnasium requires a class, so this is the one place the project has one; everything inside
is plain function calls into your existing code.

Tasks
    "reach"  move the fingertip to the object (easy; train this first)
    "grasp"  pick the object up and lift it 4 cm (train this second, starting from the reach policy)

Action modes
    "cartesian" (default)  action = [dx, dy, dz, wrist_roll, jaw], each in [-1, 1].
                           The fingertip target moves by up to MAX_STEP_XYZ per step and a few
                           inverse-kinematics iterations (same solver idea as planner_actuators.solve_ik,
                           including the "keep the gripper pitched" term) turn it into joint targets.
                           "Lift" is simply dz > 0, so the policy no longer has to coordinate five joints.
    "joint"                action = change of each of the 6 joint targets (the original version).
                           Models trained in this mode only work with --action-mode joint.

Residual mode (residual=True, cartesian grasp only)
    The hand-written controller (scripted_action, at the bottom of this file) does the grasp, and the policy's
    action is only a small correction added on top: executed = scripted + RESIDUAL_SCALE * policy action.
    The policy also sees which phase the script is in (above / down / close / lift).
    The learner can only improve on the script (for example by fine-tuning the wrist roll for the object's
    rotation), and cannot get stuck never discovering how to lift.

Physical properties are re-randomised at every reset (see RANDOMIZATION) so the policy
cannot rely on one exact set of friction/mass/motor numbers.
"""
import io
import os
from contextlib import redirect_stdout

os.environ["VISION_BACKEND"] = "off"        # RL uses ground truth; no camera, no VLM

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

import planner_actuators as pa

SUBSTEPS = 25            # physics steps per env step: 25 * 0.002 s = 20 Hz control
DELTA_FRAC = 0.02        # joint mode: max target change per step, as a fraction of each actuator's range
REACH_MIN, REACH_MAX = 0.20, 0.30     # objects spawn this far from the arm's base (m); adjust to your arm
REACH_SUCCESS = 0.02     # "reach" counts as done when the fingertip is this close (m)
LIFT_NEEDED = 0.04       # "grasp" counts as done when the object is this far off the table (m)
NEAR = 0.05              # object must be this close to the fingertip to count as held (m)
PREGRASP_PROB = 0.5      # in "grasp" episodes, this fraction starts with the fingertip just above the object
SCRIPT_TOL_HOVER = 0.015   # the hover point doesn't need to be precise
SCRIPT_TOL_DOWN = 0.010
GRASP_PITCH_DEG = -75.0
# Cartesian mode
MAX_STEP_XYZ = 0.004     # fingertip target moves at most this far per step (m) = 0.08 m/s at 20 Hz.
                         # Faster lifts (0.24 m/s) threw the block out of the jaw in testing.
JAW_FRAC_CART = 0.05     # jaw target moves at most this fraction of its range per step
ROLL_STEP = 0.15         # wrist roll target moves at most this many radians per step
START_ROLL = -1.9        # wrist roll at the start of an episode (+- noise). Around 0 the jaw body lands on the object;
                         # roughly -2.7..-1.2 and +1.8..+2.7 work in testing.
IK_ITERS = 4             # IK iterations per step (warm-started, so a few are enough)
TIP_Z_MIN = pa.TABLE_TOP_Z + 0.012    # never command the fingertip into the table
TIP_Z_MAX = pa.TABLE_TOP_Z + 0.25
TIP_R_MIN, TIP_R_MAX = 0.05, 0.30     # fingertip target stays between these distances from the arm's base (m)

# Residual mode
RESIDUAL_SCALE = np.array([0.3, 0.3, 0.3, 0.0, 0.3])    # how much the policy can change each action (x, y, z, -, jaw)
ROLL_OFFSET_MAX = 0.4    # residual roll is not a nudge but an offset: wrist roll = start roll + this * (smoothed) action, in rad.
                         # It is frozen once the jaw starts closing (wobbling the wrist while gripping drops the object).
ROLL_SMOOTH = 0.2        # how fast the roll offset follows the policy output (1 = instantly)
PHASES = ("above", "down", "close", "lift")

# Each value is multiplied by a number drawn uniformly from (low, high) at every reset. Starting guesses.
RANDOMIZATION = {
    "object_friction": (0.6, 1.5),    # sliding friction of the object
    "object_mass": (0.7, 1.4),
    "gripper_friction": (0.7, 1.3),   # friction of all geoms on the arm
    "actuator_gain": (0.85, 1.15),    # motor stiffness, per joint
    "joint_damping": (0.7, 1.4),
}


class GraspEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task="reach", objects=("red_block",), randomize=True, max_steps=None,
                 pregrasp_prob=PREGRASP_PROB, action_mode="cartesian", residual=False):
        super().__init__()
        assert task in ("reach", "grasp")
        assert action_mode in ("cartesian", "joint")
        assert not residual or (action_mode == "cartesian" and task == "grasp"), "residual needs cartesian grasp"
        self.residual = residual
        self.task = task
        self.pregrasp_prob = pregrasp_prob
        self.action_mode = action_mode
        self.objects = list(objects)
        self.randomize = randomize
        self.max_steps = max_steps or (250 if action_mode == "cartesian" else 150)

        with redirect_stdout(io.StringIO()):
            model, data, sim = m.make_simulation()
        self.model, self.data, self.sim = model, data, sim
        self.amap = sim["amap"]
        self.side = pa.SIDES[0]
        self.arm = self.amap[self.side]
        self.dt = SUBSTEPS * model.opt.timestep

        arm = self.arm
        self.act_idx = np.append(arm["act_ids"], arm["grip_act"])           # the 6 actuators we drive
        lo, hi = self.amap["lo"][self.act_idx], self.amap["hi"][self.act_idx]
        self.delta = DELTA_FRAC * (hi - lo)                                 # joint mode step sizes
        self.jaw_delta = JAW_FRAC_CART * float(hi[-1] - lo[-1])             # cartesian mode jaw step
        jaw_joint = model.actuator_trnid[arm["grip_act"], 0]
        self.jaw_dof = int(model.jnt_dofadr[jaw_joint])
        self.dof_idx = np.append(arm["dof_adr"], self.jaw_dof)

        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        self.tip_target = np.zeros(3)

        # Everything randomisation touches, so each reset can start from the nominal values.
        self.arm_geoms = [g for g in range(model.ngeom)
                          if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or "")
                          .startswith(self.side + "/")]
        self.nominal = {
            "friction": model.geom_friction.copy(), "mass": model.body_mass.copy(),
            "inertia": model.body_inertia.copy(), "damping": model.dof_damping.copy(),
            "gain": model.actuator_gainprm.copy(), "bias": model.actuator_biasprm.copy(),
        }

        action_dim = 5 if action_mode == "cartesian" else 6
        self.obs_dim = (40 if residual else 36) if action_mode == "cartesian" else 29
        self.action_space = spaces.Box(-1.0, 1.0, shape=(action_dim,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self.obs_dim,), dtype=np.float32)
        self.name = self.objects[0]
        self.steps = 0
        self.script = None
        self.roll_base = 0.0
        self.roll_offset = 0.0

    # Randomisation

    def _scale(self, key):
        return float(self.np_random.uniform(*RANDOMIZATION[key]))

    def _randomize_physics(self):
        mdl, nom = self.model, self.nominal
        mdl.geom_friction[:] = nom["friction"]
        mdl.body_mass[:] = nom["mass"]
        mdl.body_inertia[:] = nom["inertia"]
        mdl.dof_damping[:] = nom["damping"]
        mdl.actuator_gainprm[:] = nom["gain"]
        mdl.actuator_biasprm[:] = nom["bias"]
        if not self.randomize:
            return

        body = mdl.body(self.name)
        g0, count = int(body.geomadr[0]), int(body.geomnum[0])
        mdl.geom_friction[g0:g0 + count, 0] = nom["friction"][g0:g0 + count, 0] * self._scale("object_friction")
        s = self._scale("object_mass")
        mdl.body_mass[body.id] = nom["mass"][body.id] * s
        mdl.body_inertia[body.id] = nom["inertia"][body.id] * s            # keep inertia consistent with mass

        s = self._scale("gripper_friction")
        mdl.geom_friction[self.arm_geoms, 0] = nom["friction"][self.arm_geoms, 0] * s

        for a in self.act_idx:                                            # position actuator: kp is in both fields
            s = self._scale("actuator_gain")
            mdl.actuator_gainprm[a, 0] = nom["gain"][a, 0] * s
            mdl.actuator_biasprm[a, 1] = nom["bias"][a, 1] * s
        mdl.dof_damping[self.dof_idx] = nom["damping"][self.dof_idx] * self._scale("joint_damping")
        mujoco.mj_setConst(mdl, self.data)                                # refresh quantities derived from mass

    def _sample_xy(self):
        rng, base = self.np_random, self.arm["base_xy"]
        radius = pa.OBJECT_SPECS[self.name]["radius"]
        for _ in range(200):
            xy = np.array([rng.uniform(*pa.SPAWN_X), pa.TABLE_CENTER_XY[1] + rng.uniform(*pa.SPAWN_DY)])
            if not (REACH_MIN <= np.linalg.norm(xy - base) <= REACH_MAX):
                continue
            if pa.dist_to_bin(xy) < pa.BIN_RADIUS + radius + pa.MIN_BIN_GAP:
                continue
            return xy
        return base + np.array([-0.17 if base[0] > 0 else 0.17, 0.0])      # fallback: straight in front of the arm

    # Cartesian control

    def _clip_tip_target(self, target):
        base = self.arm["base_xy"]
        offset = target[:2] - base
        r = float(np.linalg.norm(offset))
        if r < 1e-9:
            offset, r = np.array([-1.0, 0.0]) if base[0] > 0 else np.array([1.0, 0.0]), 1.0
        r_clipped = float(np.clip(r, TIP_R_MIN, TIP_R_MAX))
        xy = base + offset / r * r_clipped
        return np.array([xy[0], xy[1], float(np.clip(target[2], TIP_Z_MIN, TIP_Z_MAX))])

    def _ik_joints(self, target, roll):
        """A few damped-least-squares IK iterations from the current joint targets.

        The wrist roll is held at `roll` (the policy controls it directly, to line the jaw up with the object);
        the other four joints place the fingertip and keep the gripper pitched. Returns those four angles.
        """
        model, scratch, arm = self.model, self.sim["scratch"], self.arm
        q = np.clip(self.data.ctrl[arm["act_ids"]], arm["q_lo"], arm["q_hi"])
        q[4] = roll
        dofs = arm["dof_adr"][:4]
        pitch = np.radians(GRASP_PITCH_DEG)
        for _ in range(IK_ITERS):
            scratch.qpos[arm["qpos_adr"]] = q
            mujoco.mj_kinematics(model, scratch)
            mujoco.mj_comPos(model, scratch)
            rotation = scratch.xmat[arm["ee_body"]].reshape(3, 3)
            r = rotation @ arm["tip_local"]
            pos_error = target - (scratch.xpos[arm["ee_body"]] + r)

            forward = rotation @ arm["forward_local"]                      # keep the gripper pitched, like solve_ik
            flat = np.array([forward[0], forward[1], 0.0])
            norm = np.linalg.norm(flat)
            if norm > 1e-6:
                wanted = np.append(np.cos(pitch) * flat[:2] / norm, np.sin(pitch))
                level_error = np.cross(forward, wanted)
            else:
                level_error = np.zeros(3)

            mujoco.mj_jacBody(model, scratch, self._jacp, self._jacr, arm["ee_body"])
            J_rot = self._jacr[:, dofs]
            J_pos = self._jacp[:, dofs] - pa.skew(r) @ J_rot
            J = np.vstack([J_pos, pa.LEVEL_WEIGHT * J_rot])
            e = np.concatenate([pos_error, pa.LEVEL_WEIGHT * level_error])
            J_pinv = J.T @ np.linalg.inv(J @ J.T + 0.04 ** 2 * np.eye(6))
            dq = J_pinv @ e + (np.eye(4) - J_pinv @ J) @ (0.15 * (arm["seed_q"][:4] - q[:4]))
            step = np.linalg.norm(dq)
            if step > 0.25:
                dq = dq * (0.25 / step)
            q[:4] = np.clip(q[:4] + dq, arm["q_lo"][:4], arm["q_hi"][:4])
        return q[:4]

    # Gym API

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.name = self.objects[int(self.np_random.integers(len(self.objects)))]
        self._randomize_physics()

        model, data, arm = self.model, self.data, self.arm
        mujoco.mj_resetData(model, data)                                  # clears time and the solver's warm-start memory too
        for other in pa.OBJECT_SPECS:
            m.park_object(self.sim, other)
        m.reset_arms(model, data, self.amap)                              # everything at home, zero velocity

        xy = self._sample_xy()
        m.place_object(self.sim, self.name, xy, float(self.np_random.uniform(-np.pi, np.pi)))

        q0 = arm["seed_q"] + self.np_random.normal(0.0, 0.05, size=len(arm["seed_q"]))
        q0 = np.clip(q0, arm["q_lo"], arm["q_hi"])                        # default: upright, slightly different each time
        if self.action_mode == "cartesian":
            q0[4] = START_ROLL + self.np_random.normal(0.0, 0.15)
        if self.task == "grasp" and self.np_random.random() < self.pregrasp_prob:
            # Curriculum: start with the fingertip ~1.5 cm above the object, jaw open, so the policy
            # practises "lower, close, lift" often instead of almost never.
            jitter = self.np_random.uniform(-0.01, 0.01, size=2)
            tip_target = np.array([xy[0] + jitter[0], xy[1] + jitter[1], pa.object_rest_z(self.name) + 0.035])
            old_pitch = pa.GRIPPER_PITCH_DEG
            pa.GRIPPER_PITCH_DEG = GRASP_PITCH_DEG
            try:
                q_hover, err = pa.solve_ik(model, self.sim["scratch"], arm, tip_target, arm["seed_q"])
            finally:
                pa.GRIPPER_PITCH_DEG = old_pitch
            if err < 0.015:
                roll = q0[4]
                q0 = np.clip(q_hover, arm["q_lo"], arm["q_hi"])
                if self.action_mode == "cartesian":
                    q0[4] = roll

        jaw_open = self.amap["hi"][arm["grip_act"]]
        data.qpos[arm["qpos_adr"]] = q0
        data.qpos[arm["grip_qpos_adr"]] = jaw_open
        data.ctrl[arm["act_ids"]] = q0
        data.ctrl[arm["grip_act"]] = jaw_open
        mujoco.mj_forward(model, data)
        for _ in range(50):                                               # let everything settle
            mujoco.mj_step(model, data)

        self.tip_target = pa.fingertip(data, arm).copy()                  # cartesian mode integrates from here
        self.script = new_scripted_state()
        self.roll_base = float(data.ctrl[arm["act_ids"][4]])           # residual roll offsets are measured from here
        self.roll_offset = 0.0
        self.steps = 0
        return self._obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        policy_action = action
        data, arm = self.data, self.arm
        if self.residual:
            approaching = self.script["phase"] in ("above", "down")           # roll is only adjustable until the jaw starts closing
            action = scripted_action(self, self.script) + RESIDUAL_SCALE * action
            if approaching:
                self.roll_offset += ROLL_SMOOTH * (ROLL_OFFSET_MAX * policy_action[3] - self.roll_offset)
            roll_goal = np.clip(self.roll_base + self.roll_offset, arm["q_lo"][4], arm["q_hi"][4])
            action[3] = (roll_goal - data.ctrl[arm["act_ids"][4]]) / ROLL_STEP
            action = np.clip(action, -1.0, 1.0)
        ctrl = data.ctrl.copy()
        if self.action_mode == "cartesian":
            self.tip_target = self._clip_tip_target(self.tip_target + action[:3] * MAX_STEP_XYZ)
            roll_id = arm["act_ids"][4]
            roll = float(np.clip(ctrl[roll_id] + action[3] * ROLL_STEP, arm["q_lo"][4], arm["q_hi"][4]))
            ctrl[roll_id] = roll
            ctrl[arm["act_ids"][:4]] = self._ik_joints(self.tip_target, roll)
            ctrl[arm["grip_act"]] += action[4] * self.jaw_delta
        else:
            ctrl[self.act_idx] += action * self.delta
        data.ctrl[:] = pa.clamp_ctrl(self.amap, ctrl)
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, data)
        self.steps += 1

        tip = pa.fingertip(data, arm)
        obj = data.body(self.name).xpos.copy()
        dist = float(np.linalg.norm(tip - obj))
        lift = float(obj[2] - pa.object_rest_z(self.name))
        reach = 1.0 - np.tanh(10.0 * dist)                                 # 0 far away, ~0.8 at 2 cm

        held = False
        if self.task == "reach":
            success = dist < REACH_SUCCESS
            reward = reach + (1.0 if success else 0.0)
        else:
            # "Held" = gripper sensors say something is between the fingers AND the object is at the fingertip.
            held = bool(dist < NEAR and pa.gripper_holding(data, self.amap, self.side))
            lift_frac = float(np.clip(lift / 0.08, 0.0, 1.0)) if held else 0.0
            success = bool(held and lift > LIFT_NEEDED)
            # How far the jaw is commanded closed (0 = open, 1 = closed), rewarded only when the object is at the fingertip.
            lo_j, hi_j = self.amap["lo"][arm["grip_act"]], self.amap["hi"][arm["grip_act"]]
            closed = float((hi_j - data.ctrl[arm["grip_act"]]) / (hi_j - lo_j))
            close_bonus = closed if dist < 0.03 else 0.0
            reward = reach + 0.5 * close_bonus + 1.0 * float(held) + 5.0 * lift_frac
        reward -= 0.005 * float(np.sum(policy_action ** 2))                # prefer small corrections / smooth motions

        fell = bool(obj[2] < pa.TABLE_TOP_Z - 0.03)                        # knocked off the table
        if fell:
            reward -= 2.0
        truncated = self.steps >= self.max_steps
        info = {"is_success": bool(success), "distance": dist, "object": self.name,
                "held": bool(held), "lift": lift}
        return self._obs(), float(reward), fell, truncated, info

    def _obs(self):
        data, arm = self.data, self.arm
        q = np.append(data.qpos[arm["qpos_adr"]], data.qpos[arm["grip_qpos_adr"]])
        qd = data.qvel[self.dof_idx] * 0.1
        lo, hi = self.amap["lo"][self.act_idx], self.amap["hi"][self.act_idx]
        targets = 2.0 * (data.ctrl[self.act_idx] - lo) / (hi - lo) - 1.0
        tip = pa.fingertip(data, arm)
        obj = data.body(self.name).xpos
        held = float(pa.gripper_holding(data, self.amap, self.side))
        lift = float(obj[2] - pa.object_rest_z(self.name))
        parts = [q, qd, targets, tip, obj, obj - tip, [held, lift]]
        if self.action_mode == "cartesian":
            parts.append(self.tip_target - tip)                            # how far the commanded fingertip leads the real one
            w, x, y, z = data.body(self.name).xquat
            yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            # Object rotation about the vertical. The 4x versions repeat every 90 degrees (a cube looks the same).
            parts.append([np.sin(yaw), np.cos(yaw), np.sin(4 * yaw), np.cos(4 * yaw)])
        if self.residual:
            parts.append([float(self.script["phase"] == p) for p in PHASES])      # which step of the script we are in
        return np.concatenate(parts).astype(np.float32)


# Hand-written demonstrator (used to seed SAC's replay memory, and as a baseline to beat)

SCRIPT_DEPTH = 0.005    # scripted grasp: fingertip height above the object's centre when closing (m)
SCRIPT_LIFT_SPEED = 1.0  # scripted grasp: fraction of the maximum lift speed

import main as m


def new_scripted_state():
    return {"phase": "above", "t": 0}


def scripted_step(tip, tip_target, obj_xy, rest, state):
    """The scripted grasp as a pure function (no env access), shared by the env and the live sim."""
    state["t"] += 1
    phase = state["phase"]
    action = np.zeros(5)

    if phase in ("above", "down"):
        goal = np.array([obj_xy[0], obj_xy[1], rest + (0.06 if phase == "above" else SCRIPT_DEPTH)])
        action[:3] = np.clip((goal - tip_target) / MAX_STEP_XYZ, -1.0, 1.0)
        action[4] = 1.0                                                    # jaw open
        limit = 110 if phase == "above" else 50
        tol = SCRIPT_TOL_HOVER if phase == "above" else SCRIPT_TOL_DOWN
        if np.linalg.norm(tip - goal) < tol or state["t"] > limit:
            state["phase"], state["t"] = ("down" if phase == "above" else "close"), 0
            if state["phase"] == "close":
                state["hold"] = tip_target.copy()                          # remember where the grasp happens
    elif phase == "close":
        action[:3] = np.clip((state["hold"] - tip_target) / MAX_STEP_XYZ, -1.0, 1.0)
        action[4] = -1.0
        if state["t"] >= 25:
            state["phase"], state["t"] = "lift", 0
    else:                                                                  # lift straight up, then hold still
        action[:2] = np.clip((state["hold"][:2] - tip_target[:2]) / MAX_STEP_XYZ, -1.0, 1.0)
        action[4] = -1.0
        if tip[2] < rest + 0.12 and "top" not in state:
            action[2] = SCRIPT_LIFT_SPEED
        else:
            state.setdefault("top", float(tip_target[2]))
            action[2] = np.clip((state["top"] - tip_target[2]) / MAX_STEP_XYZ, -1.0, 1.0)
    return action

def scripted_action(env, state, noise=0.0):
    """Hover above the object, descend, close the jaw, lift, then hold still (ground-truth object position)."""
    obj = env.data.body(env.name).xpos
    action = scripted_step(pa.fingertip(env.data, env.arm), env.tip_target, obj[:2],
                           pa.object_rest_z(env.name), state)
    if noise > 0:
        action[:3] += env.np_random.normal(0.0, noise, size=3)        # movement noise only: roll noise hurts grasps
    return np.clip(action, -1.0, 1.0)