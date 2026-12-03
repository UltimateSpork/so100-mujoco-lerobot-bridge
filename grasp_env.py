"""Gymnasium environment: a single SO-100 arm learns to reach and pick up an object in MuJoCo.

Reuses your scene (main.make_simulation), actuator map and helpers from planner_actuators.
Gymnasium requires a class, so this is the one place the project has one; everything inside
is plain function calls into your existing code.

Tasks
    "reach"  move the fingertip to the object (easy; train this first)
    "grasp"  pick the object up and lift it 4 cm (train this second, starting from the reach policy)

Action (6)       change of each joint target this step, in [-1, 1] (scaled to a small fraction of the joint range)
Observation (29) joint angles, joint speeds, current targets, fingertip xyz, object xyz,
                 object minus fingertip, "gripper is holding something" flag, object lift height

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

import main as m
import planner_actuators as pa

SUBSTEPS = 25            # physics steps per env step: 25 * 0.002 s = 20 Hz control
DELTA_FRAC = 0.02        # max target change per step, as a fraction of each actuator's range
REACH_MIN, REACH_MAX = 0.10, 0.25     # objects spawn this far from the arm's base (m); adjust to your arm
REACH_SUCCESS = 0.02     # "reach" counts as done when the fingertip is this close (m)
LIFT_NEEDED = 0.04       # "grasp" counts as done when the object is this far off the table (m)
NEAR = 0.05              # object must be this close to the fingertip to count as held (m)
OBS_DIM = 29
PREGRASP_PROB = 0.5      # in "grasp" episodes, this fraction starts with the fingertip just above the object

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

    def __init__(self, task="reach", objects=("red_block",), randomize=True, max_steps=150,
                 pregrasp_prob=PREGRASP_PROB):
        super().__init__()
        assert task in ("reach", "grasp")
        self.task = task
        self.pregrasp_prob = pregrasp_prob
        self.objects = list(objects)
        self.randomize = randomize
        self.max_steps = max_steps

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
        self.delta = DELTA_FRAC * (hi - lo)
        jaw_joint = model.actuator_trnid[arm["grip_act"], 0]
        self.jaw_dof = int(model.jnt_dofadr[jaw_joint])
        self.dof_idx = np.append(arm["dof_adr"], self.jaw_dof)

        # Everything randomisation touches, so each reset can start from the nominal values.
        self.arm_geoms = [g for g in range(model.ngeom)
                          if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or "")
                          .startswith(self.side + "/")]
        self.nominal = {
            "friction": model.geom_friction.copy(), "mass": model.body_mass.copy(),
            "inertia": model.body_inertia.copy(), "damping": model.dof_damping.copy(),
            "gain": model.actuator_gainprm.copy(), "bias": model.actuator_biasprm.copy(),
        }

        self.action_space = spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.name = self.objects[0]
        self.steps = 0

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

    # Gym API

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.name = self.objects[int(self.np_random.integers(len(self.objects)))]
        self._randomize_physics()

        model, data, arm = self.model, self.data, self.arm
        for other in pa.OBJECT_SPECS:
            m.park_object(self.sim, other)
        m.reset_arms(model, data, self.amap)                              # everything at home, zero velocity

        xy = self._sample_xy()
        m.place_object(self.sim, self.name, xy, float(self.np_random.uniform(-np.pi, np.pi)))

        q0 = arm["seed_q"] + self.np_random.normal(0.0, 0.05, size=len(arm["seed_q"]))
        q0 = np.clip(q0, arm["q_lo"], arm["q_hi"])                        # default: upright, slightly different each time
        if self.task == "grasp" and self.np_random.random() < self.pregrasp_prob:
            # Curriculum: start with the fingertip ~1.5 cm above the object, jaw open, so the policy
            # practises "lower, close, lift" often instead of almost never.
            jitter = self.np_random.uniform(-0.01, 0.01, size=2)
            tip_target = np.array([xy[0] + jitter[0], xy[1] + jitter[1], pa.object_rest_z(self.name) + 0.035])
            q_hover, err = pa.solve_ik(model, self.sim["scratch"], arm, tip_target, arm["seed_q"])
            if err < 0.015:
                q0 = np.clip(q_hover, arm["q_lo"], arm["q_hi"])

        jaw_open = self.amap["hi"][arm["grip_act"]]
        data.qpos[arm["qpos_adr"]] = q0
        data.qpos[arm["grip_qpos_adr"]] = jaw_open
        data.ctrl[arm["act_ids"]] = q0
        data.ctrl[arm["grip_act"]] = jaw_open
        mujoco.mj_forward(model, data)
        for _ in range(50):                                               # let everything settle
            mujoco.mj_step(model, data)

        self.steps = 0
        return self._obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        data = self.data
        ctrl = data.ctrl.copy()
        ctrl[self.act_idx] += action * self.delta
        data.ctrl[:] = pa.clamp_ctrl(self.amap, ctrl)
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, data)
        self.steps += 1

        tip = pa.fingertip(data, self.arm)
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
            lo_j, hi_j = self.amap["lo"][self.arm["grip_act"]], self.amap["hi"][self.arm["grip_act"]]
            closed = float((hi_j - data.ctrl[self.arm["grip_act"]]) / (hi_j - lo_j))
            close_bonus = closed if dist < 0.03 else 0.0
            reward = reach + 0.5 * close_bonus + 1.0 * float(held) + 5.0 * lift_frac
        reward -= 0.005 * float(np.sum(action ** 2))                       # prefer smooth, small motions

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
        return np.concatenate([q, qd, targets, tip, obj, obj - tip, [held, lift]]).astype(np.float32)
