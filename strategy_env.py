"""Grasp-STRATEGY environment: one env step = one complete grasp attempt.

The policy does not move joints. It picks how to attempt the grasp:
    action = [offset_x, offset_y, roll, depth], each in [-1, 1]
        offset_x/y : where to grasp, in the OBJECT's frame (+-OFFSET_MAX metres from its footprint centre)
        roll       : wrist roll relative to ge.START_ROLL (+-ROLL_RANGE rad), i.e. which way the jaw faces
        depth      : fingertip height at closing (low .. high)
Your scripted controller (grasp_env.scripted_step) then executes that attempt on the GraspEnv physics.

After a failed attempt the arm retreats, the object is perceived again where it ended up, and the policy
chooses again. The observation contains the last HIST attempts (what was tried, how it failed, how far the
object moved), so the policy can learn "that approach missed / knocked it away -> try a different one".

An episode is at most MAX_ATTEMPTS attempts and ends on success.
Action zeros ~= your current scripted grasp (centre, fixed roll), which is the baseline to beat.
"""
import numpy as np
from gymnasium import spaces

import grasp_env as ge
import planner_actuators as pa

MAX_ATTEMPTS = 3
HIST = 2                     # how many previous attempts the policy sees
OFFSET_MAX = 0.025           # m, grasp offset range in the object frame
ROLL_RANGE = 0.8             # rad around START_ROLL (grasp_env notes roll ~ -2.7..-1.2 works; -1.9 +- 0.8)
DEPTH_LO, DEPTH_HI = -0.003, 0.015   # fingertip height above object centre when closing (m)
LIFT_HOLD_STEPS = 55         # env steps of lifting/holding before the attempt is judged
ATTEMPT_STEP_LIMIT = 330
ATTEMPT_COST = 0.1
OUTCOMES = ("empty", "knocked", "dropped")     # failure kinds (success ends the episode)
SLOT = 4 + len(OUTCOMES) + 4 + 1               # action + outcome one-hot + displacement feats + max lift


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class StrategyEnv(ge.GraspEnv):
    def __init__(self, objects=None, randomize=True, max_attempts=MAX_ATTEMPTS,
                 pos_noise=0.004, yaw_noise=0.10, action_scale=1.0):
        objects = list(objects or pa.OBJECT_SPECS)
        self.action_scale = float(action_scale)   # <1 keeps the policy close to the scripted baseline
        super().__init__(task="grasp", objects=objects, randomize=randomize, pregrasp_prob=0.0,
                         action_mode="cartesian", residual=False)
        self.catalog = list(pa.OBJECT_SPECS)          # one-hot order; retrain if you add objects
        self.max_attempts = max_attempts
        self.pos_noise, self.yaw_noise = pos_noise, yaw_noise
        self.attempt = 0
        self.history = []
        self.seen_xy = np.zeros(2)
        self.seen_yaw = 0.0
        n_obs = len(self.catalog) + 2 + 2 + 6 + 2 + HIST * SLOT
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n_obs,), dtype=np.float32)

    # ---- scene helpers -------------------------------------------------------------------------

    def _truth(self):
        body = self.data.body(self.name)
        w, x, y, z = body.xquat
        yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
        return body.xpos.copy(), yaw

    def _perceive(self):
        """What the robot 'sees': pose with camera-like noise (the executor uses this too)."""
        pos, yaw = self._truth()
        noise = self.randomize
        self.seen_xy = pos[:2] + (self.np_random.normal(0.0, self.pos_noise, 2) if noise else 0.0)
        self.seen_yaw = yaw + (float(self.np_random.normal(0.0, self.yaw_noise)) if noise else 0.0)

    def _reachable(self, xy):
        rest = pa.object_rest_z(self.name)
        old = pa.GRIPPER_PITCH_DEG
        pa.GRIPPER_PITCH_DEG = ge.GRASP_PITCH_DEG
        try:
            for dz in (0.06, ge.SCRIPT_DEPTH):
                _, err = pa.solve_ik(self.model, self.sim["scratch"], self.arm,
                                     np.array([xy[0], xy[1], rest + dz]), self.arm["seed_q"])
                if err > 0.01:
                    return False
        finally:
            pa.GRIPPER_PITCH_DEG = old
        return True

    def _sample_xy(self):
        xy = super()._sample_xy()
        for _ in range(30):
            if self._reachable(xy):
                return xy
            xy = super()._sample_xy()
        return xy

    # ---- one attempt ---------------------------------------------------------------------------

    def _low_step(self, a):
        return ge.GraspEnv.step(self, a)

    def _run_attempt(self, params):
        ox, oy, droll, ddepth = [float(v) for v in params]
        arm = self.arm
        c, s = np.cos(self.seen_yaw), np.sin(self.seen_yaw)
        off = np.array([ox, oy]) * OFFSET_MAX
        grasp_xy = self.seen_xy + np.array([c * off[0] - s * off[1], s * off[0] + c * off[1]])
        roll_goal = float(np.clip(ge.START_ROLL + droll * ROLL_RANGE, arm["q_lo"][4], arm["q_hi"][4]))
        depth = DEPTH_LO + 0.5 * (ddepth + 1.0) * (DEPTH_HI - DEPTH_LO)
        rest = pa.object_rest_z(self.name) + (depth - ge.SCRIPT_DEPTH)   # shifts hover/close/lift heights together

        state = ge.new_scripted_state()
        held_ever, max_lift, fell, info = False, 0.0, False, {}
        for i in range(ATTEMPT_STEP_LIMIT):
            tip = pa.fingertip(self.data, arm)
            prev = state["phase"]
            a = ge.scripted_step(tip, self.tip_target, grasp_xy, rest, state)
            roll_now = float(self.data.ctrl[arm["act_ids"][4]])
            if prev == "above" and state["phase"] == "down" and abs(roll_goal - roll_now) > 0.08 and i < 150:
                state["phase"], state["t"] = "above", 0          # finish turning the wrist before descending
            a[3] = np.clip((roll_goal - roll_now) / ge.ROLL_STEP, -1.0, 1.0)
            _, _, fell, _, info = self._low_step(a)
            if info["held"]:
                held_ever = True
                max_lift = max(max_lift, info["lift"])
            if fell or (state["phase"] == "lift" and state["t"] >= LIFT_HOLD_STEPS):
                break
        return {"success": bool(info.get("is_success", False)) and not fell, "fell": fell,
                "held_ever": held_ever, "max_lift": max_lift}

    def _retreat(self):
        """Open the jaw, rise straight up, turn the wrist back; objects stay where they are."""
        arm = self.arm
        rest = pa.object_rest_z(self.name)
        for phase in range(3):
            for _ in range(20 if phase == 0 else 25 if phase == 1 else 10):
                a = np.zeros(5)
                a[4] = 1.0
                roll_now = float(self.data.ctrl[arm["act_ids"][4]])
                a[3] = np.clip((ge.START_ROLL - roll_now) / ge.ROLL_STEP, -1.0, 1.0)
                if phase == 1:
                    goal_z = rest + 0.10
                    a[2] = np.clip((goal_z - self.tip_target[2]) / ge.MAX_STEP_XYZ, -1.0, 1.0)
                self._low_step(a)

    # ---- gym API -------------------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)                  # new object / pose / physics, arm at its start pose
        self.attempt = 0
        self.history = []
        self._perceive()
        return self._strategy_obs(), {"object": self.name}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0) * self.action_scale
        pos0, yaw0 = self._truth()
        res = self._run_attempt(action)
        self.attempt += 1

        reward = -ATTEMPT_COST + 0.3 * float(res["held_ever"]) * float(np.clip(res["max_lift"] / 0.08, 0.0, 1.0))
        terminated, outcome = False, None
        if res["fell"]:
            reward -= 1.0
            terminated, outcome = True, "knocked"
        elif res["success"]:
            reward += 1.5
            terminated = True
        else:
            self._retreat()
            pos1, yaw1 = self._truth()
            disp, dyaw = pos1[:2] - pos0[:2], _wrap(yaw1 - yaw0)
            if res["held_ever"] and res["max_lift"] > 0.01:
                outcome = "dropped"
            elif np.linalg.norm(disp) > 0.015 or abs(dyaw) > 0.4:
                outcome = "knocked"
            else:
                outcome = "empty"
            if pos1[2] < pa.TABLE_TOP_Z - 0.03:
                reward -= 1.0
                terminated = True
            else:
                onehot = np.zeros(len(OUTCOMES))
                onehot[OUTCOMES.index(outcome)] = 1.0
                slot = np.concatenate([action, onehot,
                                       np.clip(disp / 0.05, -1, 1), [np.sin(dyaw), np.cos(dyaw)],
                                       [res["max_lift"] / 0.08]])
                self.history.insert(0, slot)
                self.history = self.history[:HIST]
                self._perceive()

        truncated = (not terminated) and self.attempt >= self.max_attempts
        info = {"is_success": bool(res["success"]), "attempt": self.attempt, "outcome": outcome,
                "object": self.name, "distance": 0.0}
        return self._strategy_obs(), float(reward), terminated, truncated, info

    def _strategy_obs(self):
        cfg = pa.OBJECT_SPECS[self.name]
        onehot = np.zeros(len(self.catalog))
        onehot[self.catalog.index(self.name)] = 1.0
        y = self.seen_yaw
        yaw_feats = [np.sin(y), np.cos(y), np.sin(2 * y), np.cos(2 * y), np.sin(4 * y), np.cos(4 * y)]
        rel = (self.seen_xy - self.arm["base_xy"]) / 0.3
        progress = [self.attempt / self.max_attempts, (self.max_attempts - self.attempt) / self.max_attempts]
        desc = [cfg["height"] / 0.04, cfg["radius"] / 0.05]
        hist = np.zeros(HIST * SLOT)
        for k, slot in enumerate(self.history):
            hist[k * SLOT:(k + 1) * SLOT] = slot
        return np.concatenate([onehot, desc, rel, yaw_feats, progress, hist]).astype(np.float32)
