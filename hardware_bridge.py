import os
import time
from pathlib import Path

import numpy as np

JOINT_SIGN = {
    "shoulder_pan.pos": -1.0,   # set to -1.0 cause physical pan is inverted vs MuJoCo
    "shoulder_lift.pos": 1.0,
    "elbow_flex.pos": 1.0,
    "wrist_flex.pos": 1.0,
    "wrist_roll.pos": 1.0,
    "gripper.pos": 1.0,
}

# Joint name in the simulator -> action key of the real arm.
SIM_TO_ACTION_KEY = {
    "Rotation": "shoulder_pan.pos",
    "Pitch": "shoulder_lift.pos",
    "Elbow": "elbow_flex.pos",
    "Wrist_Pitch": "wrist_flex.pos",
    "Wrist_Roll": "wrist_roll.pos",
    "Jaw": "gripper.pos",
}

# Safety: the real arm never moves further than this (degrees) from its starting pose.
MAX_OFFSET_DEG = {
    "shoulder_pan.pos": 75.0,
    "shoulder_lift.pos": 85.0,
    "elbow_flex.pos": 85.0,
    "wrist_flex.pos": 75.0,
    "wrist_roll.pos": 90.0,
    "gripper.pos": 45.0,
}

GRIPPER_LATCH_MAX_DEG = 25.0    # while the gripper is latched on an object, never squeeze past this
MAX_STEP_DEG = 4.0              # max change per joint per tick (this is also the speed limit)
LOG_INTERVAL_SEC = 0.5          # dry-run print rate

DEFAULT_PORT = os.environ.get("SO100_PORT", "COM5")
DEFAULT_ID = os.environ.get("SO100_ID", "my_awesome_follower_arm")
DEFAULT_CALIB_DIR = Path(
    os.environ.get("SO100_CALIB_DIR", r"c:\Users\shahm\Desktop\Internship SHRDC\Robot")
)


# Setup

def make_bridge(sim_joint_names, port=DEFAULT_PORT, robot_id=DEFAULT_ID, calib_dir=DEFAULT_CALIB_DIR,
                dry_run=True, run_selftest=True, step_dt=0.02):
    """Create the bridge state. Nothing is connected yet."""
    return {
        "joint_names": list(sim_joint_names),
        "port": port,
        "robot_id": robot_id,
        "calib_dir": calib_dir,
        "dry_run": dry_run,
        "run_selftest": run_selftest,
        "step_dt": step_dt,          # main.py calls step_from_mujoco_delta at this interval
        "robot": None,               # the lerobot SO100Follower (None in dry-run)
        "base": {},                  # real arm's pose at connect time = "home" of the simulation
        "current": {},               # last pose we commanded
        "last_log": 0.0,
        "connected": False,
    }


def connect(bridge):
    """Connect to the real arm (or pretend to, in dry-run), remember its starting pose, run the self-test."""
    keys = [SIM_TO_ACTION_KEY[j] for j in bridge["joint_names"]]

    if bridge["dry_run"]:
        bridge["base"] = {k: 0.0 for k in keys}
        #rint(f"[Bridge] DRY-RUN ({bridge['port']}, {bridge['robot_id']}): nothing will be sent")
    else:
        from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig
        config = SO100FollowerConfig(port=bridge["port"], id=bridge["robot_id"],
                                     calibration_dir=bridge["calib_dir"])
        bridge["robot"] = SO100Follower(config)
        bridge["robot"].connect(calibrate=False)
        obs = bridge["robot"].get_observation()
        bridge["base"] = {k: float(obs[k]) for k in keys}
        print(f"[Bridge] Connected to {bridge['port']}. Starting pose saved.")

    bridge["current"] = dict(bridge["base"])
    bridge["connected"] = True

    if bridge["run_selftest"]:
        selftest(bridge)


def stop(bridge):
    """Move the real arm back to its starting pose and disconnect."""
    if not bridge["connected"]:
        return
    if bridge["robot"] is not None:
        try:
            ramp(bridge, bridge["base"], 1.2)
        finally:
            bridge["robot"].disconnect()
    bridge["connected"] = False
    print("[Bridge] Disconnected.")


# Moving the real arm

def send(bridge, pose):
    """Send one pose (dict of action key -> degrees) to the real arm, and remember it."""
    if bridge["robot"] is not None:
        bridge["robot"].send_action(pose)
    bridge["current"] = dict(pose)


def ramp(bridge, goal, duration):
    """Smoothly move from the current pose to `goal` over `duration` seconds (blocking)."""
    start = dict(bridge["current"])
    t0 = time.monotonic()
    while True:
        t = min((time.monotonic() - t0) / duration, 1.0) if duration > 0 else 1.0
        s = t * t * (3.0 - 2.0 * t)                                   # smoothstep easing
        send(bridge, {k: start[k] + s * (goal[k] - start[k]) for k in start})
        if t >= 1.0:
            return
        time.sleep(bridge["step_dt"])


def selftest(bridge, excursion_deg=12.0, duration=0.8):
    """Wiggle a few joints by a small amount and come back, to check the servos respond."""
    if bridge["dry_run"]:
        print("[SelfTest] dry-run: skipped")
        return
    print("[SelfTest] moving joints slightly...")
    base = bridge["base"]
    for key in ("shoulder_lift.pos", "elbow_flex.pos", "shoulder_pan.pos", "gripper.pos"):
        if key not in base:
            continue
        amount = min(excursion_deg, MAX_OFFSET_DEG[key])
        for sign in (1.0, -1.0, 0.0):
            goal = dict(base)
            goal[key] = base[key] + sign * amount
            ramp(bridge, goal, duration)
    print("[SelfTest] done")


def step_from_mujoco_delta(bridge, delta_rad, grip_latched=False):
    """Mirror the simulation: delta_rad is each joint's angle (rad) relative to the sim's home pose.

    Call this at roughly bridge["step_dt"] intervals. Each call moves the real arm a small step
    toward where the simulation is.
    """
    if not bridge["connected"]:
        return

    goal = {}
    for i, joint in enumerate(bridge["joint_names"]):
        key = SIM_TO_ACTION_KEY[joint]
        sign = JOINT_SIGN.get(key, 1.0)
        offset = float(np.degrees(delta_rad[i])) * sign
        if key == "gripper.pos" and grip_latched:
            offset = min(offset, GRIPPER_LATCH_MAX_DEG)
        limit = MAX_OFFSET_DEG[key]
        goal[key] = bridge["base"][key] + float(np.clip(offset, -limit, limit))

    # Rate-limit: never jump more than MAX_STEP_DEG per tick.
    pose = {}
    for key, target in goal.items():
        diff = target - bridge["current"][key]
        pose[key] = bridge["current"][key] + float(np.clip(diff, -MAX_STEP_DEG, MAX_STEP_DEG))

    send(bridge, pose)

    if bridge["dry_run"]:
        now = time.monotonic()
        if now - bridge["last_log"] >= LOG_INTERVAL_SEC:
            bridge["last_log"] = now
            summary = ", ".join(f"{k}={v:.1f}" for k, v in pose.items())
            #print(f"[Bridge Dry-Run] latched={grip_latched} | {summary}")


# Reading the real arm (not used yet: handy once the real arm becomes part of the training loop)

def read_follower_offsets(bridge):
    """The real arm's joints as degrees relative to its starting pose ({} in dry-run)."""
    if bridge["robot"] is None:
        return {}
    obs = bridge["robot"].get_observation()
    return {k: float(obs[k]) - bridge["base"][k] for k in bridge["base"]}
