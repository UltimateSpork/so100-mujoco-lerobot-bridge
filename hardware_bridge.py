import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# Joint name in the simulator -> action key of the real arm.
SIM_TO_ACTION_KEY = {
    "Rotation": "shoulder_pan.pos",
    "Pitch": "shoulder_lift.pos",
    "Elbow": "elbow_flex.pos",
    "Wrist_Pitch": "wrist_flex.pos",
    "Wrist_Roll": "wrist_roll.pos",
    "Jaw": "gripper.pos",
}

# Direction multiplier per joint to match physical servo polarity to MuJoCo.
JOINT_SIGN = {
    "shoulder_pan.pos": -1.0,
    "shoulder_lift.pos": 1.0,
    "elbow_flex.pos": 1.0,
    "wrist_flex.pos": 1.0,
    "wrist_roll.pos": 1.0,
    "gripper.pos": 1.0,
}

# Safety: the real arm never moves further than this (degrees) from its starting pose.
MAX_OFFSET_DEG = {
    "shoulder_pan.pos": 75.0,
    "shoulder_lift.pos": 110.0,     # grasps near the reach limit need ~105
    "elbow_flex.pos": 88.0,
    "wrist_flex.pos": 75.0,
    "wrist_roll.pos": 130.0,        # START_ROLL alone is -109, the policy adds up to 18
    "gripper.pos": 45.0,
}

GRIPPER_LATCH_MAX_DEG = 10.0    # while the gripper is latched on an object, never squeeze past this
MAX_STEP_DEG = 3.0              # max change per joint per tick (this is also the speed limit)
LOG_INTERVAL_SEC = 0.5          # dry-run / telemetry file log rate

DEFAULT_PORT = os.environ.get("SO100_PORT", "COM5")
DEFAULT_ID = os.environ.get("SO100_ID", "my_awesome_follower_arm")
DEFAULT_CALIB_DIR = Path(
    os.environ.get("SO100_CALIB_DIR", r"c:\Users\shahm\Desktop\Internship SHRDC\Robot")
)


def _write_log(bridge, line):
    """Append a timestamped log line to the bridge log file."""
    logFile = bridge.get("log_file")
    if logFile is not None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        logFile.write(f"[{ts}] {line}\n")
        logFile.flush()


def get_clamped_offsets(bridge, delta_rad, grip_latched=False):
    """Compute offsets after latch cap and MAX_OFFSET_DEG limits without mutating state."""
    clampedMap = {}
    saturatedKeys = []
    for i, joint in enumerate(bridge["joint_names"]):
        key = SIM_TO_ACTION_KEY[joint]
        sign = JOINT_SIGN.get(key, 1.0)
        rawOffset = float(np.degrees(delta_rad[i])) * sign
        if key == "gripper.pos" and grip_latched:
            rawOffset = min(rawOffset, GRIPPER_LATCH_MAX_DEG)
        limit = MAX_OFFSET_DEG[key]
        clampedOffset = float(np.clip(rawOffset, -limit, limit))
        clampedMap[key] = clampedOffset
        if abs(rawOffset - clampedOffset) > 1e-6:
            saturatedKeys.append(key)
    return clampedMap, saturatedKeys


# Setup

def make_bridge(sim_joint_names, port=DEFAULT_PORT, robot_id=DEFAULT_ID, calib_dir=DEFAULT_CALIB_DIR,
                dry_run=True, run_selftest=True, step_dt=0.02, log_path="hardware_bridge.log"):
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
        "last_telemetry_log": 0.0,
        "log_path": Path(log_path) if log_path else None,
        "log_file": None,
        "connected": False,
    }


def connect(bridge):
    """Connect to the real arm (or pretend to, in dry-run), remember its starting pose, run the self-test."""
    keys = [SIM_TO_ACTION_KEY[j] for j in bridge["joint_names"]]

    if bridge["log_path"] is not None:
        bridge["log_file"] = open(bridge["log_path"], "a", encoding="utf-8")
        _write_log(bridge, f"=== Session started (port={bridge['port']}, dry_run={bridge['dry_run']}) ===")

    if bridge["dry_run"]:
        bridge["base"] = {k: 0.0 for k in keys}
    else:
        from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig
        config = SO100FollowerConfig(port=bridge["port"], id=bridge["robot_id"],
                                     calibration_dir=bridge["calib_dir"])
        bridge["robot"] = SO100Follower(config)
        bridge["robot"].connect(calibrate=False)
        obs = bridge["robot"].get_observation()
        bridge["base"] = {k: float(obs[k]) for k in keys}
        msg = f"[Bridge] Connected to {bridge['port']}. Starting pose saved: {bridge['base']}"
        print(msg)
        _write_log(bridge, msg)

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
    _write_log(bridge, "[Bridge] Disconnected.")
    if bridge["log_file"] is not None:
        bridge["log_file"].close()
        bridge["log_file"] = None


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
    _write_log(bridge, "[SelfTest] moving joints slightly...")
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
    _write_log(bridge, "[SelfTest] done")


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
        rawOffset = float(np.degrees(delta_rad[i])) * sign
        if key == "gripper.pos" and grip_latched:
            rawOffset = min(rawOffset, GRIPPER_LATCH_MAX_DEG)
        limit = MAX_OFFSET_DEG[key]
        clampedOffset = float(np.clip(rawOffset, -limit, limit))
        if abs(rawOffset) > limit * 0.85:
            limMsg = f"[LimLog] {key}: raw={rawOffset:.1f} deg, clamped={clampedOffset:.1f} deg, limit={limit:.1f} deg"
            print(limMsg)
            _write_log(bridge, limMsg)
        goal[key] = bridge["base"][key] + clampedOffset

    # Rate-limit: never jump more than MAX_STEP_DEG per tick.
    pose = {}
    for key, target in goal.items():
        diff = target - bridge["current"][key]
        pose[key] = bridge["current"][key] + float(np.clip(diff, -MAX_STEP_DEG, MAX_STEP_DEG))

    send(bridge, pose)

    now = time.monotonic()
    if now - bridge["last_telemetry_log"] >= LOG_INTERVAL_SEC:
        bridge["last_telemetry_log"] = now
        cmdOffsets = {k: round(pose[k] - bridge["base"][k], 2) for k in pose}
        measOffsets = {k: round(v, 2) for k, v in read_follower_offsets(bridge).items()}
        _write_log(bridge, f"[Telemetry] latched={grip_latched} | cmd_offset={cmdOffsets} | meas_offset={measOffsets}")


# Reading the real arm (not used yet: handy once the real arm becomes part of the training loop)

def read_follower_offsets(bridge):
    """The real arm's joints as degrees relative to its starting pose ({} in dry-run)."""
    if bridge["robot"] is None:
        return {}
    obs = bridge["robot"].get_observation()
    return {k: float(obs[k]) - bridge["base"][k] for k in bridge["base"]}