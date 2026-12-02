import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import ollama
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

DEFAULT_PORT = os.environ.get("SO100_PORT", "COM5")
DEFAULT_ROBOT_ID = os.environ.get("SO100_ID", "my_awesome_follower_arm")
DEFAULT_CALIB_DIR = Path(
    os.environ.get("SO100_CALIB_DIR", r"c:\Users\shahm\Desktop\Internship SHRDC\Robot")
)

SIM_TO_ACTION_KEY = {
    "Rotation": "shoulder_pan.pos",
    "Pitch": "shoulder_lift.pos",
    "Elbow": "elbow_flex.pos",
    "Wrist_Pitch": "wrist_flex.pos",
    "Wrist_Roll": "wrist_roll.pos",
    "Jaw": "gripper.pos",
}

MAX_OFFSET_DEG = {
    "shoulder_pan.pos": 75.0,
    "shoulder_lift.pos": 85.0,
    "elbow_flex.pos": 85.0,
    "wrist_flex.pos": 75.0,
    "wrist_roll.pos": 90.0,
    "gripper.pos": 45.0,
}


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


@dataclass
class FollowerBridgeConfig:
    port: str = DEFAULT_PORT
    robot_id: str = DEFAULT_ROBOT_ID
    calibration_dir: Path = DEFAULT_CALIB_DIR
    step_dt: float = 0.02
    startup_ramp_sec: float = 1.5
    max_delta_per_tick: float = 4.0
    dry_run: bool = True
    run_preemptive_check: bool = True
    preemptive_excursion_deg: float = 12.0
    preemptive_duration_sec: float = 0.8
    log_interval_sec: float = 0.5
    ollama_model: str = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
    signs: dict[str, float] = field(
        default_factory=lambda: {k: 1.0 for k in SIM_TO_ACTION_KEY}
    )


class SO100FollowerBridge:
    """Bridges MuJoCo joint targets (or Ollama-generated poses) to SO100Follower."""

    def __init__(self, sim_joint_names: list[str], config: FollowerBridgeConfig | None = None):
        self.sim_joint_names = list(sim_joint_names)
        self.cfg = config or FollowerBridgeConfig()
        self.robot: SO100Follower | None = None
        self.base_pos: dict[str, float] = {}
        self.current_pos: dict[str, float] = {}
        self._startup_start: float | None = None
        self._last_log_time: float = 0.0
        self._connected = False

    def connect(self) -> None:
        keys = [SIM_TO_ACTION_KEY.get(j, f"{j}.pos") for j in self.sim_joint_names]
        self.base_pos = {k: 0.0 for k in keys}
        self.current_pos = dict(self.base_pos)

        if self.cfg.dry_run:
            self._connected = True
            self._startup_start = time.monotonic()
            print(f"[FollowerBridge] DRY-RUN on {self.cfg.port} ({self.cfg.robot_id})")
            if self.cfg.run_preemptive_check:
                self.run_preemptive_check(
                    excursion_deg=self.cfg.preemptive_excursion_deg,
                    duration_sec=self.cfg.preemptive_duration_sec,
                )
            return

        follower_cfg = SO100FollowerConfig(
            port=self.cfg.port,
            id=self.cfg.robot_id,
            calibration_dir=self.cfg.calibration_dir,
        )
        self.robot = SO100Follower(follower_cfg)
        self.robot.connect(calibrate=False)
        obs = self.robot.get_observation()
        self.base_pos = {k: float(obs[k]) for k in obs if k.endswith(".pos")}
        self.current_pos = dict(self.base_pos)
        self._connected = True
        print(f"[FollowerBridge] Connected to {self.cfg.port}. Base pose captured.")

        if self.cfg.run_preemptive_check:
            ok = self.run_preemptive_check(
                excursion_deg=self.cfg.preemptive_excursion_deg,
                duration_sec=self.cfg.preemptive_duration_sec,
            )
            if not ok:
                print("[FollowerBridge] Warning: preemptive check reported an issue.")

        self._startup_start = time.monotonic()

    def run_preemptive_check(
        self,
        excursion_deg: float = 12.0,
        duration_sec: float = 0.8,
    ) -> bool:
        """Gently move key joints around base_pos to verify servo response and return to base_pos."""
        if not self._connected:
            print("[SelfTest] Bridge is not connected.")
            return False

        if self.cfg.dry_run:
            print(
                f"[SelfTest] Dry-run check: would test +/-{excursion_deg:.1f} deg "
                f"over {duration_sec:.1f}s per joint and return to base pose."
            )
            return True

        assert self.robot is not None
        test_keys = [
            k
            for k in ("shoulder_lift.pos", "elbow_flex.pos", "shoulder_pan.pos", "gripper.pos")
            if k in self.base_pos
        ]
        if not test_keys:
            print("[SelfTest] No .pos joint keys available in base_pos.")
            return False

        print("[SelfTest] Starting preemptive arm check...")
        try:
            for key in test_keys:
                lim = min(abs(excursion_deg), MAX_OFFSET_DEG.get(key, excursion_deg))
                for sign in (1.0, -1.0, 0.0):
                    target = dict(self.base_pos)
                    target[key] = self.base_pos[key] + sign * lim
                    self._ramp_pose(self.current_pos, target, duration_sec)
                    self.current_pos = dict(target)
                    time.sleep(0.15)

            self._ramp_pose(self.current_pos, self.base_pos, duration_sec)
            self.current_pos = dict(self.base_pos)
            print("[SelfTest] Passed and returned to base pose.")
            return True
        except Exception as exc:
            print(f"[SelfTest] Failed during motion check: {exc}")
            return False

    def _clamp_offsets(self, offsets: dict[str, float]) -> dict[str, float]:
        safe = {}
        for k, val in offsets.items():
            if k not in self.base_pos:
                continue
            lim = MAX_OFFSET_DEG.get(k, 45.0)
            safe[k] = float(np.clip(val, -lim, lim))
        return safe

    def _step_toward(self, goal_pos: dict[str, float]) -> dict[str, float]:
        next_pos = dict(self.current_pos)
        for k, target_val in goal_pos.items():
            if k not in next_pos:
                continue
            diff = target_val - next_pos[k]
            step = float(np.clip(diff, -self.cfg.max_delta_per_tick, self.cfg.max_delta_per_tick))
            next_pos[k] = next_pos[k] + step
        self.current_pos = next_pos
        return next_pos

    def step_from_mujoco_delta(self, delta_rad: np.ndarray, grip_latched: bool = False) -> None:
        """Map MuJoCo joint angle deltas (rad from home) -> follower action dict."""
        if not self._connected:
            return

        raw_offsets: dict[str, float] = {}
        for i, sim_name in enumerate(self.sim_joint_names):
            key = SIM_TO_ACTION_KEY.get(sim_name, f"{sim_name}.pos")
            sign = self.cfg.signs.get(sim_name, 1.0)
            raw_offsets[key] = sign * float(np.degrees(delta_rad[i]))

        if grip_latched and "gripper.pos" in raw_offsets:
            raw_offsets["gripper.pos"] = min(raw_offsets["gripper.pos"], 25.0)

        safe_offsets = self._clamp_offsets(raw_offsets)
        goal_pos = {
            k: self.base_pos[k] + safe_offsets.get(k, 0.0)
            for k in self.base_pos
        }

        if self._startup_start is not None and self.cfg.startup_ramp_sec > 0:
            elapsed = time.monotonic() - self._startup_start
            if elapsed < self.cfg.startup_ramp_sec:
                alpha = smoothstep(elapsed / self.cfg.startup_ramp_sec)
                goal_pos = {
                    k: self.current_pos[k] + alpha * (goal_pos[k] - self.current_pos[k])
                    for k in self.current_pos
                }

        action = self._step_toward(goal_pos)
        if self.cfg.dry_run:
            now = time.monotonic()
            if now - self._last_log_time >= self.cfg.log_interval_sec:
                self._last_log_time = now
                summary = ", ".join(f"{k}={v:.2f}" for k, v in action.items())
                print(f"[Follower Dry-Run] latched={grip_latched} | {summary}")
            return

        assert self.robot is not None
        self.robot.send_action(action)

    def execute_pose_sequence(self, poses: list[dict]) -> None:
        """Run smoothstep-ramped poses like Stand up / Snip / Snap / Pan."""
        if not self._connected:
            return
        for pose in poses:
            safe_offsets = self._clamp_offsets(pose.get("offsets", {}))
            target_pos = {
                k: self.base_pos[k] + safe_offsets.get(k, 0.0)
                for k in self.base_pos
            }
            move_sec = float(pose.get("move_duration", 1.0))
            hold_sec = float(pose.get("hold", 0.5))
            print(f"[FollowerBridge] Moving to: {pose.get('name', 'pose')}")
            self._ramp_pose(self.current_pos, target_pos, move_sec)
            self.current_pos = dict(target_pos)
            self._hold_pose(self.current_pos, hold_sec)

    def _ramp_pose(self, start_pos: dict[str, float], goal_pos: dict[str, float], duration: float) -> None:
        t0 = time.monotonic()
        while True:
            elapsed = time.monotonic() - t0
            alpha = smoothstep(elapsed / duration) if duration > 0 else 1.0
            action = {
                k: start_pos[k] + alpha * (goal_pos[k] - start_pos[k])
                for k in start_pos
            }
            if not self.cfg.dry_run and self.robot is not None:
                self.robot.send_action(action)
            if elapsed >= duration:
                break
            time.sleep(self.cfg.step_dt)

    def _hold_pose(self, pos: dict[str, float], hold_seconds: float) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < hold_seconds:
            if not self.cfg.dry_run and self.robot is not None:
                self.robot.send_action(pos)
            time.sleep(self.cfg.step_dt)

    def plan_poses_with_ollama(self, instruction: str) -> list[dict]:
        """Use Ollama to turn a natural-language motion request into safe relative pose steps."""
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["poses"],
            "properties": {
                "poses": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["name", "move_duration", "hold", "offsets"],
                        "properties": {
                            "name": {"type": "string"},
                            "move_duration": {"type": "number"},
                            "hold": {"type": "number"},
                            "offsets": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "shoulder_pan.pos": {"type": "number"},
                                    "shoulder_lift.pos": {"type": "number"},
                                    "elbow_flex.pos": {"type": "number"},
                                    "wrist_flex.pos": {"type": "number"},
                                    "wrist_roll.pos": {"type": "number"},
                                    "gripper.pos": {"type": "number"},
                                },
                            },
                        },
                    },
                }
            },
        }
        system_prompt = (
            "Convert the user's motion instruction into small, safe SO-100 follower joint offsets "
            "(in degrees relative to starting pose). Keep magnitudes modest (typically -60 to +60), "
            "move_duration between 0.2 and 2.0s, and hold between 0.1 and 1.5s."
        )
        resp = ollama.chat(
            model=self.cfg.ollama_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": instruction},
            ],
            format=schema,
            options={"temperature": 0},
        )
        content = resp.message.content if hasattr(resp, "message") else resp["message"]["content"]
        data = json.loads(content)
        return data.get("poses", [])

    def stop(self) -> None:
        if not self._connected:
            return
        if not self.cfg.dry_run and self.robot is not None:
            try:
                self._ramp_pose(self.current_pos, self.base_pos, 1.2)
            finally:
                self.robot.disconnect()
        self._connected = False
        print("[FollowerBridge] Disconnected.")