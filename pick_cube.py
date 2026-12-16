"""Find and pick up the physical red cube: camera + YOLO -> table coordinates -> StrategyEnv RL grasp on the SO-100.

    python pick_cube.py detect    --weights best.pt              # live preview, prints the cube's table (sim) coordinates
    python pick_cube.py calibrate --weights best.pt --live       # one-time camera <-> table calibration (moves the arm)
    python pick_cube.py pick      --weights best.pt              # dry run: no servo commands
    python pick_cube.py pick      --weights best.pt --live       # real arm

Coordinates: everything is expressed in the simulator's world frame (planner_actuators), because that is the frame
the RL policy, the IK and the MuJoCo twin all work in. The calibration step maps camera pixels onto that frame.
The real arm must be in its stowed (home) pose when the script starts, exactly as for main.py / hardware_bridge.py.
"""
import argparse
import json
import threading
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
from ultralytics import YOLO

import rl_hardware_bridge as rlhw
import grasp_env as ge
import hardware_bridge as hb
import main as sim_main
import planner_actuators as pa
import strategy_env as se

DEFAULT_CALIB = "camera_homography.json"
HOLD_MARGIN_DEG = 5.0      # real jaw must sit this many degrees wider than commanded to count as "holding something"

# Workspace: the camera sits on one side of the arm, so only that side of the table is used. Objects there are
# between the camera and the arm, which means the arm can never hide them. Set from --cam-side / --min-lateral.
WORKSPACE = {"side": "right", "min_lateral": 0.02}


def arm_frame(xy):
    """Table (world) xy -> arm-centred coordinates (forward, right) in metres, with the arm base at (0, 0).

    forward = the direction the arm reaches at pan 0; right = to the right when standing behind the arm looking forward.
    """
    mx, my, yaw_deg = pa.ARM_MOUNT[pa.SIDES[0]]
    yaw = np.radians(yaw_deg)
    fwd = np.array([np.sin(yaw), -np.cos(yaw)])
    left = np.array([-fwd[1], fwd[0]])
    rel = np.asarray(xy[:2], dtype=np.float64) - np.array([mx, my], dtype=np.float64)
    return float(rel @ fwd), float(-(rel @ left))


def in_workspace(xy):
    """On the camera's side of the arm and within the reach the policy was trained for."""
    f, r = arm_frame(xy)
    lateral = r if WORKSPACE["side"] == "right" else -r
    dist = float(np.hypot(f, r))
    return lateral >= WORKSPACE["min_lateral"] and ge.REACH_MIN - 0.02 <= dist <= ge.REACH_MAX + 0.02


# Camera + YOLO

def make_detector(weights, cam_index=1, width=1280, height=720, conf=0.5, class_name=None, calib_path=DEFAULT_CALIB,
                  show=True):
    model = YOLO(weights, task="detect")
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {cam_index}")
    cap.set(3, width)
    cap.set(4, height)
    for _ in range(10):                       # let exposure settle
        cap.read()
    det = {"model": model, "cap": cap, "conf": conf, "class_name": class_name,
           "calib_path": Path(calib_path), "H": None,
           "show": show, "status": "", "lock": threading.Lock(),
           "latest": {"id": 0, "frame": None, "hit": None},
           "stop": threading.Event(), "quit_requested": threading.Event(), "thread": None}
    if det["calib_path"].exists():
        det["H"] = np.array(json.loads(det["calib_path"].read_text())["H"], dtype=np.float64)
        print(f"[Cam] loaded calibration from {det['calib_path']}")
    else:
        print(f"[Cam] no calibration file ({det['calib_path']}); run 'calibrate' first")
    det["thread"] = threading.Thread(target=_viewer_loop, args=(det,), daemon=True)
    det["thread"].start()
    t0 = time.monotonic()
    while det["latest"]["id"] == 0 and time.monotonic() - t0 < 10.0:     # wait for the first frame
        time.sleep(0.02)
    return det


def close_detector(det):
    det["stop"].set()
    if det["thread"] is not None:
        det["thread"].join(timeout=3.0)
    det["cap"].release()


# Live feed: one background thread owns the camera, runs YOLO on every frame, shows the window and
# publishes the newest frame + detection for everything else (calibration, perception, preview).

WINDOW = "Camera feed (YOLO)"


def _viewer_loop(det):
    fps, prev = 0.0, time.perf_counter()
    if det["show"]:
        try:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        except cv2.error:
            print("[Cam] this OpenCV build has no GUI support (opencv-python-headless?), running without the live window.\n"
                  "      Fix: pip uninstall -y opencv-python opencv-python-headless && pip install opencv-python")
            det["show"] = False
    while not det["stop"].is_set():
        det["cap"].grab()                      # skip stale buffered frame
        ok, frame = det["cap"].read()
        if not ok:
            time.sleep(0.01)
            continue
        hit = find_cube(det, frame)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
        prev = now
        with det["lock"]:
            det["latest"] = {"id": det["latest"]["id"] + 1, "frame": frame, "hit": hit}
        if det["show"]:
            cv2.imshow(WINDOW, draw_overlay(det, frame, hit, fps))
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                det["quit_requested"].set()    # only 'detect' mode acts on this; use Ctrl+C to abort a pick
    if det["show"]:
        cv2.destroyAllWindows()


def draw_overlay(det, frame, hit, fps):
    out = frame.copy()
    h = out.shape[0]
    if hit:
        x1, y1, x2, y2 = hit["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if hit["corners"] is not None:
            cv2.polylines(out, [hit["corners"].astype(np.int32)], True, (255, 128, 0), 2)
        u, v = hit["uv"]
        cv2.circle(out, (int(u), int(v)), 4, (0, 255, 255), -1)
        label, color = f"cube {hit['conf']:.2f}", (0, 255, 255)
        if det["H"] is not None:
            xy = pixel_to_table(det, hit["uv"])
            f, r = arm_frame(xy)
            ok = in_workspace(xy)
            label += (f" | arm frame: fwd {f * 100:.1f} cm, right {r * 100:.1f} cm, "
                      f"yaw {np.degrees(cube_yaw(det, hit)):.0f} deg" + ("" if ok else " | OUTSIDE WORKSPACE"))
            color = (0, 255, 255) if ok else (0, 0, 255)
        cv2.putText(out, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    else:
        cv2.putText(out, "no cube", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    status = det["status"] + ("  |  " if det["status"] else "") + f"{fps:.0f} fps" + \
        ("" if det["H"] is not None else "  |  NOT CALIBRATED")
    cv2.putText(out, status, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


def find_cube(det, frame):
    """Best YOLO detection -> {"conf", "box", "uv", "corners"}; None if nothing found.

    uv / corners are refined with a red colour mask inside the box (corners give the cube's rotation).
    """
    res = det["model"](frame, verbose=False, conf=det["conf"])[0]
    best = None
    for b in res.boxes:
        if det["class_name"] and res.names[int(b.cls.item())] != det["class_name"]:
            continue
        c = float(b.conf.item())
        if best is None or c > best[0]:
            best = (c, b.xyxy.cpu().numpy().squeeze())
    if best is None:
        return None

    conf, (x1, y1, x2, y2) = best
    x1, y1, x2, y2 = [int(round(v)) for v in (x1, y1, x2, y2)]
    uv, corners = ((x1 + x2) / 2.0, (y1 + y2) / 2.0), None

    crop = frame[max(0, y1):y2, max(0, x1):x2]
    if crop.size:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = (cv2.inRange(hsv, (0, 100, 60), (10, 255, 255)) |
                cv2.inRange(hsv, (170, 100, 60), (180, 255, 255)))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            if cv2.contourArea(cnt) > 0.2 * crop.shape[0] * crop.shape[1]:
                rect = cv2.minAreaRect(cnt)
                off = np.array([max(0, x1), max(0, y1)], dtype=np.float64)
                corners = cv2.boxPoints(rect) + off
                uv = tuple(np.asarray(rect[0]) + off)
    return {"conf": conf, "box": (x1, y1, x2, y2), "uv": uv, "corners": corners}


def pixel_to_table(det, uv):
    pt = np.array([[[uv[0], uv[1]]]], dtype=np.float64)
    xy = cv2.perspectiveTransform(pt, det["H"])[0, 0]
    return np.array([xy[0], xy[1]], dtype=np.float64)

def cube_yaw(det, hit):
    """Cube rotation about z in the table frame, wrapped to [-45, 45) degrees (a cube repeats every 90)."""
    if hit["corners"] is None or det["H"] is None:
        return 0.0
    p = cv2.perspectiveTransform(hit["corners"].reshape(-1, 1, 2).astype(np.float64), det["H"])[:, 0]
    edge = p[1] - p[0]
    yaw = float(np.arctan2(edge[1], edge[0]))
    return (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4


def observe_cube(det, samples=5, timeout=2.0):
    """Median over several frames -> {"uv", "xy", "yaw"} (xy/yaw None without calibration), or None."""
    uvs, xys, yaws = [], [], []
    t0 = time.monotonic()
    min_id = det["latest"]["id"] + 2           # only frames captured after this call (the arm may just have moved)
    seen_id = min_id - 1
    while len(uvs) < samples and time.monotonic() - t0 < timeout:
        with det["lock"]:
            snap = det["latest"]
        if snap["id"] < min_id or snap["id"] == seen_id:
            time.sleep(0.005)
            continue
        seen_id = snap["id"]
        hit = snap["hit"]
        if hit is None:
            continue
        uvs.append(hit["uv"])
        if det["H"] is not None:
            xys.append(pixel_to_table(det, hit["uv"]))
            yaws.append(cube_yaw(det, hit))
    if len(uvs) < max(2, samples // 2):
        return None
    out = {"uv": tuple(np.median(uvs, axis=0)), "xy": None, "yaw": 0.0}
    if xys:
        out["xy"] = np.median(xys, axis=0)
        a = 4.0 * np.array(yaws)                                  # circular mean on the 90-degree symmetry
        out["yaw"] = float(np.arctan2(np.sin(a).mean(), np.cos(a).mean()) / 4.0)
    return out


# Calibration (camera pixels -> table coordinates)

def fit_homography(pixels, world):
    H, _ = cv2.findHomography(np.float64(pixels), np.float64(world), 0)
    proj = cv2.perspectiveTransform(np.float64(pixels).reshape(-1, 1, 2), H)[:, 0]
    err_mm = np.linalg.norm(proj - np.float64(world), axis=1) * 1000.0
    return H, err_mm


def ik_at(rl_hw, tip, q_seed=None):
    """IK for a fingertip position with the same gripper pitch the grasp controller uses."""
    old = pa.GRIPPER_PITCH_DEG
    pa.GRIPPER_PITCH_DEG = ge.GRASP_PITCH_DEG
    try:
        seed = rl_hw["arm"]["seed_q"] if q_seed is None else q_seed
        q, err = pa.solve_ik(rl_hw["model"], rl_hw["sim"]["scratch"], rl_hw["arm"], tip, seed)
    finally:
        pa.GRIPPER_PITCH_DEG = old
    q = q.copy()
    q[4] = ge.START_ROLL
    return q, err


def calibration_targets(rl_hw, n):
    """Reachable table spots spread over the workspace (farthest-point sampling)."""
    base = rl_hw["arm"]["base_xy"]
    cand = []
    for x in np.linspace(*pa.SPAWN_X, 7):
        for dy in np.linspace(*pa.SPAWN_DY, 9):
            xy = np.array([x, pa.TABLE_CENTER_XY[1] + dy])
            if not (ge.REACH_MIN <= np.linalg.norm(xy - base) <= ge.REACH_MAX):
                continue
            if pa.dist_to_bin(xy) < pa.BIN_RADIUS + 0.04:
                continue
            if not in_workspace(xy):
                continue
            _, err = ik_at(rl_hw, np.array([xy[0], xy[1], pa.TABLE_TOP_Z + 0.04]))
            if err < 0.01:
                cand.append(xy)
    if len(cand) < 4:
        raise RuntimeError("Fewer than 4 reachable calibration points found")
    chosen = [min(cand, key=lambda p: p[1])]
    while len(chosen) < min(n, len(cand)):
        chosen.append(max(cand, key=lambda p: min(np.linalg.norm(p - c) for c in chosen)))
    return chosen


def fk_tip(rl_hw, q):
    """Fingertip position (world) for joint angles q, on the scratch data."""
    model, scratch, arm = rl_hw["model"], rl_hw["sim"]["scratch"], rl_hw["arm"]
    scratch.qpos[arm["qpos_adr"]] = q
    mujoco.mj_kinematics(model, scratch)
    return pa.fingertip(scratch, arm).copy()


def arm_axes(rl_hw):
    """Unit vectors (world xy) for 'forward' (the direction the arm reaches) and 'left' as seen from the base."""
    yaw = np.radians(pa.ARM_MOUNT[rl_hw["side"]][2])
    fwd = np.array([np.sin(yaw), -np.cos(yaw)])
    return fwd, np.array([-fwd[1], fwd[0]])


def hover_to(rl_hw, xy, dz, duration, q_seed):
    """Move the fingertip (twin + real arm) to xy at dz above the table. Returns joint angles, or None if unreachable."""
    q, err = ik_at(rl_hw, np.array([xy[0], xy[1], pa.TABLE_TOP_Z + dz]), q_seed)
    if err > 0.015:
        return None
    amap, arm, data = rl_hw["amap"], rl_hw["arm"], rl_hw["data"]
    jaw_open = float(amap["hi"][arm["grip_act"]])
    rlhw.move_sim_and_hardware(rl_hw, pa.make_ctrl(amap, data.ctrl, arm, q, jaw_open), duration)
    return q

def axis_anchored_targets(rl_hw, n):
    """Build calibration targets starting with an origin/reference anchor, +forward step, and +right step."""
    base = rl_hw["arm"]["base_xy"]
    fwd, left = arm_axes(rl_hw)
    right = -left
    side_sign = 1.0 if WORKSPACE["side"] == "right" else -1.0
    lat_min = max(WORKSPACE["min_lateral"] + 0.02, 0.04)

    # 1. Anchor point near the front-inner reachable zone
    # 2. Step further forward along the arm's reaching axis (+fwd)
    # 3. Step sideways toward the active camera side (+right or -right)
    p_origin = base + fwd * 0.14 + right * (side_sign * lat_min)
    p_fwd = base + fwd * 0.21 + right * (side_sign * lat_min)
    p_side = base + fwd * 0.16 + right * (side_sign * min(lat_min + 0.06, 0.14))

    anchors = []
    for pt in (p_origin, p_fwd, p_side):
        _, err = ik_at(rl_hw, np.array([pt[0], pt[1], pa.TABLE_TOP_Z + 0.04]))
        if err < 0.015 and pa.dist_to_bin(pt) >= pa.BIN_RADIUS + 0.04:
            anchors.append(pt)

    spread = calibration_targets(rl_hw, max(4, n + 3))
    ordered = list(anchors)
    for pt in spread:
        if all(np.linalg.norm(pt - existing) > 0.03 for existing in ordered):
            ordered.append(pt)
        if len(ordered) >= max(4, n):
            break
    return ordered

def run_calibrate(args, det):
    """Camera <-> table calibration anchored by origin/reference, +forward, and +right axis points first."""
    rl_hw = make_hw(args)
    rlhw.connect(rl_hw)
    arm, base = rl_hw["arm"], rl_hw["arm"]["base_xy"]
    fwd, left = arm_axes(rl_hw)
    right = -left
    pixels, world = [], []
    stage_hints = [
        "ANCHOR (0,0 reference): place cube near the inner front spot on the camera side",
        "+FORWARD axis: move cube further FORWARD (away from the arm base along reaching direction)",
        "+RIGHT / camera-side axis: move cube toward the CAMERA / RIGHT side of the arm",
    ]
    try:
        targets = axis_anchored_targets(rl_hw, args.points)
        print(
            f"[Calib] {len(targets)} points (first 3 set origin/reference, +forward, +right).\n"
            f"        Jog keys: w=+forward, s=-forward, a=+left, d=+right, z/x=step size, Enter=save, k=skip"
        )
        for i, guess in enumerate(targets):
            go_home_for_view(rl_hw, 2.5)

            if i < len(stage_hints):
                where = stage_hints[i]
            elif len(pixels) < 4:
                rel = guess - base
                side_txt = "right" if np.dot(rel, right) > 0 else "left"
                where = (
                    f"roughly {np.dot(rel, fwd) * 100:.0f} cm forward of the arm base and "
                    f"{abs(np.dot(rel, right)) * 100:.0f} cm to its {side_txt}"
                )
            else:
                where = f"another reachable spot on the {WORKSPACE['side']}-hand side of the table"

            det["status"] = f"calibrate {i + 1}/{len(targets)}: place cube"
            obs = None
            while True:
                ans = input(
                    f"[Calib] point {i + 1}/{len(targets)} [{where}]: hands clear. "
                    f"Enter = capture, s = skip: "
                ).strip().lower()
                if ans == "s":
                    break
                obs = observe_cube(det, samples=8, timeout=4.0)
                if obs is not None:
                    break
                print("   cube not detected; adjust position/lighting and check live feed.")
            if obs is None:
                continue
            print(f"   captured pixel ({obs['uv'][0]:.0f}, {obs['uv'][1]:.0f})")

            xy = np.asarray(guess, dtype=np.float64)
            if len(pixels) >= 4:
                H, _ = fit_homography(pixels, world)
                xy = cv2.perspectiveTransform(np.float64([[obs["uv"]]]), H)[0, 0]

            det["status"] = f"calibrate {i + 1}/{len(targets)}: align fingertip"
            rlhw._set_twin_to_start_pose(rl_hw, 2.0)
            q = hover_to(rl_hw, xy, 0.12, 2.0, arm["seed_q"])
            if q is None:
                print("   that spot is outside the arm's reach, skipping")
                continue
            q = hover_to(rl_hw, xy, args.hover_dz, 1.0, q)
            step, accepted = 0.01, False
            while True:
                cmd = input(
                    f"   fingertip ({xy[0]:.3f}, {xy[1]:.3f}), step {step * 1000:.0f} mm > "
                ).strip().lower()
                if "k" in cmd:
                    break
                if cmd == "":
                    accepted = True
                    break
                delta = np.zeros(2)
                for ch in cmd:
                    if ch == "w":
                        delta += fwd * step
                    elif ch == "s":
                        delta -= fwd * step
                    elif ch == "a":
                        delta += left * step
                    elif ch == "d":
                        delta += right * step
                    elif ch == "z":
                        step = max(0.002, step / 2)
                    elif ch == "x":
                        step = min(0.04, step * 2)
                if not delta.any():
                    continue
                q_new = hover_to(rl_hw, xy + delta, args.hover_dz, 0.6, q)
                if q_new is None:
                    print("   out of reach in that direction")
                else:
                    xy, q = xy + delta, q_new
            if accepted:
                tip = fk_tip(rl_hw, q)
                pixels.append(obs["uv"])
                world.append(tip[:2].copy())
                print(
                    f"   saved: pixel ({obs['uv'][0]:.0f}, {obs['uv'][1]:.0f}) -> "
                    f"table ({tip[0]:.3f}, {tip[1]:.3f})"
                )
            hover_to(rl_hw, xy, 0.12, 1.0, q)
    finally:
        rlhw.stop(rl_hw)

    if len(pixels) < 4:
        raise SystemExit("Need at least 4 good points for a homography.")
    H, err_mm = fit_homography(pixels, world)
    det["calib_path"].write_text(
        json.dumps(
            {
                "H": H.tolist(),
                "pixels": np.asarray(pixels).tolist(),
                "world": np.asarray(world).tolist(),
            },
            indent=2,
        )
    )
    print(f"[Calib] saved {det['calib_path']}. Reprojection error per point (mm): {np.round(err_mm, 1).tolist()}")
    if err_mm.max() > 8:
        print("[Calib] WARNING: a point is off by more than ~8 mm; rerun, or add more points.")

# Perception callback for the RL bridge

def at_home(rl_hw, tol=0.05):
    return float(np.max(np.abs(rl_hw["data"].ctrl - rl_hw["amap"]["home"]))) < tol


def go_home_for_view(rl_hw, duration=2.0):
    """Fold the arm into its stowed pose so it is out of the camera's view of the table."""
    if not at_home(rl_hw):
        rl_hw["grip_latched"] = False
        rlhw.move_sim_and_hardware(rl_hw, rl_hw["amap"]["home"].copy(), duration)
        time.sleep(0.5)                                            # let the camera exposure / servos settle


def gripper_holding_real(rl_hw, margin_deg=HOLD_MARGIN_DEG):
    """Same idea as pa.gripper_holding, on the real servo: commanded closed but the jaw is held open by something."""
    hw = rl_hw["hw"]
    if hw["robot"] is None:
        return False                                              # dry run
    key = "gripper.pos"
    amap, arm = rl_hw["amap"], rl_hw["arm"]
    mid_cmd = np.degrees(0.5 * (amap["lo"][arm["grip_act"]] + amap["hi"][arm["grip_act"]]) -
                         amap["home"][arm["grip_act"]])
    commanded = hw["current"][key] - hw["base"][key]
    if commanded >= mid_cmd:
        return False                                              # commanded open
    measured = float(hw["robot"].get_observation()[key]) - hw["base"][key]
    print(f"[RL-HW] gripper commanded {commanded:.1f} deg, measured {measured:.1f} deg")
    return measured > commanded + margin_deg


def make_perceive_fn(det, rl_hw, hold_margin=HOLD_MARGIN_DEG):
    last = {"xy": (0.0, 0.0), "yaw": 0.0}

    def perceive(name):
        if gripper_holding_real(rl_hw, hold_margin):
            return {"visible": True, "xy": last["xy"], "yaw": last["yaw"], "held": True, "in_bin": False}
        if not pa.gripper_is_closed(rl_hw["amap"], rl_hw["arm"], rl_hw["data"].ctrl):
            go_home_for_view(rl_hw)                                  # jaw open = after a retreat: get out of the view
        obs = observe_cube(det, samples=5, timeout=3.0)          # retries briefly in case the arm is in the way
        if obs is None or obs["xy"] is None:
            return {"visible": False}
        xy = (float(obs["xy"][0]), float(obs["xy"][1]))
        last.update(xy=xy, yaw=obs["yaw"])
        return {"visible": True, "xy": xy, "yaw": obs["yaw"], "held": False,
                "in_bin": bool(pa.in_bin(np.array([xy[0], xy[1], 0.0])))}
    return perceive


# Modes

def make_hw(args):
    rl_hw = rlhw.make_rl_hardware_bridge(
        model_path=args.model, action_scale=args.action_scale, port=args.port,
        dry_run=not args.live, run_selftest=not args.no_selftest)
    for name in pa.OBJECT_SPECS:                                  # the twin only needs the arm: no simulated objects in the way
        sim_main.park_object(rl_hw["sim"], name)
    mujoco.mj_forward(rl_hw["model"], rl_hw["data"])
    return rl_hw


def run_detect(args, det):
    if not det["show"]:
        print("[Detect] no live window available; printing detections instead (Ctrl+C to quit).")
    else:
        print("[Detect] live feed running. Press q in the window (or Ctrl+C) to quit.")
    det["status"] = "detect"
    try:
        while not det["quit_requested"].is_set():
            time.sleep(0.5 if det["show"] else 0.3)
            if not det["show"]:
                hit = det["latest"]["hit"]
                if hit is None:
                    print("no cube")
                elif det["H"] is not None:
                    f, r = arm_frame(pixel_to_table(det, hit["uv"]))
                    print(f"cube conf {hit['conf']:.2f} arm frame: fwd {f * 100:.1f} cm, right {r * 100:.1f} cm")
                else:
                    print(f"cube conf {hit['conf']:.2f} pixel ({hit['uv'][0]:.0f}, {hit['uv'][1]:.0f})")
    except KeyboardInterrupt:
        pass


def run_pick(args, det):
    if det["H"] is None:
        raise SystemExit("No camera calibration. Run: python pick_cube.py calibrate --weights ... --live")

    rl_hw = make_hw(args)
    base = rl_hw["arm"]["base_xy"]
    try:
        rlhw.connect(rl_hw)

        det["status"] = "searching for cube"
        print(f"[Find] looking for the cube (up to {args.timeout:.0f}s)...")
        t0, obs = time.monotonic(), None
        while obs is None and time.monotonic() - t0 < args.timeout:
            obs = observe_cube(det, samples=5, timeout=1.0)
        if obs is None or obs["xy"] is None:
            print("[Find] cube not found. Check lighting / camera view / --conf.")
            return

        xy = np.asarray(obs["xy"])
        dist = float(np.linalg.norm(xy - base))
        print(f"[Find] cube at ({xy[0]:.3f}, {xy[1]:.3f}) m, yaw {np.degrees(obs['yaw']):.0f} deg, "
              f"{dist:.3f} m from the arm base; arm frame: fwd {arm_frame(xy)[0] * 100:.1f} cm, "
              f"right {arm_frame(xy)[1] * 100:.1f} cm")
        if pa.in_bin(np.array([xy[0], xy[1], 0.0])):
            print("[Find] the cube is already in the bin.")
            return
        if not in_workspace(xy):
            print(f"[Find] outside the workspace: it must be on the {WORKSPACE['side']}-hand side of the arm "
                  f"(at least {WORKSPACE['min_lateral'] * 100:.0f} cm off its centre line) and "
                  f"{ge.REACH_MIN * 100:.0f}-{ge.REACH_MAX * 100:.0f} cm from the base. Move the cube there.")
            return
        if args.live:
            input("[Find] Press Enter to start the grasp (Ctrl+C to abort)... ")

        det["status"] = "grasping"
        ok = rlhw.run_multi_attempt_grasp(rl_hw, args.object, make_perceive_fn(det, rl_hw, args.hold_margin))
        det["status"] = "done: in bin" if ok else "done: grasp failed"
        print("[Done] cube is in the bin." if ok else "[Done] grasp failed.")
        time.sleep(1.5)
    finally:
        rlhw.stop(rl_hw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["detect", "calibrate", "pick"])
    ap.add_argument("--weights", required=True, help="YOLO weights, e.g. runs/detect/train/weights/best.pt")
    ap.add_argument("--source", type=int, default=1, help="USB camera index")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--class-name", default=None, help="YOLO class name of the cube (default: any class)")
    ap.add_argument("--calib", default=DEFAULT_CALIB)
    ap.add_argument("--points", type=int, default=6, help="calibration points")
    ap.add_argument("--cam-side", choices=["right", "left"], default="right",
                    help="which side of the arm the camera is on (seen from behind the arm); only that side is used")
    ap.add_argument("--min-lateral", type=float, default=0.02,
                    help="cube must be at least this far (m) off the arm's centre line, towards the camera side")
    ap.add_argument("--hover-dz", type=float, default=0.06,
                    help="fingertip height above the table while aligning over the cube (m); keep it above the cube's height")
    ap.add_argument("--object", default="red_block", choices=list(pa.OBJECT_SPECS))
    ap.add_argument("--model", default="sac_strategy_v3")
    ap.add_argument("--action-scale", type=float, default=0.4)
    ap.add_argument("--port", default=hb.DEFAULT_PORT)
    ap.add_argument("--live", action="store_true", help="send real servo commands (default: dry run)")
    ap.add_argument("--no-selftest", action="store_true")
    ap.add_argument("--no-view", action="store_true", help="don't open the live camera window")
    ap.add_argument("--timeout", type=float, default=15.0, help="seconds to search for the cube")
    ap.add_argument("--hold-margin", type=float, default=HOLD_MARGIN_DEG)
    args = ap.parse_args()
    WORKSPACE.update(side=args.cam_side, min_lateral=args.min_lateral)

    detector = make_detector(args.weights, args.source, args.width, args.height, args.conf,
                             args.class_name, args.calib, show=not args.no_view)
    try:
        {"detect": run_detect, "calibrate": run_calibrate, "pick": run_pick}[args.mode](args, detector)
    finally:
        close_detector(detector)
