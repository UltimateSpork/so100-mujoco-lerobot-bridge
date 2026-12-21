"""Find and pick up the physical red cube: camera + YOLO -> table coordinates -> StrategyEnv RL grasp on the SO-100.

    python pick_cube.py detect    --weights best.pt              # live preview, prints the cube's table (sim) coordinates
    python pick_cube.py calibrate --weights best.pt --live       # one-time camera <-> table calibration (moves the arm)
    python pick_cube.py refine    --weights best.pt --live       # edit/add calibration points & refit H
    python pick_cube.py pick      --weights best.pt              # dry run: no servo commands
    python pick_cube.py pick      --weights best.pt --live       # real arm
    python pick_cube.py pick      --weights best.pt --sim-only --viewer   # YOLO places the cube in MuJoCo, the sim picks it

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
HOLD_MARGIN_DEG = 2.0      # real jaw must sit this many degrees wider than commanded to count as "holding something"

# Workspace: a rectangle in arm-centred coordinates (arm base = (0, 0)) on the camera's side of the arm. Objects there
# are between the camera and the arm, so the arm never hides them. It is drawn on the live feed once calibrated.
# Defaults: 8 x 8 cm, clear of the bin and inside the reach the policy was trained for. Change with --ws-fwd / --ws-lat.
WORKSPACE = {"side": "right", "fwd": (0.10, 0.18), "lat": (0.09, 0.17)}
ARM_ORIGIN = None      # world xy of the base's vertical rotation axis = (0, 0) of the arm frame (set by init_frame)
ARM_BASE_XY = None     # world xy of the base body origin, which the policy's reach limits are measured from


def _arm_vectors():
    mx, my, yaw_deg = pa.ARM_MOUNT[pa.SIDES[0]]
    yaw = np.radians(yaw_deg)
    fwd = np.array([np.sin(yaw), -np.cos(yaw)])
    left = np.array([-fwd[1], fwd[0]])
    origin = ARM_ORIGIN if ARM_ORIGIN is not None else np.array([mx, my], dtype=np.float64)
    return origin, fwd, left


def init_frame():
    """Arm frame: (0, 0) is the vertical axis the base turns about, read from the model (no hardware needed)."""
    global ARM_ORIGIN, ARM_BASE_XY
    import io
    from contextlib import redirect_stdout
    with redirect_stdout(io.StringIO()):
        model, data, home = sim_main.build_scene()
        amap = pa.build_actuator_map(model, home)
    mujoco.mj_forward(model, data)
    arm = amap[pa.SIDES[0]]
    jid = int(model.actuator_trnid[arm["act_ids"][0], 0])
    ARM_ORIGIN = data.xanchor[jid][:2].copy()
    ARM_BASE_XY = arm["base_xy"].copy()
    off = float((ARM_ORIGIN - ARM_BASE_XY) @ _arm_vectors()[1])
    if WORKSPACE["fwd"] is None:                       # keep the default square on the same physical spot
        WORKSPACE["fwd"] = (0.10 - off, 0.18 - off)
    print(f"[Frame] (0,0) = the arm's rotation axis, {off * 100:+.1f} cm ahead of the base origin that the "
          f"policy's reach is measured from")


def arm_frame(xy):
    """Table (world) xy -> arm-centred coordinates (forward, right) in metres, with the arm base at (0, 0).

    forward = the direction the arm reaches at pan 0; right = to the right when standing behind the arm looking forward.
    """
    origin, fwd, left = _arm_vectors()
    rel = np.asarray(xy[:2], dtype=np.float64) - origin
    return float(rel @ fwd), float(-(rel @ left))


def arm_to_world(f, r):
    origin, fwd, left = _arm_vectors()
    return origin + f * fwd - r * left


def _lat_to_right(lat):
    return lat if WORKSPACE["side"] == "right" else -lat


def in_workspace(xy):
    f, r = arm_frame(xy)
    lat = r if WORKSPACE["side"] == "right" else -r
    return (WORKSPACE["fwd"][0] <= f <= WORKSPACE["fwd"][1]) and (WORKSPACE["lat"][0] <= lat <= WORKSPACE["lat"][1])


def workspace_corners_world():
    (f0, f1), (l0, l1) = WORKSPACE["fwd"], WORKSPACE["lat"]
    return [arm_to_world(f, _lat_to_right(l)) for f, l in ((f0, l0), (f1, l0), (f1, l1), (f0, l1))]


def check_workspace():
    """Warn if part of the rectangle is outside the trained reach or on top of the bin."""
    base = ARM_BASE_XY if ARM_BASE_XY is not None else arm_to_world(0.0, 0.0)     # the env measures reach from here
    bad_reach = bad_bin = False
    for f in np.linspace(*WORKSPACE["fwd"], 9):
        for l in np.linspace(*WORKSPACE["lat"], 9):
            xy = arm_to_world(f, _lat_to_right(l))
            d = float(np.linalg.norm(xy - base))
            bad_reach |= not (ge.REACH_MIN <= d <= ge.REACH_MAX)
            bad_bin |= pa.dist_to_bin(xy) < pa.BIN_RADIUS + 0.01
    if bad_reach:
        print(f"[Workspace] WARNING: part of the square is outside {ge.REACH_MIN}-{ge.REACH_MAX} m from the arm base "
              f"(the range the policy was trained on). Shrink --ws-fwd / --ws-lat.")
    if bad_bin:
        print("[Workspace] WARNING: part of the square overlaps the bin. Move or shrink it.")


def world_to_pixel_h(det, xy):
    pt = np.array([[[xy[0], xy[1]]]], dtype=np.float64)
    return cv2.perspectiveTransform(pt, np.linalg.inv(det["H"]))[0, 0]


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
           "calib_path": Path(calib_path), "H": None, "calib_data": None,
           "show": show, "status": "", "lock": threading.Lock(), "origin_px": None, "click_mode": False,
           "latest": {"id": 0, "frame": None, "hit": None},
           "stop": threading.Event(), "quit_requested": threading.Event(), "thread": None}
    if det["calib_path"].exists():
        saved = json.loads(det["calib_path"].read_text())
        det["calib_data"] = saved
        det["H"] = np.array(saved["H"], dtype=np.float64)
        det["origin_px"] = tuple(saved["origin_px"]) if saved.get("origin_px") else None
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


def _on_mouse(event, x, y, flags, det):
    if event == cv2.EVENT_LBUTTONDOWN and det["click_mode"]:
        det["origin_px"] = (float(x), float(y))


def _viewer_loop(det):
    fps, prev = 0.0, time.perf_counter()
    if det["show"]:
        try:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.setMouseCallback(WINDOW, _on_mouse, det)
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


def _draw_frame_axes(det, out):
    """Arrows for the arm frame's forward / right directions, drawn from (0,0), so a wrong side or mirror is obvious."""
    try:
        o = world_to_pixel_h(det, arm_to_world(0.0, 0.0))
        for (f, r), name, col in (((0.06, 0.0), "fwd", (255, 120, 0)), ((0.0, 0.06), "right", (0, 120, 255))):
            e = world_to_pixel_h(det, arm_to_world(f, r))
            if np.all(np.abs(np.concatenate([o, e])) < 1e5):
                cv2.arrowedLine(out, (int(o[0]), int(o[1])), (int(e[0]), int(e[1])), col, 2, tipLength=0.25)
                cv2.putText(out, name, (int(e[0]) + 4, int(e[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        if np.all(np.abs(o) < 1e5):
            cv2.circle(out, (int(o[0]), int(o[1])), 5, (255, 255, 255), -1)
    except (cv2.error, np.linalg.LinAlgError, OverflowError, ValueError):
        pass


def draw_overlay(det, frame, hit, fps):
    out = frame.copy()
    h = out.shape[0]
    if det["H"] is not None:                                   # workspace square (needs the calibration)
        inside = hit is not None and in_workspace(pixel_to_table(det, hit["uv"]))
        col = (0, 200, 0) if inside else (0, 215, 255)
        poly = np.array([world_to_pixel_h(det, c) for c in workspace_corners_world()]).astype(np.int32)
        shade = out.copy()
        cv2.fillPoly(shade, [poly], col)
        out = cv2.addWeighted(shade, 0.18, out, 0.82, 0)
        cv2.polylines(out, [poly], True, col, 2)
        cv2.putText(out, "WORKSPACE", (int(poly[:, 0].min()), max(15, int(poly[:, 1].min()) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    if det["H"] is not None:
        _draw_frame_axes(det, out)
    if det["origin_px"] is not None:
        ou, ov = int(det["origin_px"][0]), int(det["origin_px"][1])
        cv2.drawMarker(out, (ou, ov), (255, 255, 0), cv2.MARKER_CROSS, 26, 2)
        cv2.putText(out, "(0,0) marked", (ou + 12, ov - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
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
    return cv2.perspectiveTransform(pt, det["H"])[0, 0]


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


def _save_calibration(det, pixels, world, origin_px):
    H, err_mm = fit_homography(pixels, world)
    payload = {
        "H": H.tolist(),
        "pixels": np.asarray(pixels, dtype=np.float64).tolist(),
        "world": np.asarray(world, dtype=np.float64).tolist(),
        "origin_px": list(origin_px) if origin_px is not None else None,
    }
    det["calib_path"].write_text(json.dumps(payload, indent=2))
    det["calib_data"] = payload
    det["H"] = H
    det["origin_px"] = tuple(origin_px) if origin_px is not None else None
    print(f"[Calib] saved {det['calib_path']}. Reprojection error per point (mm): {np.round(err_mm, 1).tolist()}")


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
    """Reachable spots inside the workspace rectangle, spread out (farthest-point sampling)."""
    inset = 0.005
    cand = []
    for f in np.linspace(WORKSPACE["fwd"][0] + inset, WORKSPACE["fwd"][1] - inset, 6):
        for l in np.linspace(WORKSPACE["lat"][0] + inset, WORKSPACE["lat"][1] - inset, 6):
            xy = arm_to_world(f, _lat_to_right(l))
            _, err = ik_at(rl_hw, np.array([xy[0], xy[1], pa.TABLE_TOP_Z + 0.04]))
            if err < 0.01:
                cand.append(xy)
    if len(cand) < 4:
        raise RuntimeError("Fewer than 4 reachable calibration points inside the workspace; enlarge it or move it closer")
    chosen = [cand[0]]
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


def move_q(rl_hw, q, duration):
    """Move the twin + real arm to joint angles q (jaw open)."""
    amap, arm, data = rl_hw["amap"], rl_hw["arm"], rl_hw["data"]
    jaw_open = float(amap["hi"][arm["grip_act"]])
    rlhw.move_sim_and_hardware(rl_hw, pa.make_ctrl(amap, data.ctrl, arm, q, jaw_open), duration)


def pan_axis_xy(rl_hw, q):
    """World xy of the base's vertical (pan) rotation axis."""
    model, scratch, arm = rl_hw["model"], rl_hw["sim"]["scratch"], rl_hw["arm"]
    scratch.qpos[arm["qpos_adr"]] = q
    mujoco.mj_kinematics(model, scratch)
    jid = int(model.actuator_trnid[arm["act_ids"][0], 0])
    return scratch.xanchor[jid][:2].copy()


def pan_left_sign(rl_hw, q, left):
    """+1 if increasing the pan joint swings the fingertip to the left (seen from behind the arm), else -1."""
    q2 = q.copy()
    q2[0] += 0.05
    return 1.0 if float((fk_tip(rl_hw, q2)[:2] - fk_tip(rl_hw, q)[:2]) @ left) > 0 else -1.0


def mark_origin(det):
    """Step 0: mark (0,0) = the centre of the arm's rotating base, by clicking it in the live feed."""
    det["origin_px"] = None
    print("[Calib] Step 0 - mark (0,0): left-click the CENTRE of the arm's rotating base in the camera window, where "
          "it meets the table. Click again to correct it. If there is no window, type the pixel as 'u v'.")
    det["click_mode"] = True
    det["status"] = "step 0: click the centre of the arm base = (0,0)"
    try:
        while True:
            ans = input("   Enter = confirm the marked point, s = skip: ").strip().lower()
            parts = ans.split()
            if len(parts) == 2:
                try:
                    det["origin_px"] = (float(parts[0]), float(parts[1]))
                    print(f"   marked pixel ({parts[0]}, {parts[1]})")
                except ValueError:
                    print("   couldn't read that, type two numbers like '412 530'")
                continue
            if ans == "s":
                return
            if det["origin_px"] is None:
                print("   nothing marked yet: click in the window (or type 'u v')")
                continue
            print(f"   (0,0) marked at pixel ({det['origin_px'][0]:.0f}, {det['origin_px'][1]:.0f})")
            return
    finally:
        det["click_mode"] = False


def _jog_loop(rl_hw, q, left, z_lo, z_hi, initial_step=0.005, allow_delta_mm=False, world_pt=None, fwd=None, point_label=""):
    """Interactive jogging loop for calibration / refinement; returns (q, accepted, manual_xy)."""
    arm = rl_hw["arm"]
    pan_sign = pan_left_sign(rl_hw, q, left)
    step = initial_step
    while True:
        tip = fk_tip(rl_hw, q)
        f, r = arm_frame(tip)
        cmd = input(f"   {point_label}fwd {f * 100:.2f} cm, right {r * 100:.2f} cm, height "
                    f"{(tip[2] - pa.TABLE_TOP_Z) * 100:.1f} cm | step {step * 1000:.1f} mm > ").strip().lower()
        if cmd == "k":
            return q, False, None
        if cmd == "":
            return q, True, None
        if allow_delta_mm and world_pt is not None and fwd is not None and left is not None:
            parts = cmd.split()
            if len(parts) == 2:
                try:
                    df_m = float(parts[0]) / 1000.0
                    dr_m = float(parts[1]) / 1000.0
                    return q, True, world_pt + df_m * fwd - dr_m * left
                except ValueError:
                    pass
        q_try, moved = q.copy(), False
        for ch in cmd:
            t = fk_tip(rl_hw, q_try)
            if ch in "ad":
                rho = max(0.05, float(np.linalg.norm(t[:2] - pan_axis_xy(rl_hw, q_try))))
                dphi = (step / rho) * (1.0 if ch == "a" else -1.0) * pan_sign
                q_try[0] = float(np.clip(q_try[0] + dphi, arm["q_lo"][0], arm["q_hi"][0]))
                moved = True
            elif ch in "wsqe":
                target = t.copy()
                if ch in "ws":
                    target[2] = float(np.clip(t[2] + (step if ch == "w" else -step), z_lo, z_hi))
                else:
                    radial = t[:2] - pan_axis_xy(rl_hw, q_try)
                    radial = radial / max(float(np.linalg.norm(radial)), 1e-9)
                    target[:2] = t[:2] + radial * (step if ch == "e" else -step)
                q_new, err = ik_at(rl_hw, target, q_try)
                if err > 0.015:
                    print("   can't move any further that way")
                else:
                    q_try, moved = q_new.copy(), True
            elif ch == "z":
                step = max(0.001, step / 2)
            elif ch == "x":
                step = min(0.04, step * 2)
        if moved:
            move_q(rl_hw, q_try, 0.5)
            q = q_try


def run_calibrate(args, det):
    """Camera <-> table calibration where the arm is never over the cube while the camera looks.

    Per point: arm folds home -> you place the cube somewhere the live feed detects it -> pixel recorded ->
    the arm hovers just above the table and you nudge the fingertip over the cube -> table coordinate recorded.
    """
    rl_hw = make_hw(args)
    rlhw.connect(rl_hw)
    arm = rl_hw["arm"]
    _, left = arm_axes(rl_hw)
    pixels, world = [], []
    try:
        targets = calibration_targets(rl_hw, args.points)
        print(f"[Calib] {len(targets)} points; use at least 4, spread over the table (more is better).\n"
              f"        Jog keys (type then Enter, several per line are fine, e.g. 'aad'):\n"
              f"        a/d = turn the base left/right   w/s = gripper up/down   q/e = pull in/push out (reach)\n"
              f"        z/x = smaller/bigger step   Enter = fingertip is over the cube centre   k = skip this point")
        mark_origin(det)
        for i, guess in enumerate(targets):
            go_home_for_view(rl_hw, 2.5)

            if len(pixels) < 4:
                gf, gr = arm_frame(guess)
                where = (f"roughly {gf * 100:.0f} cm in front of the arm's centre (0,0) and "
                         f"{abs(gr) * 100:.0f} cm to its {'right' if gr > 0 else 'left'}")
            else:
                where = "anywhere inside the workspace square, away from the previous points"
            det["status"] = f"calibrate {i + 1}/{len(targets)}: place cube"
            obs = None
            while True:
                ans = input(f"[Calib] point {i + 1}/{len(targets)}: place the cube {where}, in a spot where the live "
                            f"feed detects it, hands clear. Enter = capture, s = skip: ").strip().lower()
                if ans == "s":
                    break
                obs = observe_cube(det, samples=8, timeout=4.0)
                if obs is not None:
                    break
                print("   cube not detected. Move it to a spot the arm doesn't hide (arm is in its home pose) "
                      "and check the live feed.")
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
            if q is None:
                continue
            z_lo, z_hi = pa.TABLE_TOP_Z + args.min_dz, pa.TABLE_TOP_Z + 0.15
            q, accepted, _ = _jog_loop(rl_hw, q, left, z_lo, z_hi, initial_step=0.01)
            xy = fk_tip(rl_hw, q)[:2]
            if accepted:
                tip = fk_tip(rl_hw, q)
                pixels.append(obs["uv"])
                world.append(tip[:2].copy())
                print(f"   saved: pixel ({obs['uv'][0]:.0f}, {obs['uv'][1]:.0f}) -> table ({tip[0]:.3f}, {tip[1]:.3f})")
            hover_to(rl_hw, xy, 0.12, 1.0, q)
    finally:
        rlhw.stop(rl_hw)

    if len(pixels) < 4:
        raise SystemExit("Need at least 4 good points for a homography.")
    _save_calibration(det, pixels, world, det["origin_px"])
    H = det["H"]
    if det["origin_px"] is not None:
        mark_w = cv2.perspectiveTransform(np.float64([[det["origin_px"]]]), H)[0, 0]
        f, r = arm_frame(mark_w)
        off_mm = float(np.linalg.norm(mark_w - ARM_ORIGIN)) * 1000.0
        print(f"[Calib] check: your (0,0) mark maps to fwd {f * 100:.1f} cm, right {r * 100:.1f} cm, i.e. {off_mm:.0f} mm "
              f"from the arm's true rotation axis.")
        if off_mm > 40:
            print("[Calib] WARNING: that is far off. The calibrated points are 10+ cm from the base so some drift is "
                  "normal, but this much suggests a wrong --cam-side, a mirrored axis, or a misplaced click.")


def run_refine(args, det):
    """Modify existing points or append new points in camera_homography.json and refit H."""
    if det["calib_data"] is None or "pixels" not in det["calib_data"] or "world" not in det["calib_data"]:
        raise SystemExit(f"No saved 'pixels'/'world' list in {det['calib_path']}. Run 'calibrate' first.")

    pixels = [list(p) for p in det["calib_data"]["pixels"]]
    world = [np.asarray(w, dtype=np.float64) for w in det["calib_data"]["world"]]
    if len(pixels) < 4 or len(pixels) != len(world):
        raise SystemExit("Calibration file needs at least 4 matching pixel/world pairs.")

    rl_hw = make_hw(args)
    rlhw.connect(rl_hw)
    arm = rl_hw["arm"]
    fwd, left = arm_axes(rl_hw)
    z_lo, z_hi = pa.TABLE_TOP_Z + args.min_dz, pa.TABLE_TOP_Z + 0.15
    try:
        while True:
            print("\n[Refine] Saved points:")
            for idx, (px, wxy) in enumerate(zip(pixels, world)):
                f, r = arm_frame(wxy)
                print(f"  [{idx}] px=({px[0]:.0f}, {px[1]:.0f}) -> world=({wxy[0]:.4f}, {wxy[1]:.4f}) "
                      f"[fwd {f * 100:.1f} cm, right {r * 100:.1f} cm]")
            sel = input("Select point index to edit, 'a' to add a new point, 's' to save & exit, or 'q' to quit: ").strip().lower()
            if sel == "q":
                print("[Refine] exited without saving.")
                return
            if sel == "s":
                _save_calibration(det, pixels, world, det["origin_px"])
                return
            if sel == "a":
                go_home_for_view(rl_hw, 2.5)
                det["status"] = "refine: place cube for new point"
                obs = None
                while True:
                    ans = input("   Place the cube at a new spot inside the workspace (hands clear). Enter = capture, k = cancel: ").strip().lower()
                    if ans == "k":
                        break
                    obs = observe_cube(det, samples=8, timeout=4.0)
                    if obs is not None:
                        break
                    print("   cube not detected; move it into a clear spot and retry.")
                if obs is None:
                    continue
                H_cur, _ = fit_homography(pixels, world)
                xy_guess = cv2.perspectiveTransform(np.float64([[obs["uv"]]]), H_cur)[0, 0]
                det["status"] = "refine: align fingertip over new point"
                rlhw._set_twin_to_start_pose(rl_hw, 2.0)
                q = hover_to(rl_hw, xy_guess, 0.12, 2.0, arm["seed_q"])
                if q is None:
                    print("   predicted spot is outside the arm's reach, skipping.")
                    continue
                q = hover_to(rl_hw, xy_guess, args.hover_dz, 1.0, q)
                if q is None:
                    continue
                print("   Jog with a/d/w/s/q/e, z/x for step, Enter = add point, k = cancel:")
                q, accepted, _ = _jog_loop(rl_hw, q, left, z_lo, z_hi, initial_step=0.005, point_label="new pt -> ")
                if accepted:
                    tip = fk_tip(rl_hw, q)
                    pixels.append(list(obs["uv"]))
                    world.append(tip[:2].copy())
                    print(f"   added pt[{len(world) - 1}]: px=({obs['uv'][0]:.0f}, {obs['uv'][1]:.0f}) -> ({tip[0]:.4f}, {tip[1]:.4f})")
                hover_to(rl_hw, fk_tip(rl_hw, q)[:2], 0.12, 1.0, q)
                continue

            try:
                idx = int(sel)
                if not (0 <= idx < len(world)):
                    print("   index out of range")
                    continue
            except ValueError:
                print("   enter an index, 'a', 's', or 'q'")
                continue

            rlhw._set_twin_to_start_pose(rl_hw, 2.0)
            q = hover_to(rl_hw, world[idx], 0.12, 2.0, arm["seed_q"])
            if q is not None:
                q = hover_to(rl_hw, world[idx], args.hover_dz, 1.0, q)
            print("   Jog with a/d/w/s/q/e, z/x for step, or type 'df dr' in mm (e.g. '5 -3' = +5 mm fwd, -3 mm right), "
                  "Enter = accept new point xy, k = cancel point edit:")
            if q is not None:
                q, accepted, manual_xy = _jog_loop(
                    rl_hw, q, left, z_lo, z_hi, initial_step=0.005,
                    allow_delta_mm=True, world_pt=world[idx], fwd=fwd, point_label=f"pt[{idx}] -> "
                )
                if accepted:
                    world[idx] = manual_xy if manual_xy is not None else fk_tip(rl_hw, q)[:2].copy()
                    print(f"   updated pt[{idx}] -> ({world[idx][0]:.4f}, {world[idx][1]:.4f})")
                hover_to(rl_hw, fk_tip(rl_hw, q)[:2], 0.12, 1.0, q)
            else:
                cmd = input(f"   pt[{idx}] out of IK reach; type 'df dr' in mm or Enter/k: ").strip().lower()
                parts = cmd.split()
                if len(parts) == 2:
                    try:
                        world[idx] = world[idx] + (float(parts[0]) / 1000.0) * fwd - (float(parts[1]) / 1000.0) * left
                        print(f"   updated pt[{idx}] -> ({world[idx][0]:.4f}, {world[idx][1]:.4f})")
                    except ValueError:
                        pass
    finally:
        rlhw.stop(rl_hw)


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
        if at_home(rl_hw):
            spawn_sim_cube(rl_hw, name, xy, obs["yaw"])              # keep the sim cube where the real one is
        return {"visible": True, "xy": xy, "yaw": obs["yaw"], "held": False,
                "in_bin": bool(pa.in_bin(np.array([xy[0], xy[1], 0.0])))}
    return perceive


# The cube inside MuJoCo: YOLO says where it is, the twin's physics does the pick (and the real arm mirrors it)

def spawn_sim_cube(rl_hw, name, xy, yaw):
    sim_main.place_object(rl_hw["sim"], name, np.asarray(xy, dtype=np.float64), float(yaw))
    mujoco.mj_forward(rl_hw["model"], rl_hw["data"])
    for _ in range(100):                                          # let it settle on the table
        mujoco.mj_step(rl_hw["model"], rl_hw["data"])


def make_sim_perceive_fn(rl_hw):
    """Perception from the simulation itself (for --sim-only): where the sim cube is and whether the sim jaw holds it."""
    data, amap, arm = rl_hw["data"], rl_hw["amap"], rl_hw["arm"]

    def perceive(name):
        body = data.body(name)
        pos = body.xpos.copy()
        w, x, y, z = body.xquat
        yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
        held = bool(np.linalg.norm(pa.fingertip(data, arm) - pos) < ge.NEAR and
                    pa.gripper_holding(data, amap, rl_hw["side"]))
        return {"visible": bool(pa.on_table(pos)), "xy": (float(pos[0]), float(pos[1])), "yaw": yaw,
                "held": held, "in_bin": bool(pa.in_bin(pos)) and not held}
    return perceive


def attach_viewer(rl_hw):
    """Open the MuJoCo viewer and refresh it on every control step of the bridge."""
    import mujoco.viewer
    viewer = mujoco.viewer.launch_passive(rl_hw["model"], rl_hw["data"])
    viewer.cam.lookat[:] = [0.0, -0.02, 0.28]
    viewer.cam.distance = 1.0
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -30
    original = rlhw.send_sim_ctrl_to_hardware

    def send_and_sync(*a, **k):
        original(*a, **k)
        if viewer.is_running():
            viewer.sync()
    rlhw.send_sim_ctrl_to_hardware = send_and_sync
    return viewer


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
    viewer = attach_viewer(rl_hw) if args.viewer else None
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
            (f0, f1), (l0, l1) = WORKSPACE["fwd"], WORKSPACE["lat"]
            print(f"[Find] the cube is outside the workspace square (forward {f0 * 100:.0f}-{f1 * 100:.0f} cm, "
                  f"{WORKSPACE['side']} {l0 * 100:.0f}-{l1 * 100:.0f} cm from the arm base). "
                  f"Move it inside the square on the live feed.")
            return
        spawn_sim_cube(rl_hw, args.object, xy, obs["yaw"])           # YOLO -> MuJoCo: the cube now exists in the sim
        if args.live:
            input("[Find] Press Enter to start the grasp (Ctrl+C to abort)... ")

        det["status"] = "grasping (sim only)" if args.sim_only else "grasping"
        perceive = make_sim_perceive_fn(rl_hw) if args.sim_only else make_perceive_fn(det, rl_hw, args.hold_margin)
        ok = rlhw.run_multi_attempt_grasp(rl_hw, args.object, perceive)
        det["status"] = "done: in bin" if ok else "done: grasp failed"
        print("[Done] cube is in the bin." if ok else "[Done] grasp failed.")
        time.sleep(1.5)
    finally:
        rlhw.stop(rl_hw)
        if viewer is not None:
            viewer.close()


def run_box(args, det):
    """Put the cube on a 3 x 3 grid; it maps onto the sim workspace rectangle."""
    (f0, f1), (l0, l1) = WORKSPACE["fwd"], WORKSPACE["lat"]
    pixels, world = [], []
    for f, f_name in ((0.0, "near"), (0.5, "middle"), (1.0, "far")):
        for l, l_name in ((0.0, "left"), (0.5, "centre"), (1.0, "right")):
            obs = None
            while obs is None:
                input(f"[Box] put the cube on the {f_name}-{l_name} dot, move your hand away, press Enter ")
                obs = observe_cube(det, samples=8, timeout=4.0)
                if obs is None:
                    print("   cube not detected, try again")
            pixels.append(obs["uv"])
            world.append(arm_to_world(f0 + f * (f1 - f0), _lat_to_right(l0 + l * (l1 - l0))))
            print(f"   saved point {len(pixels)} of 9")

    _save_calibration(det, pixels, world, None)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["detect", "calibrate", "refine", "pick", "box"])
    ap.add_argument("--weights", required=True, help="YOLO weights, e.g. runs/detect/train/weights/best.pt")
    ap.add_argument("--source", type=int, default=1, help="USB camera index")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--class-name", default=None, help="YOLO class name of the cube (default: any class)")
    ap.add_argument("--calib", default=DEFAULT_CALIB)
    ap.add_argument("--points", type=int, default=6, help="calibration points")
    ap.add_argument("--cam-side", choices=["right", "left"], default="right",
                    help="which side of the arm the camera is on (seen from behind the arm); only that side is used")
    ap.add_argument("--ws-fwd", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                    help="workspace extent in metres forward from the arm's rotation centre (default: 8 cm square "
                         "on the same spot as before)")
    ap.add_argument("--ws-lat", type=float, nargs=2, default=[0.09, 0.17], metavar=("MIN", "MAX"),
                    help="workspace extent in metres sideways from the arm's centre line, towards the camera side")
    ap.add_argument("--min-dz", type=float, default=0.035,
                    help="lowest fingertip height (m) the jog keys allow during calibration; keep it above the cube")
    ap.add_argument("--hover-dz", type=float, default=0.06,
                    help="fingertip height above the table while aligning over the cube (m); keep it above the cube's height")
    ap.add_argument("--object", default="red_block", choices=list(pa.OBJECT_SPECS))
    ap.add_argument("--model", default="sac_strategy_v3")
    ap.add_argument("--action-scale", type=float, default=0.4)
    ap.add_argument("--port", default=hb.DEFAULT_PORT)
    ap.add_argument("--live", action="store_true", help="send real servo commands (default: dry run)")
    ap.add_argument("--no-selftest", action="store_true")
    ap.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer to watch the twin pick the cube")
    ap.add_argument("--sim-only", action="store_true",
                    help="no real arm: the cube is placed in MuJoCo from the YOLO detection and the sim does the pick")
    ap.add_argument("--no-view", action="store_true", help="don't open the live camera window")
    ap.add_argument("--timeout", type=float, default=15.0, help="seconds to search for the cube")
    ap.add_argument("--hold-margin", type=float, default=HOLD_MARGIN_DEG)
    args = ap.parse_args()
    if args.sim_only and args.live:
        ap.error("--sim-only and --live cannot be combined")
    WORKSPACE.update(side=args.cam_side, fwd=tuple(sorted(args.ws_fwd)) if args.ws_fwd else None,
                     lat=tuple(sorted(args.ws_lat)))
    init_frame()
    check_workspace()

    detector = make_detector(args.weights, args.source, args.width, args.height, args.conf,
                             args.class_name, args.calib, show=not args.no_view)
    try:
        {"detect": run_detect, "calibrate": run_calibrate, "refine": run_refine, "pick": run_pick,
         "box": run_box}[args.mode](args, detector)
    finally:
        close_detector(detector)