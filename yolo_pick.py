"""Red block detection -> RL grasp on the SO-100. Built on yolo_detect.py.

    python yolo_pick.py --make-sheet                              # once: print aruco_mat.pdf at 100 % scale
    python yolo_pick.py --calibrate-camera --source usb1          # once: measure the lens -> camera.yml
    python yolo_pick.py --make-tool-marker                        # once: print the gripper marker
    python yolo_pick.py --calibrate-tip --source usb1             # once: teach the grasp point -> tool.json
    python yolo_pick.py --model best.pt --source usb1             # dry run: the grasp happens in the MuJoCo twin only
    python yolo_pick.py --model best.pt --source usb1 --viewer    # same, watching the twin
    python yolo_pick.py --model best.pt --source usb1 --live      # real arm

Window keys: g = grab, q = quit, s = pause, p = save picture.
The arm must be in its stowed pose when the script starts. Needs opencv-python >= 4.7.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

import mat_vision as mv

# Define and parse user input arguments
parser = argparse.ArgumentParser()
parser.add_argument('--model', help='Path to YOLO model file (e.g. "runs/detect/train/weights/best.pt")')
parser.add_argument('--source', default='usb1', help='USB camera ("usb1"), or a video / image file for testing')
parser.add_argument('--thresh', type=float, default=0.5, help='Minimum confidence threshold')
parser.add_argument('--resolution', default='1280x720', help='Camera capture resolution, WxH')
parser.add_argument('--record', action='store_true', help='Save the annotated feed to demo1.avi')
parser.add_argument('--class-name', default=None, help='YOLO class of the red block (default: any class)')
parser.add_argument('--make-sheet', action='store_true', help='Write aruco_mat.pdf and exit')
parser.add_argument('--mat-fwd', type=float, default=0.12, help='Mat centre, metres forward of the base pan axis')
parser.add_argument('--mat-right', type=float, default=0.18, help='Mat centre, metres right of it (negative = left)')
parser.add_argument('--hfov', type=float, default=60.0, help="Camera's horizontal field of view in degrees")
parser.add_argument('--camera', default='camera.yml', help='Lens calibration file (used if it exists)')
parser.add_argument('--calibrate-camera', action='store_true', help='Create the lens calibration file and exit')
parser.add_argument('--show-rejected', action='store_true', help='Also draw marker candidates that were rejected')
parser.add_argument('--cube-size', type=float, default=0.04, help='Edge of the real cube (m)')
parser.add_argument('--make-tool-marker', action='store_true', help='Write tool_marker.pdf and exit')
parser.add_argument('--calibrate-tip', action='store_true', help='Teach the grasp point for camera feedback and exit')
parser.add_argument('--tool-file', default='tool.json')
parser.add_argument('--correction-file', default='arm_correction.json', help='Learned aim correction')
parser.add_argument('--no-feedback', action='store_true', help='Do not correct the aim from the camera')
parser.add_argument('--finger-shift', type=float, default=None,
                    help='mm to move the gripper toward its fixed finger side (default: cube size minus 30 mm)')
parser.add_argument('--policy', default='best_grasp_policy')
parser.add_argument('--action-scale', type=float, default=0.4)
parser.add_argument('--port', default=None)
parser.add_argument('--live', action='store_true', help='Send real servo commands (default: dry run)')
parser.add_argument('--viewer', action='store_true', help='Show the MuJoCo twin')
parser.add_argument('--no-selftest', action='store_true')
parser.add_argument('--hold-margin', type=float, default=5.0, help='Jaw reading above command that means "holding"')
args = parser.parse_args()

if args.make_sheet:
    mv.make_sheet()
    print('Wrote aruco_mat.pdf. Print at 100 % ("actual size") and check the 100 mm line with a ruler.')
    sys.exit(0)

if args.make_tool_marker:
    mv.make_tool_marker()
    print('Wrote tool_marker.pdf. Print at 100 %: each black square must be 30 mm.')
    sys.exit(0)

resW, resH = [int(v) for v in args.resolution.split('x')]
if args.calibrate_tip:
    if not args.source.startswith('usb'):
        print('ERROR: --calibrate-tip needs a USB camera.')
        sys.exit(1)
    tip_cap = cv2.VideoCapture(int(args.source[3:]), cv2.CAP_DSHOW)
    tip_cap.set(3, resW)
    tip_cap.set(4, resH)
    lens = mv.load_camera(args.camera, int(tip_cap.get(3)), int(tip_cap.get(4))) if os.path.exists(args.camera) else None
    # only the camera <-> sheet relation matters here, so no robot (and nothing powering the servos) is needed
    mv.calibrate_tip(tip_cap, mv.Mat([0, 0], [-1, 0], [0, 1], 0.0, 0.0, 0.0, args.hfov, lens), args.tool_file)
    tip_cap.release()
    cv2.destroyAllWindows()
    sys.exit(0)
if args.calibrate_camera:
    if not args.source.startswith('usb'):
        print('ERROR: --calibrate-camera needs a USB camera.')
        sys.exit(1)
    lens_cap = cv2.VideoCapture(int(args.source[3:]), cv2.CAP_DSHOW)
    lens_cap.set(3, resW)
    lens_cap.set(4, resH)
    mv.calibrate_camera(lens_cap, args.camera)
    lens_cap.release()
    cv2.destroyAllWindows()
    sys.exit(0)

# Check if model file exists and is valid
if not args.model or not os.path.exists(args.model):
    print('ERROR: Model path is invalid or model was not found (--model).')
    sys.exit(1)
if args.live and not args.source.startswith('usb'):
    print('ERROR: --live needs a USB camera; a saved file cannot show where the cube is now.')
    sys.exit(1)

# Robot code (imported here so --make-sheet works without it)
import mujoco
import rl_hardware_bridge as rlhw
import grasp_env as ge
import hardware_bridge as hb
import main as sim_main
import planner_actuators as pa

OBJECT = 'red_block'

# Load the YOLO model and labelmap
yolo = YOLO(args.model, task='detect')
labels = yolo.names

# Load or initialize image source
cap, still = None, None
if args.source.startswith('usb'):
    cap = cv2.VideoCapture(int(args.source[3:]), cv2.CAP_DSHOW)
    cap.set(3, resW)
    cap.set(4, resH)
elif os.path.splitext(args.source)[1].lower() in ('.jpg', '.jpeg', '.png', '.bmp'):
    still = cv2.imread(args.source)
else:
    cap = cv2.VideoCapture(args.source)
if still is None and (cap is None or not cap.isOpened()):
    print(f'ERROR: could not open source {args.source}')
    sys.exit(1)

# Robot: policy + MuJoCo twin + hardware bridge
rl_hw = rlhw.make_rl_hardware_bridge(
    model_path=args.policy, action_scale=args.action_scale, port=args.port or hb.DEFAULT_PORT,
    dry_run=not args.live, run_selftest=not args.no_selftest)
model, data, amap, arm = rl_hw['model'], rl_hw['data'], rl_hw['amap'], rl_hw['arm']
feedback = args.live and not args.no_feedback and os.path.exists(args.tool_file)
auto_shift = 0.0 if feedback else max(0.0, args.cube_size * 1000 - 30)      # feedback was taught the grasp point
shift_mm = args.finger_shift if args.finger_shift is not None else auto_shift
rl_hw['side_shift'] = shift_mm / 1000
print(f'[Pick] cube {args.cube_size * 1000:.0f} mm, finger shift {shift_mm:.0f} mm')
for name in pa.OBJECT_SPECS:                       # remove the random objects the simulator starts with
    sim_main.park_object(rl_hw['sim'], name)
mujoco.mj_forward(model, data)

# Arm frame: origin = the base's pan axis, forward = reach direction at pan 0
pan_xy = data.xanchor[int(model.actuator_trnid[arm['act_ids'][0], 0])][:2].copy()
yaw0 = np.radians(pa.ARM_MOUNT[rl_hw['side']][2])
FWD = np.array([np.sin(yaw0), -np.cos(yaw0)])
RIGHT = np.array([FWD[1], -FWD[0]])
if still is not None:
    frame_w, frame_h = still.shape[1], still.shape[0]
else:
    frame_w, frame_h = int(cap.get(3)), int(cap.get(4))
camera = mv.load_camera(args.camera, frame_w, frame_h) if os.path.exists(args.camera) else None
print(f'[Cam] lens: {args.camera}' if camera else f'[Cam] lens not calibrated; assuming {args.hfov:.0f} deg field of view')
mat = mv.Mat(pan_xy, FWD, RIGHT, pa.TABLE_TOP_Z, args.mat_fwd, args.mat_right, args.hfov, camera)

viewer = None
if args.viewer:
    import mujoco.viewer
    viewer = mujoco.viewer.launch_passive(model, data)
    send_original = rlhw.send_sim_ctrl_to_hardware

    def send_and_sync(*a, **k):
        send_original(*a, **k)
        viewer.sync()
    rlhw.send_sim_ctrl_to_hardware = send_and_sync

bbox_colors = [(164,120,87), (68,148,228), (93,97,209), (178,182,133), (88,159,106),
               (96,202,231), (159,124,168), (169,162,241), (98,118,150), (172,176,184)]
WINDOW = 'YOLO detection results'


def arm_frame(xy):
    rel = np.asarray(xy) - pan_xy
    return float(rel @ FWD), float(rel @ RIGHT)


def observe_tip(samples=5, timeout=3.0):
    """World position of the grasp point from the gripper marker, or None."""
    for _ in range(6):
        cap.grab()
    points, t0 = [], time.monotonic()
    while len(points) < samples and time.monotonic() - t0 < timeout:
        frame = read_frame()
        if frame is None:
            break
        tool = mat.find_tool(frame) if mat.ready else None     # sheet pose stays as it was when the cube was read
        if tool is not None:
            points.append(mat.tool_point(tool, tool_offset))
        cv2.imshow(WINDOW, frame)
        cv2.waitKey(1)
    return np.median(points, axis=0) if len(points) >= 3 else None


if feedback:
    with open(args.tool_file) as f:
        tool_offset = np.array(json.load(f)['offset'])
    rl_hw['observe_tip'] = observe_tip
    rl_hw['correction_file'] = args.correction_file
    if os.path.exists(args.correction_file):
        with open(args.correction_file) as f:
            rl_hw['correction'] = np.array(json.load(f), dtype=float).reshape(2, 3)
        rl_hw['low_learned'] = True
    print(f'[Feedback] on; starting correction (grasp, hover) {np.round(rl_hw["correction"] * 1000).tolist()} mm')
elif args.live and not args.no_feedback:
    print(f'[Feedback] off: no {args.tool_file}. Run --calibrate-tip first.')


def why_not(xy):
    """Reason the arm should not go for this spot, or None."""
    d = float(np.linalg.norm(np.asarray(xy) - arm['base_xy']))
    if pa.dist_to_bin(np.asarray(xy)) <= pa.BIN_RADIUS:
        return 'in the bin'
    if not ge.REACH_MIN <= d <= ge.REACH_MAX:
        return f'out of reach ({d * 100:.0f} cm from base)'
    return None


def read_frame():
    if still is not None:
        return still.copy()
    ret, frame = cap.read()
    return frame if ret else None


def detect(frame):
    """Template inference loop on one frame -> (annotated copy, best box or None)."""
    view = frame.copy()
    mat.update(frame)
    detections = yolo(frame, verbose=False)[0].boxes
    best, object_count = None, 0

    for i in range(len(detections)):
        xmin, ymin, xmax, ymax = detections[i].xyxy.cpu().numpy().squeeze().astype(int).tolist()
        classidx = int(detections[i].cls.item())
        classname = labels[classidx]
        conf = detections[i].conf.item()
        if conf <= args.thresh or (args.class_name and classname != args.class_name):
            continue
        color = bbox_colors[classidx % 10]
        cv2.rectangle(view, (xmin, ymin), (xmax, ymax), color, 2)
        cv2.putText(view, f'{classname}: {int(conf * 100)}%', (xmin, max(ymin - 7, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        object_count += 1
        if best is None or conf > best[0]:
            best = (conf, (xmin, ymin, xmax, ymax))

    if mat.ids is not None:
        cv2.aruco.drawDetectedMarkers(view, mat.corners, mat.ids)
    if args.show_rejected and len(mat.rejected):
        cv2.aruco.drawDetectedMarkers(view, mat.rejected, borderColor=(100, 0, 255))
    status = f'Objects: {object_count} | markers: {mat.seen}/4 | '
    if not mat.ready:
        status += 'NOT CALIBRATED (show the mat)'
    else:
        status += f'cal error {mat.error_px:.1f}px'
        # Arm frame drawn on the image: the dot must sit on the real base's rotation axis.
        c = mat.project([[mat.centre[0], mat.centre[1], pa.TABLE_TOP_Z]])[0]
        if np.all(np.abs(c) < 1e5):               # should sit on the sheet's printed centre cross
            cv2.drawMarker(view, (int(c[0]), int(c[1])), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
        ends = [pan_xy, pan_xy + 0.06 * FWD, pan_xy + 0.06 * RIGHT]
        o, f, r = mat.project([[p[0], p[1], pa.TABLE_TOP_Z] for p in ends])
        if np.all(np.abs([o, f, r]) < 1e5):
            o, f, r = [tuple(int(v) for v in p) for p in (o, f, r)]
            cv2.arrowedLine(view, o, f, (255, 120, 0), 2)
            cv2.arrowedLine(view, o, r, (0, 120, 255), 2)
            cv2.circle(view, o, 5, (255, 255, 255), -1)
        if best:
            x1, y1, x2, y2 = best[1]
            xy = mat.on_plane(((x1 + x2) / 2, (y1 + y2) / 2), pa.TABLE_TOP_Z + args.cube_size / 2)
            fw, rt = arm_frame(xy)
            reason = why_not(xy)
            cv2.putText(view, f'fwd {fw * 100:.1f} cm, right {rt * 100:.1f} cm | {reason or "OK: press g"}',
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if reason else (0, 200, 0), 2)
    cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return view, best[1] if best else None


def read_cube(samples=3, timeout=5.0):
    """Median pose over several fresh frames -> (xy, yaw), or None."""
    if still is None and args.source.startswith('usb'):
        for _ in range(6):                          # drop frames buffered while the arm was moving
            cap.grab()
    xys, yaws, t0 = [], [], time.monotonic()
    while len(xys) < samples and time.monotonic() - t0 < timeout:
        frame = read_frame()
        if frame is None:
            break
        view, box = detect(frame)
        cv2.imshow(WINDOW, view)
        cv2.waitKey(1)
        if box is None or not mat.ready:
            continue
        xy, yaw, _ = mat.fit_cube(frame, box, args.cube_size)
        xys.append(xy)
        if yaw is not None:
            yaws.append(yaw)
    if len(xys) < samples:
        return None
    if not yaws:
        print(f'[Cam] could not fit the cube outline: red pixels fill {mat.red:.0%} of the box (need 20%), '
              f'outline overlap {mat.score:.0%} (need 60%). Saved fit_debug.png; assuming yaw 0')
        return np.median(xys, axis=0), 0.0
    a = 4 * np.array(yaws)                          # a cube repeats every 90 degrees
    return np.median(xys, axis=0), float(np.arctan2(np.sin(a).mean(), np.cos(a).mean()) / 4)


def is_holding():
    """Is the jaw being held open by something? (dry run: ask the twin)"""
    robot = rl_hw['hw']['robot']
    if robot is None:
        near = np.linalg.norm(pa.fingertip(data, arm) - data.body(OBJECT).xpos) < ge.NEAR
        return bool(near and pa.gripper_holding(data, amap, rl_hw['side']))
    time.sleep(0.5)                                 # let the servo settle
    base = rl_hw['hw']['base']['gripper.pos']
    commanded = rl_hw['hw']['current']['gripper.pos'] - base
    measured = float(robot.get_observation()['gripper.pos']) - base
    print(f'[Grip] commanded {commanded:.1f}, measured {measured:.1f}')
    return measured > commanded + args.hold_margin


def perceive(name):
    """What rlhw.run_multi_attempt_grasp asks between moves."""
    at_home = np.max(np.abs(data.ctrl - amap['home'])) < 0.05
    if not at_home and pa.gripper_is_closed(amap, arm, data.ctrl):
        return {'visible': False, 'held': is_holding()}          # just finished an attempt
    if not at_home:                                              # just retreated: get out of the camera's view
        rlhw.move_sim_and_hardware(rl_hw, amap['home'].copy(), 2.0)
        time.sleep(0.5)
    obs = read_cube()
    if obs is None or why_not(obs[0]):
        return {'visible': False}
    xy, yaw = obs
    sim_main.place_object(rl_hw['sim'], name, xy, yaw)          # keep the twin's cube where the real one is
    mujoco.mj_forward(model, data)
    for _ in range(100):
        mujoco.mj_step(model, data)
    return {'visible': True, 'xy': (float(xy[0]), float(xy[1])), 'yaw': yaw, 'held': False, 'in_bin': False}


def pick():
    obs = read_cube()
    if obs is None:
        print('[Pick] no steady reading: need the mat (2+ markers) and the cube in view')
        return
    xy, yaw = obs
    fw, rt = arm_frame(xy)
    print(f'[Pick] cube fwd {fw * 100:.1f} cm, right {rt * 100:.1f} cm, yaw {np.degrees(yaw):.0f} deg')
    if why_not(xy):
        print(f'[Pick] not attempting: {why_not(xy)}')
        return
    if args.live and input('[Pick] Enter = move the arm, n = cancel: ').strip().lower() == 'n':
        return
    ok = rlhw.run_multi_attempt_grasp(rl_hw, OBJECT, perceive)
    print('[Pick] done: cube in the bin' if ok else '[Pick] grasp failed')


recorder = None
avg_frame_rate, frame_rate_buffer = 0.0, []
try:
    rlhw.connect(rl_hw)
    # Begin inference loop
    while True:
        t_start = time.perf_counter()
        frame = read_frame()
        if frame is None:
            print('No more frames (end of file, or the camera disconnected).')
            break
        view, _ = detect(frame)
        cv2.putText(view, f'FPS: {avg_frame_rate:0.1f}', (10, view.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(WINDOW, view)
        if args.record:
            if recorder is None:
                recorder = cv2.VideoWriter('demo1.avi', cv2.VideoWriter_fourcc(*'MJPG'), 30,
                                           (view.shape[1], view.shape[0]))
            recorder.write(view)

        key = cv2.waitKey(5) & 0xFF
        if key in (ord('q'), ord('Q')):
            break
        elif key in (ord('s'), ord('S')):
            cv2.waitKey()
        elif key in (ord('p'), ord('P')):
            cv2.imwrite('capture.png', view)
        elif key in (ord('g'), ord('G')):
            pick()

        frame_rate_buffer = (frame_rate_buffer + [1 / max(time.perf_counter() - t_start, 1e-6)])[-200:]
        avg_frame_rate = float(np.mean(frame_rate_buffer))
finally:
    rlhw.stop(rl_hw)
    if cap is not None:
        cap.release()
    if recorder is not None:
        recorder.release()
    if viewer is not None:
        viewer.close()
    cv2.destroyAllWindows()
