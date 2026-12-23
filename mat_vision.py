"""Camera geometry for yolo_pick.py: printed marker mat -> camera pose -> cube position and yaw.

The four ArUco markers have known positions relative to the arm, so the camera pose is solved from any
single frame (and re-solved automatically if the camera is bumped). No clicking, no jogging the arm.
"""
import json

import cv2
import numpy as np

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
PARAMS = cv2.aruco.DetectorParameters()
PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX     # sub-pixel corners -> steadier pose
DETECTOR = cv2.aruco.ArucoDetector(DICT, PARAMS)
MARKER = 0.035   # black square side (m)
HALF = 0.070     # marker centres sit at +-HALF from the mat centre (m)
# marker id -> centre as (right, forward) from the mat centre
TOOL_ID, TOOL_SIZE = 10, 0.030      # the small marker stuck on the gripper
CENTRES = {0: (-HALF, HALF), 1: (HALF, HALF), 2: (HALF, -HALF), 3: (-HALF, -HALF)}


def marker_corners(i):
    """Corners of marker i as (right, forward) from the mat centre, in ArUco order TL, TR, BR, BL."""
    r, f = CENTRES[i]
    d = MARKER / 2
    return [(r - d, f + d), (r + d, f + d), (r + d, f - d), (r - d, f - d)]


def make_board(to_3d):
    """cv2.aruco.Board of the printed sheet; to_3d maps (right, forward) to a 3D point."""
    points = [np.array([to_3d(r, f) for r, f in marker_corners(i)], np.float32) for i in CENTRES]
    return cv2.aruco.Board(points, DICT, np.array(list(CENTRES)))


def load_camera(path, width, height):
    """(camera_matrix, distortion) from an OpenCV .yml file, or None."""
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        return None
    size = int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real())
    K, dist = fs.getNode("camera_matrix").mat(), fs.getNode("distortion_coefficients").mat()
    fs.release()
    if size != (width, height):
        print(f"[Cam] {path} was made at {size[0]}x{size[1]}, not {width}x{height}; ignoring it")
        return None
    return K, dist


def calibrate_camera(cap, path="camera.yml", needed=15):
    """Measure the lens from several views of a loose copy of the sheet. Space = capture, q = cancel."""
    board = make_board(lambda r, f: (r, f, 0.0))
    objects, images = [], []
    print(f"Hold a second printout flat on something stiff. Capture {needed} different views: tilted about 30-45 "
          f"degrees in different directions, near and far, and into every corner of the picture.")
    while len(objects) < needed:
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError("Camera stopped giving frames")
        corners, ids, _ = DETECTOR.detectMarkers(frame)
        view = frame.copy()
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(view, corners, ids)
        cv2.putText(view, f"views {len(objects)}/{needed} | space = capture, q = cancel", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("camera calibration", view)
        key = cv2.waitKey(10) & 0xFF
        if key == ord("q"):
            return False
        if key == ord(" ") and ids is not None and len(ids) >= 3:
            obj, img = board.matchImagePoints(corners, ids)
            objects.append(obj)
            images.append(img)
    size = (frame.shape[1], frame.shape[0])
    rms, K, dist, _, _ = cv2.calibrateCamera(objects, images, size, None, None, flags=cv2.CALIB_FIX_K3)
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", size[0])
    fs.write("image_height", size[1])
    fs.write("camera_matrix", K)
    fs.write("distortion_coefficients", dist)
    fs.write("rms_px", rms)
    fs.release()
    hfov = np.degrees(2 * np.arctan(size[0] / 2 / K[0, 0]))
    print(f"Saved {path}: error {rms:.2f} px, horizontal field of view {hfov:.0f} deg"
          + ("" if rms < 1.0 else "  -- above 1 px, redo it with sharper, more varied views"))
    return True


def make_sheet(path="aruco_mat.pdf", dpi=300):
    """Write the A4 mat. Print at 100 % / "actual size"."""
    from PIL import Image

    def px(m):
        return int(round(m / 0.0254 * dpi))

    w, h = px(0.210), px(0.297)
    page = np.full((h, w), 255, np.uint8)
    cx, cy, s = w // 2, h // 2, px(MARKER)
    for i, (r, f) in CENTRES.items():
        x, y = cx + px(r) - s // 2, cy - px(f) - s // 2
        page[y:y + s, x:x + s] = cv2.aruco.generateImageMarker(DICT, i, s)
    cv2.drawMarker(page, (cx, cy), 160, cv2.MARKER_CROSS, px(0.012), 3)
    cv2.arrowedLine(page, (cx, px(0.050)), (cx, px(0.020)), 0, 8, tipLength=0.25)
    cv2.putText(page, "AWAY FROM ARM (forward)", (cx - px(0.045), px(0.058)), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 0, 4)
    y = h - px(0.030)
    cv2.line(page, (cx - px(0.05), y), (cx + px(0.05), y), 0, 6)
    cv2.putText(page, "this line must measure 100 mm", (cx - px(0.045), y + px(0.010)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3)
    Image.fromarray(page).save(path, resolution=dpi)


def save_debug(crop, mask, outline=None):
    """fit_debug.png: camera crop | same crop with "red" pixels in green and the best cube outline in blue."""
    marked = crop.copy()
    marked[mask > 0] = (0, 255, 0)
    if outline is not None:
        cv2.polylines(marked, [cv2.convexHull(np.round(outline).astype(np.int32))], True, (255, 0, 0), 1)
    both = np.hstack([crop, marked])
    cv2.imwrite("fit_debug.png", cv2.resize(both, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))


def make_tool_marker(path="tool_marker.pdf", dpi=300):
    """A4 page with two copies of the 30 mm gripper marker (cut out with the white border)."""
    from PIL import Image

    def px(m):
        return int(round(m / 0.0254 * dpi))

    page = np.full((px(0.297), px(0.210)), 255, np.uint8)
    s = px(TOOL_SIZE)
    for x in (px(0.050), px(0.120)):
        y = px(0.040)
        page[y:y + s, x:x + s] = cv2.aruco.generateImageMarker(DICT, TOOL_ID, s)
        cv2.rectangle(page, (x - px(0.005), y - px(0.005)), (x + s + px(0.005), y + s + px(0.005)), 160, 2)
    Image.fromarray(page).save(path, resolution=dpi)


def calibrate_tip(cap, mat, path, height=0.016, captures=3):
    """Teach where the grasp point is relative to the gripper marker, by holding the gripper on the cube."""
    target = np.array([mat.centre[0], mat.centre[1], mat.table_z + height])
    offsets = []
    print("Cube on the centre cross. With the arm unpowered, hold the open gripper around it exactly as a good grab "
          "looks: fixed finger about 5 mm clear of one side. Space = capture, q = cancel. Turn the gripper a little "
          "differently each time.")
    while len(offsets) < captures:
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError("Camera stopped giving frames")
        mat.update(frame)
        found = mat.ready and mat.find_tool(frame) is not None
        view = frame.copy()
        cv2.putText(view, f"capture {len(offsets) + 1}/{captures} | gripper marker: {'OK' if found else 'NOT SEEN'}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0) if found else (0, 0, 255), 2)
        cv2.imshow("tip calibration", view)
        key = cv2.waitKey(10) & 0xFF
        if key == ord("q"):
            return False
        if key == ord(" ") and found:
            samples = []
            for _ in range(8):
                ret, frame = cap.read()
                tool = mat.find_tool(frame) if ret else None
                if tool is not None:
                    samples.append(mat.tool_offset(tool, target))
            if samples:
                offsets.append(np.median(samples, axis=0))
    offset = np.mean(offsets, axis=0)
    spread = max(float(np.linalg.norm(o - offset)) for o in offsets) * 1000
    with open(path, "w") as f:
        json.dump({"offset": offset.tolist()}, f)
    print(f"Saved {path}. The captures agree within {spread:.0f} mm"
          + ("" if spread <= 8 else " -- too far apart; redo it, holding the gripper the same way each time"))
    return True


class Mat:
    """Camera pose relative to the robot, from the markers. All 3D points are in the simulator world frame."""

    def __init__(self, pan_xy, fwd, right, table_z, mat_fwd, mat_right, hfov_deg=60.0, camera=None):
        self.fwd, self.right = np.asarray(fwd, float), np.asarray(right, float)
        self.table_z = float(table_z)
        self.centre = np.asarray(pan_xy, float) + mat_fwd * self.fwd + mat_right * self.right
        self.hfov = np.radians(hfov_deg)
        self.K = self.rvec = self.tvec = None
        self.seen, self.error_px = 0, None
        self.camera, self.dist = camera, np.zeros(5)
        self.corners, self.ids, self.rejected = (), None, ()
        self.board = make_board(self._on_table)

    @property
    def ready(self):
        return self.rvec is not None

    def _on_table(self, r, f):
        xy = self.centre + r * self.right + f * self.fwd
        return (xy[0], xy[1], self.table_z)

    def update(self, frame):
        """Re-solve the camera pose if at least two markers are visible; otherwise keep the last one."""
        corners, ids, rejected = DETECTOR.detectMarkers(frame)
        h, w = frame.shape[:2]
        if self.camera is not None:                       # measured lens (camera.yml)
            K, dist = self.camera
        else:                                             # guess from the field of view, no distortion
            f = (w / 2) / np.tan(self.hfov / 2)
            K, dist = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float), np.zeros(5)
        if ids is not None and len(rejected):             # look again for missed markers where the board says
            corners, ids, rejected, _ = DETECTOR.refineDetectedMarkers(
                frame, self.board, corners, ids, rejected, K, dist)
        self.corners, self.ids, self.rejected = corners, ids, rejected
        self.seen = 0
        if ids is None:
            return
        world, image = self.board.matchImagePoints(corners, ids)
        self.seen = 0 if world is None else len(world) // 4
        if self.seen < 2:
            return
        ok, rvec, tvec = cv2.solvePnP(world, image, K, dist)
        if not ok:
            return
        proj = cv2.projectPoints(world, rvec, tvec, K, dist)[0]
        # reshape both: matchImagePoints returns (N,2) or (N,1,2) depending on the OpenCV version
        error = float(np.linalg.norm(proj.reshape(-1, 2) - image.reshape(-1, 2), axis=1).mean())
        camera_z = float((-cv2.Rodrigues(rvec)[0].T @ tvec)[2, 0])
        if error < 6.0 and camera_z > self.table_z:
            self.K, self.dist, self.rvec, self.tvec, self.error_px = K, dist, rvec, tvec, error

    def find_tool(self, frame):
        """Pose (R, t) of the gripper marker in the camera, or None."""
        corners, ids, _ = DETECTOR.detectMarkers(frame)
        if ids is None or TOOL_ID not in ids.ravel():
            return None
        image = corners[list(ids.ravel()).index(TOOL_ID)].reshape(4, 2)
        d = TOOL_SIZE / 2
        square = np.array([[-d, d, 0], [d, d, 0], [d, -d, 0], [-d, -d, 0]], np.float32)
        ok, rvec, tvec = cv2.solvePnP(square, image, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        return (cv2.Rodrigues(rvec)[0], tvec.ravel()) if ok else None

    def tool_point(self, tool, offset):
        """World position of the grasp point, given the marker pose."""
        R, t = tool
        return cv2.Rodrigues(self.rvec)[0].T @ (R @ np.asarray(offset) + t - self.tvec.ravel())

    def tool_offset(self, tool, point):
        """Inverse of tool_point: where a world point sits in the marker's own frame."""
        R, t = tool
        return R.T @ (cv2.Rodrigues(self.rvec)[0] @ np.asarray(point) + self.tvec.ravel() - t)

    def project(self, points):
        return cv2.projectPoints(np.asarray(points, float), self.rvec, self.tvec, self.K, self.dist)[0][:, 0]

    def on_plane(self, uv, z):
        """World xy where the camera ray through pixel uv crosses height z."""
        R = cv2.Rodrigues(self.rvec)[0]
        cam = (-R.T @ self.tvec).ravel()
        x, y = cv2.undistortPoints(np.array([[uv]], float), self.K, self.dist)[0, 0]
        ray = R.T @ np.array([x, y, 1.0])
        return (cam + (z - cam[2]) / ray[2] * ray)[:2]

    def fit_cube(self, frame, box, size):
        """Slide and rotate a virtual cube until its outline best covers the red pixels in the YOLO box.

        Returns (xy, yaw, score). If the red mask is unusable, xy comes from the box centre and yaw is None.
        """
        x1, y1, x2, y2 = box
        start = self.on_plane(((x1 + x2) / 2, (y1 + y2) / 2), self.table_z + size / 2)
        x0, y0 = max(0, x1 - 15), max(0, y1 - 15)
        crop = frame[y0:y2 + 15, x0:x2 + 15]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 100, 50), (10, 255, 255)) | cv2.inRange(hsv, (170, 100, 50), (180, 255, 255))
        self.red = cv2.countNonZero(mask) / max((x2 - x1) * (y2 - y1), 1)     # share of the YOLO box
        self.score = 0.0
        if self.red < 0.2:
            save_debug(crop, mask)
            return start, None, 0.0

        half = size / 2
        cube = np.array([[a, b, c] for a in (-half, half) for b in (-half, half) for c in (0.0, size)])
        offsets = np.arange(-0.008, 0.0081, 0.002)
        best = (0.0, start, 0.0)
        for yaw in np.radians(np.arange(-45, 45, 3)):
            c, s = np.cos(yaw), np.sin(yaw)
            turned = cube @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            for dx in offsets:
                for dy in offsets:
                    xy = start + (dx, dy)
                    uv = self.project(turned + (xy[0], xy[1], self.table_z)) - (x0, y0)
                    canvas = np.zeros_like(mask)
                    cv2.fillConvexPoly(canvas, cv2.convexHull(np.round(uv).astype(np.int32)), 255)
                    union = cv2.countNonZero(canvas | mask)
                    score = cv2.countNonZero(canvas & mask) / max(union, 1)
                    if score > best[0]:
                        best = (score, xy, float(yaw))
        score, xy, yaw = best
        self.score = score
        if score < 0.6:
            c, s = np.cos(yaw), np.sin(yaw)
            turned = cube @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            save_debug(crop, mask, self.project(turned + (xy[0], xy[1], self.table_z)) - (x0, y0))
            return start, None, score
        return xy, yaw, score
