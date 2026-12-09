"""Standalone object detection test script (HSV color or Ollama VLM, no robot/IK)."""
import argparse
import colorsys
import json
import os
import time

import cv2
import numpy as np

DEFAULT_CAM_INDEX = int(os.environ.get("WEBCAM_INDEX", "1"))
IMG_W, IMG_H = 448, 336

# Default HSV targets (hue in degrees 0..360)
COLOR_TARGETS = {
    "red": {"hue": 0.0, "hue_tol": 15.0, "min_sat": 0.45, "min_val": 0.15},
    "blue": {"hue": 220.0, "hue_tol": 18.0, "min_sat": 0.45, "min_val": 0.15},
    "yellow": {"hue": 58.0, "hue_tol": 15.0, "min_sat": 0.45, "min_val": 0.20},
    "lime": {"hue": 90.0, "hue_tol": 15.0, "min_sat": 0.40, "min_val": 0.15},
    "cyan": {"hue": 185.0, "hue_tol": 15.0, "min_sat": 0.40, "min_val": 0.15},
    "purple": {"hue": 275.0, "hue_tol": 18.0, "min_sat": 0.40, "min_val": 0.15},
    "magenta": {"hue": 325.0, "hue_tol": 15.0, "min_sat": 0.40, "min_val": 0.15},
}

SIM_SHAPES = (
    "cube",
    "ball",
    "tee",
    "bracket",
    "mug",
    "dumbbell",
    "cross",
)

def open_cam(index=DEFAULT_CAM_INDEX, width=IMG_W, height=IMG_H):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera at index {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    return cap


def grab_rgb(cap, warmup=2):
    for _ in range(max(0, int(warmup))):
        cap.read()
    ok, bgr = cap.read()
    if not ok or bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _rgb_to_hsv(rgb):
    x = rgb.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx = x.max(axis=2)
    diff = mx - x.min(axis=2)

    h = np.zeros_like(mx)
    nz = diff > 1e-6
    is_r = (mx == r) & nz
    is_g = (mx == g) & nz & ~is_r
    is_b = nz & ~is_r & ~is_g

    h[is_r] = ((g - b)[is_r] / diff[is_r]) % 6.0
    h[is_g] = (b - r)[is_g] / diff[is_g] + 2.0
    h[is_b] = (r - g)[is_b] / diff[is_b] + 4.0

    s = np.where(mx > 1e-6, diff / np.maximum(mx, 1e-6), 0.0)
    return h * 60.0, s, mx

def draw_detections(rgb, detections):
    out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        cx, cy = [int(round(v)) for v in det["center"]]
        label = det.get("label") or det.get("name") or "unknown shape"
        is_unknown = label == "unknown shape"
        box_color = (0, 165, 255) if is_unknown else (0, 255, 0)

        if det.get("approx") is not None:
            cv2.polylines(out, [det["approx"]], isClosed=True, color=(255, 0, 0), thickness=2)
        cv2.rectangle(out, (x1, y1), (x2, y2), box_color, 1)
        cv2.circle(out, (cx, cy), 4, (0, 0, 255), -1)
        cv2.putText(
            out,
            label,
            (x1, max(14, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            box_color,
            1,
        )
    return out

def approx_shape_name(cnt, eps_ratio=0.02):
    """Approximate contour with cv2.approxPolyDP and return a shape name or None."""
    if cnt is None or len(cnt) < 3:
        return None
    peri = float(cv2.arcLength(cnt, True))
    if peri <= 1e-6:
        return None

    approx = cv2.approxPolyDP(cnt, eps_ratio * peri, True)
    if approx is None or len(approx) == 0:
        return None

    verts = len(approx)
    if verts == 3:
        return "triangle"
    if verts == 4:
        return "block"
    if verts == 5:
        return "pentagon"
    if verts == 6:
        return "bracket"
    if verts == 7 or verts == 8:
        return "tee"
    if 9 <= verts <= 14:
        return "half-circle"
    if verts > 14:
        return "ball"
    return None


def detect_colored_shapes(rgb, colors=COLOR_TARGETS, eps_ratio=0.02, min_area=120.0):
    """Detect colored objects and classify shape via approxPolyDP.

    Returns a list of dicts with keys: `label` (e.g. 'red block', 'blue ball',
    or 'unknown shape'), `color`, `shape`, `verts`, `center`, `bbox`, and `approx`.
    """
    hue, sat, val = _rgb_to_hsv(rgb)
    detections = []

    for color_name, cfg in colors.items():
        dh = np.abs((hue - cfg["hue"] + 180.0) % 360.0 - 180.0)
        mask = (
            (dh < cfg.get("hue_tol", 15.0))
            & (sat > cfg.get("min_sat", 0.45))
            & (val > cfg.get("min_val", 0.15))
        ).astype(np.uint8)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < min_area:
                continue

            peri = float(cv2.arcLength(cnt, True))
            approx = cv2.approxPolyDP(cnt, eps_ratio * peri, True) if peri > 1e-6 else None
            shape_name = approx_shape_name(cnt, eps_ratio=eps_ratio)

            if shape_name is None:
                label = "unknown shape"
            else:
                label = f"{color_name} {shape_name}"

            moments = cv2.moments(cnt)
            if abs(moments["m00"]) > 1e-6:
                cx = float(moments["m10"] / moments["m00"])
                cy = float(moments["m01"] / moments["m00"])
            else:
                x, y, w, h = cv2.boundingRect(cnt)
                cx, cy = x + w / 2.0, y + h / 2.0

            x, y, w, h = cv2.boundingRect(cnt)
            detections.append({
                "label": label,
                "color": color_name,
                "shape": shape_name or "unknown shape",
                "verts": 0 if approx is None else len(approx),
                "center": (round(cx, 1), round(cy, 1)),
                "bbox": (x, y, x + w, y + h),
                "approx": approx,
            })

    return detections


def main():
    ap = argparse.ArgumentParser(description="Test object detection alone (color or Ollama VLM).")
    ap.add_argument("--cam", type=int, default=DEFAULT_CAM_INDEX)
    ap.add_argument("--mode", choices=["color", "vlm"], default="color")
    ap.add_argument("--names", nargs="+", default=["red_block", "blue_ball", "yellow_block"])
    ap.add_argument("--save", type=str, default="detections.png")
    ap.add_argument("--loop", action="store_true", help="Continuously print detections in terminal.")
    args = ap.parse_args()

    cap = open_cam(index=args.cam)
    try:
        while True:
            t0 = time.perf_counter()
            rgb = grab_rgb(cap)
            if rgb is None:
                continue
            else:
                dets = detect_colored_shapes(rgb)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            if args.loop:
                summary = ", ".join(f"{d['name']}@{d['center']}" for d in dets) or "none"
                print(f"[{dt_ms:5.0f} ms] {summary}", end="\r", flush=True)
            else:
                print(f"Detected ({args.mode}, {dt_ms:.0f} ms):")
                print(json.dumps(dets, indent=2))
                cv2.imwrite(args.save, draw_detections(rgb, dets))
                print(f"Saved {args.save}")
                break
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cap.release()
def run_live_window(
    cam_index=DEFAULT_CAM_INDEX,
    mode="color",
    names=("red_block", "blue_ball", "yellow_block"),
):
    cap = open_cam(index=cam_index)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    win_name = f"Live Detection [{mode}] (press 'q' to quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    last_dets = []

    try:
        while True:
            rgb = grab_rgb(cap, warmup=0)
            if rgb is None:
                continue

            if mode == "color":
                last_dets = detect_colored_shapes(rgb)
            annotated_bgr = draw_detections(rgb, last_dets)
            cv2.imshow(win_name, annotated_bgr)

            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyWindow(win_name)

if __name__ == "__main__":
    run_live_window(cam_index=1, mode="color")