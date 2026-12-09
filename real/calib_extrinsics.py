import argparse
import time

import cv2
import numpy as np

from real.config import CALIB_DICT, EXTRINSICS, PAN_AXIS_X, TABLE_MARKER, TABLE_MARKER_ID
from real.vision import load_intrinsics, make_detector, square_points, to_T

HOW_TO_PLACE = f"""
Table marker: {CALIB_DICT} ID {TABLE_MARKER_ID}, printed side {TABLE_MARKER * 1000:.2f} mm, taped FLAT on the table.

Robot frame (same as the sim): origin on the table under the shoulder_pan axis,
  +x = straight ahead, the direction the arm points at shoulder_pan = 0
  +y = the robot's left,  +z = up.

Place the marker so that, reading it upright, its RIGHT edge points along robot +x (forward)
and its TOP edge points along robot +y (left). Equivalently: stand on the robot's right side
facing the robot's left, and the marker reads upright.

Measure the marker CENTER from the point on the table directly under the shoulder_pan axis
(x forward, y left, in meters). If you cannot align the marker, measure its rotation about
+z (counter-clockwise from above, degrees) and pass it with --yaw.
"""


def ask_float(msg, default=None):
    while True:
        s = input(msg).strip()
        if not s and default is not None:
            return default
        try:
            return float(s)
        except ValueError:
            print("  a number please")


def main():
    ap = argparse.ArgumentParser(description="Camera pose in the robot base frame from the table marker")
    ap.add_argument("--x", type=float, default=None, help="marker center x from the pan axis, m (forward)")
    ap.add_argument("--y", type=float, default=None, help="marker center y from the pan axis, m (left)")
    ap.add_argument("--yaw", type=float, default=0.0, help="marker rotation about +z vs the base axes, deg")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--no-view", action="store_true")
    a = ap.parse_args()
    print(HOW_TO_PLACE)
    x = a.x if a.x is not None else ask_float("marker center x from the pan axis (m, forward): ")
    y = a.y if a.y is not None else ask_float("marker center y from the pan axis (m, left): ")

    from real.camera import Camera
    K, dist, size = load_intrinsics()
    cam = Camera()
    if tuple(cam.size) != tuple(size):
        cam.close()
        raise SystemExit(f"camera gives {cam.size}, intrinsics were calibrated at {size}: recalibrate or fix camera.json")
    det = make_detector(CALIB_DICT)
    viewer = None
    if not a.no_view:
        from real.view import Viewer
        viewer = Viewer("table marker: hold still")
    corners_all, last_n = [], -1
    t0 = time.time()
    try:
        while len(corners_all) < a.frames:
            frame, _, n = cam.read()
            if n == last_n:
                time.sleep(0.005)
                continue
            last_n = n
            corners, ids, _ = det.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            found = None
            if ids is not None:
                for c, i in zip(corners, ids.ravel()):
                    if i == TABLE_MARKER_ID:
                        found = c.reshape(4, 2)
            if found is not None:
                corners_all.append(found)
            if viewer is not None:
                vis = frame.copy()
                if ids is not None:
                    cv2.aruco.drawDetectedMarkers(vis, corners, ids)
                if "q" in viewer.show(vis, [f"ID {TABLE_MARKER_ID}: {len(corners_all)}/{a.frames} frames"]):
                    raise SystemExit("quit")
            if time.time() - t0 > 20 and len(corners_all) == 0:
                raise SystemExit(f"no {CALIB_DICT} ID {TABLE_MARKER_ID} seen in 20 s")
    finally:
        cam.close()
        if viewer is not None:
            viewer.close()

    C = np.array(corners_all)
    jitter = float(np.max(np.std(C, axis=0)))
    img = C.mean(0).astype(np.float64)
    obj = square_points(TABLE_MARKER)
    _, rvs, tvs, errs = cv2.solvePnPGeneric(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    i = int(np.argmin(np.ravel(errs)))
    rv, tv = cv2.solvePnPRefineLM(obj, img, K, dist, rvs[i].copy(), tvs[i].copy())
    R, _ = cv2.Rodrigues(rv)
    T_cam_marker = to_T(R, tv)
    proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
    reproj = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, 1))))
    ratio = float(np.ravel(errs)[1 - i] / max(np.ravel(errs)[i], 1e-9)) if len(errs) > 1 else np.inf

    c, s = np.cos(np.radians(a.yaw)), np.sin(np.radians(a.yaw))
    T_base_marker = to_T(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), [PAN_AXIS_X + x, y, 0.0])
    T_base_cam = T_base_marker @ np.linalg.inv(T_cam_marker)
    cam_pos = T_base_cam[:3, 3]
    view_dir = T_base_cam[:3, 2]
    dist_m = float(np.linalg.norm(tv))
    print(f"\nmarker seen in {len(C)} frames, corner jitter {jitter:.2f} px, reprojection {reproj:.2f} px, "
          f"IPPE ambiguity ratio {ratio:.1f} (higher = less ambiguous)")
    print(f"marker {dist_m * 100:.1f} cm from the camera")
    print(f"camera in the robot frame: x {cam_pos[0] * 100:+.1f} y {cam_pos[1] * 100:+.1f} z {cam_pos[2] * 100:+.1f} cm, "
          f"looking along {np.round(view_dir, 2)} ({np.degrees(np.arcsin(-view_dir[2])):.0f} deg below horizontal)")
    if cam_pos[2] <= 0:
        raise SystemExit("camera comes out BELOW the table: the marker orientation or the offset is wrong. Nothing saved.")
    if ratio < 2:
        print("WARNING: the two IPPE solutions are close (marker seen nearly head-on or too small): tilt the camera view "
              "or use a bigger marker if the hover test is off")
    np.savez(EXTRINSICS, T_base_cam=T_base_cam, T_cam_marker=T_cam_marker, marker_xy=np.array([x, y]), marker_yaw_deg=a.yaw,
             reproj_px=reproj, created=time.time())
    print(f"saved {EXTRINSICS}. The table marker can be removed now. If the camera moves, run this again.")


if __name__ == "__main__":
    main()
