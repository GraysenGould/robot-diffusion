import time

import cv2
import numpy as np

from real.config import (CALIB_DICT, CHARUCO_MARKER, CHARUCO_SQUARE, CHARUCO_SQUARES, CUBE_DICT, CUBES, EXTRINSICS,
                         INTRINSICS, TABLE_MARKER, TABLE_MARKER_ID)


def make_detector(dict_name: str) -> cv2.aruco.ArucoDetector:
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name)), params)


def charuco_board() -> cv2.aruco.CharucoBoard:
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, CALIB_DICT))
    return cv2.aruco.CharucoBoard(CHARUCO_SQUARES, CHARUCO_SQUARE, CHARUCO_MARKER, d)


def square_points(side: float) -> np.ndarray:
    s = side / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)


def to_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def project_so3(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def load_intrinsics():
    if not INTRINSICS.exists():
        raise SystemExit(f"no {INTRINSICS}: run python -m real.calib_intrinsics first")
    d = np.load(INTRINSICS)
    return d["K"], d["dist"], tuple(int(v) for v in d["size"])


def load_extrinsics() -> np.ndarray:
    if not EXTRINSICS.exists():
        raise SystemExit(f"no {EXTRINSICS}: run python -m real.calib_extrinsics first")
    return np.load(EXTRINSICS)["T_base_cam"]


def marker_poses(corners, K, dist, side, prefer_upright_R=None):
    obj = square_points(side)
    out = []
    for c in corners:
        img = c.reshape(4, 2).astype(np.float64)
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        sols = []
        for rv, tv, e in zip(rvecs, tvecs, np.ravel(errs)):
            R, _ = cv2.Rodrigues(rv)
            sols.append((float(e), R, tv.ravel()))
        sols.sort(key=lambda s: s[0])
        best = sols[0]
        if prefer_upright_R is not None and len(sols) > 1:
            ok = [s for s in sols if s[0] <= best[0] * 3 + 0.5]
            best = max(ok, key=lambda s: np.max(np.abs((prefer_upright_R @ s[1])[2, :])))
        out.append((best[1], best[2], best[0]))
    return out


def cube_yaw_from_R(R_base_marker: np.ndarray) -> float:
    zc = np.abs(R_base_marker[2, :])
    v = int(np.argmax(zc))
    a = R_base_marker[:, [i for i in range(3) if i != v][0]]
    yaw = np.arctan2(a[1], a[0])
    return (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4


def yaw_features(yaw: float) -> np.ndarray:
    return np.array([np.cos(4 * yaw), np.sin(4 * yaw)])


class CubeDetector:
    def __init__(self, K, dist, T_base_cam):
        self.K, self.dist, self.T_base_cam = K, dist, T_base_cam
        self.det = make_detector(CUBE_DICT)
        self.by_id = {v["id"]: (name, v) for name, v in CUBES.items()}

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        corners, ids, _ = self.det.detectMarkers(gray)
        result, faces = {}, []
        if ids is None:
            return result, faces
        cam_pos = self.T_base_cam[:3, 3]
        R_bc = self.T_base_cam[:3, :3]
        for name, cube in CUBES.items():
            sel = [i for i, mid in enumerate(ids.ravel()) if mid == cube["id"]]
            if not sel:
                continue
            poses = marker_poses([corners[i] for i in sel], self.K, self.dist, cube["marker"], prefer_upright_R=R_bc)
            cands = []
            for (R_cm, t_cm, err), i in zip(poses, sel):
                T = self.T_base_cam @ to_T(R_cm, t_cm)
                R, p = T[:3, :3], T[:3, 3]
                n = R[:, 2]
                view = cam_pos - p
                w = float(np.dot(n, view / np.linalg.norm(view)))
                if w <= 0.05:
                    continue
                center = p - cube["half"] * n
                cands.append((center, cube_yaw_from_R(R), w, err))
                faces.append({"cube": name, "corners": corners[i], "R": R, "p": p, "center": center, "weight": w})
            if not cands:
                continue
            centers = np.array([c[0] for c in cands])
            weights = np.array([c[2] for c in cands])
            med = np.median(centers, axis=0)
            keep = np.linalg.norm(centers - med, axis=1) <= cube["half"] / 2
            if not keep.any():
                keep = weights == weights.max()
            w = weights[keep] / weights[keep].sum()
            center = (centers[keep] * w[:, None]).sum(0)
            feats = np.array([yaw_features(c[1]) for c, k in zip(cands, keep) if k])
            f = (feats * w[:, None]).sum(0)
            yaw = np.arctan2(f[1], f[0]) / 4
            result[name] = {"pos": center, "yaw": yaw, "n_faces": int(keep.sum()), "spread": float(
                np.max(np.linalg.norm(centers[keep] - center, axis=1)))}
        return result, faces


class CubeTracker:
    def __init__(self, detector: CubeDetector, max_jump=0.08, grasp_radius=0.035, closed_below=0.5, open_above=0.65):
        self.detector = detector
        self.state = {name: None for name in CUBES}
        self.max_jump, self.grasp_radius = max_jump, grasp_radius
        self.closed_below, self.open_above = closed_below, open_above
        self.held = None
        self.faces = []

    def ready(self) -> bool:
        return all(s is not None for s in self.state.values())

    def update(self, frame, t, grip_pos, gripper_q, grip_yaw=None):
        det, self.faces = self.detector.detect(frame)
        if self.held is None and gripper_q < self.closed_below and self.state["small"] is not None:
            off = self.state["small"]["pos"] - grip_pos
            if np.linalg.norm(off) < self.grasp_radius:
                self.held = {"offset": off}
        elif self.held is not None and gripper_q > self.open_above:
            self.held = None
        for name, s in self.state.items():
            d = det.get(name)
            if d is not None and s is not None and np.linalg.norm(d["pos"] - s["pos"]) > self.max_jump \
                    and not (name == "small" and self.held is not None):
                d = None
            if d is not None:
                self.state[name] = {"pos": d["pos"], "yaw": d["yaw"], "t": t, "seen": True, "n_faces": d["n_faces"]}
                if name == "small" and self.held is not None:
                    self.held["offset"] = d["pos"] - grip_pos
            elif s is not None:
                s["seen"] = False
                if name == "small" and self.held is not None:
                    s["pos"] = grip_pos + self.held["offset"]
        return self.state

    def features(self):
        s, l = self.state["small"], self.state["large"]
        return s["pos"], yaw_features(s["yaw"]), l["pos"], yaw_features(l["yaw"])


def average_pose(Ts):
    R = project_so3(np.mean([T[:3, :3] for T in Ts], axis=0))
    t = np.mean([T[:3, 3] for T in Ts], axis=0)
    return to_T(R, t)


def table_marker_pose(frames, K, dist):
    det = make_detector(CALIB_DICT)
    Ts = []
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = det.detectMarkers(gray)
        if ids is None:
            continue
        for c, i in zip(corners, ids.ravel()):
            if i == TABLE_MARKER_ID:
                (R, t, _), = marker_poses([c], K, dist, TABLE_MARKER)
                Ts.append(to_T(R, t))
    return Ts


def draw_overlay(frame, faces, state, K, dist, T_base_cam):
    out = frame.copy()
    T_cam_base = np.linalg.inv(T_base_cam)
    for f in faces:
        cv2.aruco.drawDetectedMarkers(out, [f["corners"]])
        T = T_cam_base @ to_T(f["R"], f["p"])
        rv, _ = cv2.Rodrigues(T[:3, :3])
        cv2.drawFrameAxes(out, K, dist, rv, T[:3, 3], 0.02)
    for name, s in state.items():
        if s is None:
            continue
        pc = T_cam_base[:3, :3] @ s["pos"] + T_cam_base[:3, 3]
        uv, _ = cv2.projectPoints(pc[None], np.zeros(3), np.zeros(3), K, dist)
        u, v = uv.ravel().astype(int)
        col = (0, 255, 0) if s["seen"] else (0, 165, 255)
        cv2.circle(out, (u, v), 6, col, -1)
        txt = f"{name} {s['pos'][0]*100:.1f},{s['pos'][1]*100:.1f},{s['pos'][2]*100:.1f}cm yaw {np.degrees(s['yaw']):+.0f}"
        cv2.putText(out, txt, (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    return out


def now():
    return time.time()
