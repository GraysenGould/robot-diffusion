import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from real.config import CALIB_DIR, CHARUCO_MARKER, CHARUCO_SQUARE, CHARUCO_SQUARES, INTRINSICS
from real.vision import charuco_board

IMG_DIR = CALIB_DIR / "intrinsics_imgs"
MIN_CORNERS = 8


def detect(detector, board, img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cc, ci, mc, mi = detector.detectBoard(gray)
    if ci is None or len(ci) < MIN_CORNERS:
        return None
    obj, imgp = board.matchImagePoints(cc, ci)
    return cc, ci, mc, mi, obj, imgp


def calibrate(images, board):
    det = cv2.aruco.CharucoDetector(board)
    objs, imgs, names, size = [], [], [], None
    for name, img in images:
        size = img.shape[1::-1]
        r = detect(det, board, img)
        if r is None:
            print(f"  {name}: fewer than {MIN_CORNERS} corners, skipped")
            continue
        objs.append(r[4].astype(np.float32))
        imgs.append(r[5].astype(np.float32))
        names.append(name)
    if len(objs) < 10:
        raise SystemExit(f"only {len(objs)} usable images: need at least 10 (20-30 recommended)")
    flags = 0
    rms, K, dist, rv, tv = cv2.calibrateCamera(objs, imgs, size, None, None, flags=flags)
    per = []
    for o, i, r_, t_ in zip(objs, imgs, rv, tv):
        p, _ = cv2.projectPoints(o, r_, t_, K, dist)
        per.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - i.reshape(-1, 2)) ** 2, 1)))))
    per = np.array(per)
    bad = per > max(1.0, 2.5 * np.median(per))
    if bad.any() and len(objs) - bad.sum() >= 10:
        print(f"  dropping {bad.sum()} outlier views: " + ", ".join(f"{n} ({e:.2f}px)" for n, e, b in zip(names, per, bad) if b))
        keep = ~bad
        objs = [o for o, k in zip(objs, keep) if k]
        imgs = [i for i, k in zip(imgs, keep) if k]
        names = [n for n, k in zip(names, keep) if k]
        rms, K, dist, rv, tv = cv2.calibrateCamera(objs, imgs, size, None, None, flags=flags)
    return rms, K, dist, size, len(objs)


def coverage_image(shape, pts):
    h, w = shape[:2]
    gx, gy = 8, 6
    grid = np.zeros((gy, gx), int)
    for p in pts:
        grid[min(gy - 1, int(p[1] / h * gy)), min(gx - 1, int(p[0] / w * gx))] += 1
    return grid


def capture(cam, board, n_target):
    from real.view import Viewer
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(IMG_DIR.glob("*.png"))
    if existing:
        ans = input(f"{len(existing)} images already in {IMG_DIR}. Keep them and add more (k) or delete them and start over (d)? [k/d] ")
        if ans.strip().lower() == "d":
            for f in existing:
                f.unlink()
            existing = []
    det = cv2.aruco.CharucoDetector(board)
    viewer = Viewer("ChArUco intrinsics: SPACE capture, A auto, C calibrate, Q quit")
    n = len(existing)
    all_pts = []
    auto, last_auto, last_pose = False, 0.0, None
    try:
        while True:
            frame, _, _ = cam.read()
            vis = frame.copy()
            r = detect(det, board, frame)
            if r is not None:
                cv2.aruco.drawDetectedCornersCharuco(vis, r[0], r[1], (0, 255, 0))
            for p in all_pts:
                cv2.circle(vis, (int(p[0]), int(p[1])), 2, (255, 0, 255), -1)
            grid = coverage_image(frame.shape, all_pts)
            lines = [f"{n} captured (target {n_target}) | corners now: {0 if r is None else len(r[1])} | auto {'ON' if auto else 'off'}",
                     f"empty coverage cells: {(grid == 0).sum()}/{grid.size} (magenta = corners so far)",
                     "tilt the board 20-45 deg, vary distance, fill the corners of the frame; hold still when capturing"]
            keys = viewer.show(vis, lines)
            take = " " in keys
            if auto and r is not None and time.time() - last_auto > 1.5:
                c = r[0].reshape(-1, 2).mean(0)
                spread = np.ptp(r[0].reshape(-1, 2), axis=0).sum()
                pose = np.array([*c, spread])
                if last_pose is None or np.linalg.norm(pose - last_pose) > 60:
                    take = True
            if take:
                if r is None:
                    print(f"not captured: need at least {MIN_CORNERS} ChArUco corners in view")
                else:
                    f = IMG_DIR / f"img_{int(time.time() * 1000)}.png"
                    cv2.imwrite(str(f), frame)
                    n += 1
                    all_pts += list(r[0].reshape(-1, 2))
                    last_auto = time.time()
                    last_pose = np.array([*r[0].reshape(-1, 2).mean(0), np.ptp(r[0].reshape(-1, 2), axis=0).sum()])
                    print(f"captured {n}: {len(r[1])} corners -> {f.name}", flush=True)
            if "a" in keys:
                auto = not auto
            if "c" in keys or "q" in keys:
                return "c" in keys
    finally:
        viewer.close()


def main():
    ap = argparse.ArgumentParser(description="Scene-camera intrinsics from a ChArUco board")
    ap.add_argument("--from-dir", action="store_true", help=f"skip capture, calibrate from the images in {IMG_DIR}")
    ap.add_argument("--n", type=int, default=25)
    a = ap.parse_args()
    board = charuco_board()
    print(f"board {CHARUCO_SQUARES[0]}x{CHARUCO_SQUARES[1]}, square {CHARUCO_SQUARE * 1000:.2f} mm, marker {CHARUCO_MARKER * 1000:.2f} mm")
    if not a.from_dir:
        from real.camera import Camera
        cam = Camera()
        print(f"camera {cam.cfg['device']} at {cam.size[0]}x{cam.size[1]}")
        try:
            go = capture(cam, board, a.n)
        finally:
            cam.close()
        if not go:
            print("quit without calibrating (images kept; rerun with --from-dir to calibrate)")
            return
    files = sorted(IMG_DIR.glob("*.png"))
    images = [(f.name, cv2.imread(str(f))) for f in files]
    sizes = {im.shape[1::-1] for _, im in images}
    if len(sizes) != 1:
        raise SystemExit(f"images have different sizes {sizes}: delete {IMG_DIR} and capture again")
    print(f"calibrating from {len(images)} images ...")
    rms, K, dist, size, used = calibrate(images, board)
    print(f"RMS reprojection error {rms:.3f} px from {used} images  ({'OK' if rms < 0.5 else 'TOO HIGH: want < 0.5 px'})")
    print(f"fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f}  dist {np.round(dist.ravel(), 4)}")
    INTRINSICS.parent.mkdir(parents=True, exist_ok=True)
    np.savez(INTRINSICS, K=K, dist=dist, size=np.array(size), rms=rms, n_images=used, created=time.time())
    print(f"saved {INTRINSICS}")
    if rms >= 0.5:
        print("Recapture: hold the board still, keep it flat, check the focus is locked, and cover the whole frame.")


if __name__ == "__main__":
    main()
