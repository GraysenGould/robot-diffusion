import json
import shutil
import subprocess
import sys
import threading
import time

import cv2

from real.config import CAMERA_JSON, DEFAULT_CAMERA


def load_camera_config() -> dict:
    if CAMERA_JSON.exists():
        return {**DEFAULT_CAMERA, **json.loads(CAMERA_JSON.read_text())}
    CAMERA_JSON.parent.mkdir(parents=True, exist_ok=True)
    CAMERA_JSON.write_text(json.dumps(DEFAULT_CAMERA, indent=1))
    print(f"wrote default camera settings to {CAMERA_JSON}: check the device and focus there")
    return dict(DEFAULT_CAMERA)


def apply_v4l2(device: str, ctrls: dict):
    if not ctrls or not sys.platform.startswith("linux"):
        return
    if not shutil.which("v4l2-ctl"):
        print("v4l2-ctl not installed (v4l-utils): autofocus/exposure are NOT locked")
        return
    autos = {k: v for k, v in ctrls.items() if "auto" in k}
    rest = {k: v for k, v in ctrls.items() if k not in autos}
    for group in (autos, rest):
        if group:
            r = subprocess.run(["v4l2-ctl", "-d", device, "--set-ctrl=" + ",".join(f"{k}={v}" for k, v in group.items())],
                               capture_output=True, text=True)
            if r.returncode != 0:
                print(f"v4l2-ctl on {device}: {r.stderr.strip()}")


class Camera:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_camera_config()
        dev = self.cfg["device"]
        src = int(dev) if str(dev).isdigit() else dev
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {dev}: set 'device' in {CAMERA_JSON} (v4l2-ctl --list-devices)")
        if self.cfg.get("fourcc"):
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.cfg["fourcc"]))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg["width"])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg["height"])
        self.cap.set(cv2.CAP_PROP_FPS, self.cfg["fps"])
        apply_v4l2(f"/dev/video{dev}" if str(dev).isdigit() else dev, self.cfg.get("v4l2", {}))
        self._frame, self._t, self._n = None, 0.0, 0
        self._stop = False
        self._lock = threading.Lock()
        threading.Thread(target=self._grab, daemon=True).start()
        t0 = time.time()
        while self._frame is None:
            if time.time() - t0 > 5:
                self.close()
                raise SystemExit(f"no frames from camera {dev} after 5 s")
            time.sleep(0.01)
        h, w = self._frame.shape[:2]
        if (w, h) != (self.cfg["width"], self.cfg["height"]):
            print(f"WARNING: camera gives {w}x{h}, config asks {self.cfg['width']}x{self.cfg['height']}. "
                  f"Calibrate and run at the resolution it actually gives.")
        self.size = (w, h)

    def _grab(self):
        while not self._stop:
            ok, f = self.cap.read()
            if ok:
                with self._lock:
                    self._frame, self._t, self._n = f, time.time(), self._n + 1

    def read(self):
        with self._lock:
            return self._frame.copy(), self._t, self._n

    def close(self):
        self._stop = True
        time.sleep(0.05)
        self.cap.release()
