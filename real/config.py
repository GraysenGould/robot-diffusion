from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CALIB_DIR = ROOT / "real" / "calib"
LOG_DIR = ROOT / "logs"
CAMERA_JSON = CALIB_DIR / "camera.json"
INTRINSICS = CALIB_DIR / "intrinsics.npz"
EXTRINSICS = CALIB_DIR / "extrinsics.npz"
JOINT_MAP = CALIB_DIR / "joint_map.json"
SIM_XML = ROOT / "src" / "env" / "mjx_single_cube.xml"

PORT = "/dev/ttyACM0"
ROBOT_ID = "my_follower_arm"

CUBE_DICT = "DICT_4X4_50"
CALIB_DICT = "DICT_5X5_100"

CUBES = {
    "small": {"id": 0, "half": 0.020, "marker": 0.0285},
    "large": {"id": 1, "half": 0.025, "marker": 0.0380},
}

CHARUCO_SQUARES = (7, 5)
CHARUCO_SQUARE = 0.02413
CHARUCO_MARKER = 0.01737
TABLE_MARKER_ID = 40
TABLE_MARKER = 0.14475

PAN_AXIS_X = 0.0388353

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
JOINTS = ARM_JOINTS + ["gripper"]
SIM_HOME = np.array([0.0, -0.4, 0.4, 0.9, 0.0, 0.6])

DEFAULT_CAMERA = {
    "device": "/dev/video4",
    "width": 1280,
    "height": 720,
    "fps": 30,
    "fourcc": "MJPG",
    "v4l2": {"white_balance_automatic": 0, "white_balance_temperature": 4000, "exposure_dynamic_framerate": 0},
}

DEFAULT_JOINT_MAP = {
    "sign": {j: 1 for j in ARM_JOINTS},
    "offset_deg": {j: 0.0 for j in ARM_JOINTS},
    "gripper_closed_rad": -0.17453,
}
