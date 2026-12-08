from dataclasses import dataclass

import mujoco
import numpy as np


def _yaw_from_quat(quat: np.ndarray) -> float:
    w, x, y, z = quat
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _encode_cube_yaw(quat: np.ndarray) -> np.ndarray:
    yaw = _yaw_from_quat(quat)
    return np.array([np.cos(4.0 * yaw), np.sin(4.0 * yaw)])


@dataclass
class Obs:
    arm_q: np.ndarray
    grip_pos: np.ndarray
    small_pos: np.ndarray
    small_yaw: np.ndarray
    large_pos: np.ndarray
    large_yaw: np.ndarray

    DIMS = {"arm_q": 6, "grip_pos": 3, "small_pos": 3, "small_yaw": 2, "large_pos": 3, "large_yaw": 2}
    DIM = sum(DIMS.values())

    @classmethod
    def from_data(cls, model: mujoco.MjModel, data: mujoco.MjData) -> "Obs":
        return cls(
            arm_q=data.qpos[:6].copy(),
            grip_pos=data.site("gripper").xpos.copy(),
            small_pos=data.body("small_box").xpos.copy(),
            small_yaw=_encode_cube_yaw(data.body("small_box").xquat),
            large_pos=data.body("large_box").xpos.copy(),
            large_yaw=_encode_cube_yaw(data.body("large_box").xquat),
        )

    def to_array(self) -> np.ndarray:
        return np.concatenate([np.asarray(getattr(self, name), dtype=np.float32).ravel() for name in self.DIMS])

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "Obs":
        arr = np.asarray(arr)
        assert arr.shape == (cls.DIM,), f"expected ({cls.DIM},), got {arr.shape}"
        parts, i = {}, 0
        for name, n in cls.DIMS.items():
            parts[name] = arr[i:i + n].copy()
            i += n
        return cls(**parts)

    def gripper_to_small(self) -> np.ndarray:
        return self.small_pos - self.grip_pos

    def small_to_large(self) -> np.ndarray:
        return self.large_pos - self.small_pos
