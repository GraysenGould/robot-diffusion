from pathlib import Path

import mujoco
import numpy as np

from obs import Obs

DEFAULT_XML = Path(__file__).parent / "src" / "env" / "mjx_single_cube.xml"


class Env:
    SPAWN_R = (0.16, 0.26)
    SPAWN_THETA = (-0.6, 0.6)
    MIN_CUBE_SEPARATION = 0.08 

    def __init__(self, xml_path: str | Path = DEFAULT_XML, control_hz: float = 20.0,
                 max_steps: int = 300, seed: int | None = None):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self.control_dt = 1.0 / control_hz
        self.n_substeps = max(1, round(self.control_dt / self.model.opt.timestep))
        self.max_steps = max_steps
        self.steps = 0

        self.rng = np.random.default_rng(seed)
        self.home_key = self.model.key("home").id
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()
        self.action_dim = self.model.nu  

        self.small_body = self.model.body("small_box").id
        self.large_body = self.model.body("large_box").id
        self.small_geom = self.model.geom("small_box").id
        self.small_qadr = self.model.jnt_qposadr[self.model.body_jntadr[self.small_body]]
        self.large_qadr = self.model.jnt_qposadr[self.model.body_jntadr[self.large_body]]
        self.small_dadr = self.model.jnt_dofadr[self.model.body_jntadr[self.small_body]]
        self.robot_root = self.model.body_rootid[self.model.site("gripper").bodyid]

        self.small_half_h = self.model.geom_size[self.small_geom][2]
        self.large_half_h = self.model.geom_size[self.model.geom("large_box").id][2]

        self._renderer = None


    def reset(self, seed: int | None = None, randomize: bool = True) -> Obs:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key)
        if randomize:
            small_xy, large_xy = self._sample_cube_xy()
            self._place_cube(self.small_qadr, small_xy, self.small_half_h, self.rng.uniform(-np.pi / 4, np.pi / 4))
            self._place_cube(self.large_qadr, large_xy, self.large_half_h, self.rng.uniform(-np.pi / 4, np.pi / 4))
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data) 

        self.steps = 0
        return self.obs()

    def step(self, action: np.ndarray) -> Obs:
        action = np.asarray(action, dtype=np.float64)
        assert action.shape == (self.action_dim,), f"expected ({self.action_dim},), got {action.shape}"
        self.data.ctrl[:] = np.clip(action, self.ctrl_low, self.ctrl_high)
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        return self.obs()

    def done(self) -> bool:
        return self.is_success() or self.steps >= self.max_steps

    def obs(self) -> Obs:
        return Obs.from_data(self.model, self.data)

    @property
    def time(self) -> float:
        return self.data.time


    def small_touching_robot(self) -> bool:
        n = self.data.ncon
        g1 = self.data.contact.geom1[:n]
        g2 = self.data.contact.geom2[:n]
        others = np.concatenate([g2[g1 == self.small_geom], g1[g2 == self.small_geom]])
        roots = self.model.body_rootid[self.model.geom_bodyid[others]]
        return bool(np.any(roots == self.robot_root))

    def is_lifted(self, height: float = 0.03) -> bool:
        return self.data.xpos[self.small_body][2] - self.small_half_h > height

    def placement_error(self) -> float:
        return float(np.linalg.norm(self.data.xpos[self.small_body][:2] - self.data.xpos[self.large_body][:2]))

    def is_stacked(self, xy_tol: float = 0.015, z_tol: float = 0.005) -> bool:
        target_z = self.data.xpos[self.large_body][2] + self.large_half_h + self.small_half_h
        z_ok = abs(self.data.xpos[self.small_body][2] - target_z) < z_tol
        return z_ok and self.placement_error() < xy_tol

    def is_success(self, vel_tol: float = 0.02) -> bool:
        small_lin_vel = self.data.qvel[self.small_dadr:self.small_dadr + 3]
        return (self.is_stacked()
                and not self.small_touching_robot()
                and np.linalg.norm(small_lin_vel) < vel_tol)


    def render(self, width: int = 640, height: int = 480, camera: str | int = -1) -> np.ndarray:
        if self._renderer is None or (self._renderer.width, self._renderer.height) != (width, height):
            self.close()
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def home_action(self) -> np.ndarray:
        return self.model.key_ctrl[self.home_key].copy()

    def _sample_cube_xy(self):
        def sample():
            r = self.rng.uniform(*self.SPAWN_R)
            th = self.rng.uniform(*self.SPAWN_THETA)
            return np.array([r * np.cos(th), r * np.sin(th)])

        a = sample()
        for _ in range(100):
            b = sample()
            if np.linalg.norm(a - b) >= self.MIN_CUBE_SEPARATION:
                return a, b
        raise RuntimeError("Could not place cubes; spawn region too small for MIN_CUBE_SEPARATION.")

    def _place_cube(self, qadr: int, xy: np.ndarray, half_h: float, yaw: float):
        self.data.qpos[qadr:qadr + 3] = [xy[0], xy[1], half_h]
        self.data.qpos[qadr + 3:qadr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]


if __name__ == "__main__":
    env = Env(seed=0)
    obs = env.reset()
    print("obs dim:", obs.to_array().shape, "substeps:", env.n_substeps)

    action = env.home_action()
    for t in range(40):
        action[5] = 1.5 if t < 20 else 0.0 
        obs = env.step(action)
    print("t=%.2fs  arm_q=%s  small_pos=%s  success=%s" % (env.time, obs.arm_q.round(3), obs.small_pos.round(3), env.is_success()))
