import mujoco
import numpy as np

GRIP_OPEN = 0.8
GRIP_CLOSED = -0.17

FIXED_JAW_FACE_X = -0.008
SITE_X = 0.005


class IK:
    def __init__(self, model, site="gripper", arm_joints=("shoulder_pan", "shoulder_lift",
                 "elbow_flex", "wrist_flex", "wrist_roll"), damping=1e-2, rot_weight=0.1):
        self.m, self.d = model, mujoco.MjData(model)
        self.sid = model.site(site).id
        jids = [model.joint(j).id for j in arm_joints]
        self.qadr = model.jnt_qposadr[jids]
        self.dadr = model.jnt_dofadr[jids]
        self.lo, self.hi = model.jnt_range[jids].T
        self.lam, self.w = damping, rot_weight

    def solve(self, q_init, target_pos, target_quat, iters=50, tol=1e-4):
        m, d = self.m, self.d
        d.qpos[:] = q_init
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        cur_q, rot_local, rot_err = np.zeros(4), np.zeros(3), np.zeros(3)
        for _ in range(iters):
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            pos_err = target_pos - d.site_xpos[self.sid]
            mujoco.mju_mat2Quat(cur_q, d.site_xmat[self.sid])
            mujoco.mju_subQuat(rot_local, target_quat, cur_q)
            mujoco.mju_rotVecQuat(rot_err, rot_local, cur_q)
            err = np.concatenate([pos_err, self.w * rot_err])
            if np.linalg.norm(err) < tol:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.sid)
            J = np.vstack([jp, self.w * jr])[:, self.dadr]
            dq = J.T @ np.linalg.solve(J @ J.T + self.lam**2 * np.eye(6), err)
            d.qpos[self.qadr] = np.clip(d.qpos[self.qadr] + dq, self.lo, self.hi)
        return d.qpos[self.qadr].copy()


def top_down_quat(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def body_yaw(data, body):
    w, x, y, z = data.body(body).xquat
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap_quarter(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def slerp(q0, q1, t):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dot = np.dot(q0, q1)
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
    else:
        th = np.arccos(dot)
        q = (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


def site_quat(data, site):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, data.site(site).xmat)
    return q


def min_jerk(t):
    return 10 * t**3 - 15 * t**4 + 6 * t**5


class ScriptedExpert:
    def __init__(self, env, rng=None, randomize=True):
        self.env = env
        self.ik = IK(env.model)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.randomize = randomize


    def reset(self):
        env, r = self.env, self.rng
        jitter = (lambda lo, hi: r.uniform(lo, hi)) if self.randomize else (lambda lo, hi: (lo + hi) / 2)
        speed = jitter(0.8, 1.25)
        self.travel_z = jitter(0.085, 0.095)
        self.grasp_dz = jitter(-0.002, 0.004)

        n = lambda steps: max(2, int(round(steps * speed)))
        self.phases = [
            ("approach", self._above_small, GRIP_OPEN, GRIP_OPEN, n(40)),
            ("descend",  self._at_small,    GRIP_OPEN, GRIP_OPEN, n(30)),
            ("grasp",    self._at_small,    GRIP_OPEN, GRIP_CLOSED, n(15)),
            ("lift",     self._above_small, GRIP_CLOSED, GRIP_CLOSED, n(25)),
            ("carry",    self._above_large, GRIP_CLOSED, GRIP_CLOSED, n(40)),
            ("lower",    self._at_large,    GRIP_CLOSED, GRIP_CLOSED, n(30)),
            ("release",  self._at_large,    GRIP_CLOSED, GRIP_OPEN, n(12)),
            ("backoff",  self._backoff,     GRIP_OPEN, GRIP_OPEN, n(8)),
            ("retreat",  self._retreat,     GRIP_OPEN, GRIP_OPEN, n(20)),
        ]
        self.phase_idx, self.t = 0, 0
        self.q_cmd = env.data.qpos.copy()
        self.start_pos = env.data.site("gripper").xpos.copy()
        self.start_quat = site_quat(env.data, "gripper")
        self.target_pos, self.target_yaw = None, None
        self.done = False

    def _grasp_yaw_for(self, cube_yaw, xy):
        radial = np.arctan2(xy[1], xy[0])
        return radial + wrap_quarter(cube_yaw - radial)

    def _site_for_cube_center(self, center, yaw):
        half = self.env.small_half_h
        x_axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        offset = (FIXED_JAW_FACE_X + half) - SITE_X
        return center - offset * x_axis

    def _at_small(self):
        d = self.env.data
        self.grasp_yaw = self._grasp_yaw_for(body_yaw(d, "small_box"), d.body("small_box").xpos[:2])
        center = d.body("small_box").xpos + [0, 0, self.grasp_dz]
        return self._site_for_cube_center(center, self.grasp_yaw), self.grasp_yaw

    def _above_small(self):
        pos, yaw = self._at_small() if self.phase_idx == 0 else (self.target_pos, self.target_yaw)
        return np.array([pos[0], pos[1], self.travel_z]), yaw

    def _place_pose(self):
        d, env = self.env.data, self.env
        yaw = self.grasp_yaw + wrap_quarter(body_yaw(d, "large_box") - body_yaw(d, "small_box"))
        held_offset = d.body("small_box").xpos - d.site("gripper").xpos
        rot = yaw - body_yaw(d, "gripper")
        c, s = np.cos(rot), np.sin(rot)
        held_offset[:2] = [c * held_offset[0] - s * held_offset[1], s * held_offset[0] + c * held_offset[1]]
        goal_center = d.body("large_box").xpos + [0, 0, env.large_half_h + env.small_half_h + 0.004]
        return goal_center - held_offset, yaw

    def _above_large(self):
        pos, yaw = self._place_pose()
        return np.array([pos[0], pos[1], max(self.travel_z, pos[2] + 0.012)]), yaw

    def _at_large(self):
        if self.phases[self.phase_idx][0] == "release":
            return self.target_pos, self.target_yaw
        return self._place_pose()

    def _backoff(self):
        x_axis = np.array([np.cos(self.target_yaw), np.sin(self.target_yaw), 0.0])
        return self.target_pos - 0.012 * x_axis, self.target_yaw

    def _retreat(self):
        return np.array([self.target_pos[0], self.target_pos[1], self.travel_z + 0.03]), self.target_yaw


    def act(self):
        if self.done:
            name, _, _, grip_end, _ = self.phases[-1]
            return np.append(self.q_cmd[self.ik.qadr], grip_end)

        name, build_target, g0, g1, steps = self.phases[self.phase_idx]
        if self.t == 0:
            if self.target_pos is not None:
                self.start_pos, self.start_quat = self.target_pos, top_down_quat(self.target_yaw)
            self.target_pos, self.target_yaw = build_target()
            self.target_pos = np.asarray(self.target_pos, dtype=float)

        s = min_jerk((self.t + 1) / steps)
        pos = (1 - s) * self.start_pos + s * self.target_pos
        quat = slerp(self.start_quat, top_down_quat(self.target_yaw), s)
        grip = (1 - s) * g0 + s * g1

        self.q_cmd[self.ik.qadr] = self.ik.solve(self.q_cmd, pos, quat)
        action = np.append(self.q_cmd[self.ik.qadr], grip)

        self.t += 1
        if self.t >= steps:
            self.t = 0
            self.phase_idx += 1
            if self.phase_idx >= len(self.phases):
                self.done = True
        return action

    @property
    def phase(self):
        return "done" if self.done else self.phases[self.phase_idx][0]
