import argparse
import json
import time

import numpy as np

from real.config import ARM_JOINTS, DEFAULT_JOINT_MAP, JOINT_MAP, JOINTS, PORT, ROBOT_ID, SIM_HOME

TICKS = 4095
GRIP_ON_SMALL_CUBE = 0.411
SIM_GRIP_LOW = -0.17453


def load_joint_map() -> dict:
    jm = json.loads(JOINT_MAP.read_text()) if JOINT_MAP.exists() else {}
    out = {**DEFAULT_JOINT_MAP, **jm}
    out["sign"] = {**DEFAULT_JOINT_MAP["sign"], **jm.get("sign", {})}
    out["offset_deg"] = {**DEFAULT_JOINT_MAP["offset_deg"], **jm.get("offset_deg", {})}
    return out


def save_joint_map(jm: dict):
    JOINT_MAP.parent.mkdir(parents=True, exist_ok=True)
    JOINT_MAP.write_text(json.dumps(jm, indent=1))


class SO101:
    def __init__(self, port=PORT, robot_id=ROBOT_ID, kp=32, grip_torque=150, grip_squeeze=0.12, max_step_deg=6.0):
        from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
        from lerobot.robots.so_follower.so_follower import SOFollower
        self.robot = SOFollower(SOFollowerRobotConfig(port=port, id=robot_id, disable_torque_on_disconnect=False,
                                                      position_p_coefficient=kp))
        self.bus = self.robot.bus
        self.bus.connect()
        motor_cal = self.bus.read_calibration()
        bad = [j for j in JOINTS if motor_cal[j].homing_offset != self.bus.calibration[j].homing_offset]
        if bad:
            raise SystemExit(f"homing offsets on the motors differ from the LeRobot calibration '{robot_id}' for {bad}: "
                             f"wrong --id, or the arm was recalibrated")
        self.cal = motor_cal
        for j in JOINTS:
            if self.cal[j].drive_mode != 0:
                raise SystemExit(f"{j} has drive_mode {self.cal[j].drive_mode}: not supported")
        self.mid = np.array([(self.cal[j].range_min + self.cal[j].range_max) / 2 for j in JOINTS])
        self.lo = np.array([self.cal[j].range_min for j in JOINTS])
        self.hi = np.array([self.cal[j].range_max for j in JOINTS])
        self.jm = load_joint_map()
        self.sign = np.array([self.jm["sign"][j] for j in ARM_JOINTS], float)
        self.off = np.radians([self.jm["offset_deg"][j] for j in ARM_JOINTS])
        g = self.jm.get("gripper_raw_on_small_cube")
        self.grip_raw_cube = float(g) if g is not None else self.lo[5] + (GRIP_ON_SMALL_CUBE - SIM_GRIP_LOW) / (2 * np.pi) * TICKS
        self.grip_sign = float(self.jm.get("gripper_sign", 1))
        self.grip_torque, self.grip_squeeze = grip_torque, grip_squeeze
        self.max_step = np.radians(max_step_deg)
        self.torque_on = False
        self.last_goal = None

    def raw_to_sim(self, raw):
        raw = np.asarray(raw, float)
        q = np.empty(6)
        q[:5] = self.sign * (raw[:5] - self.mid[:5]) * 2 * np.pi / TICKS + self.off
        q[5] = GRIP_ON_SMALL_CUBE + self.grip_sign * (raw[5] - self.grip_raw_cube) * 2 * np.pi / TICKS
        return q

    def sim_to_raw(self, q):
        q = np.asarray(q, float)
        raw = np.empty(6)
        raw[:5] = (q[:5] - self.off) / self.sign * TICKS / (2 * np.pi) + self.mid[:5]
        raw[5] = self.grip_raw_cube + (q[5] - GRIP_ON_SMALL_CUBE) / self.grip_sign * TICKS / (2 * np.pi)
        return raw

    def read_raw(self) -> np.ndarray:
        d = self.bus.sync_read("Present_Position", normalize=False)
        return np.array([d[j] for j in JOINTS], float)

    def read(self) -> np.ndarray:
        return self.raw_to_sim(self.read_raw())

    def gripper_load(self) -> int:
        return int(self.bus.read("Present_Load", "gripper", normalize=False)) & 0x3FF

    def enable(self):
        raw = self.read_raw()
        self.bus.sync_write("Goal_Position", {j: int(round(v)) for j, v in zip(JOINTS, raw)}, normalize=False)
        self.robot.configure()
        self.bus.write("Torque_Limit", "gripper", int(self.grip_torque))
        self.torque_on = True
        self.last_goal = self.raw_to_sim(raw)

    def command(self, q_target, q_now=None):
        q = np.asarray(q_target, float).copy()
        if self.last_goal is not None:
            q[:5] = self.last_goal[:5] + np.clip(q[:5] - self.last_goal[:5], -self.max_step, self.max_step)
        if q_now is not None and q[5] < q_now[5] - self.grip_squeeze:
            q[5] = q_now[5] - self.grip_squeeze
        q[5] = np.clip(q[5], SIM_GRIP_LOW, 1.745)
        raw = self.sim_to_raw(q)
        raw[:5] = np.clip(raw[:5], self.lo[:5], self.hi[:5])
        raw[5] = np.clip(raw[5], 0, TICKS)
        self.bus.sync_write("Goal_Position", {j: int(round(v)) for j, v in zip(JOINTS, raw)}, normalize=False)
        self.last_goal = self.raw_to_sim(raw)
        return self.last_goal

    def move_to(self, q_target, seconds=4.0, hz=20, gripper=True):
        q0 = self.read()
        q1 = np.asarray(q_target, float).copy()
        if not gripper:
            q1[5] = q0[5]
        n = max(2, int(seconds * hz))
        saved, self.max_step = self.max_step, np.inf
        try:
            for s in np.linspace(0, 1, n):
                s = 3 * s ** 2 - 2 * s ** 3
                t = time.perf_counter()
                self.command(q0 + s * (q1 - q0))
                time.sleep(max(0, 1 / hz - (time.perf_counter() - t)))
        finally:
            self.max_step = saved
        time.sleep(0.5)
        return self.read()

    def torque_off(self, motors=None):
        self.bus.disable_torque(motors)
        self.torque_on = False

    def close(self):
        try:
            self.bus.disconnect(False)
        except Exception as e:
            print(f"could not close the motor bus: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["read", "home", "torque-off", "grip-cal"])
    ap.add_argument("--port", default=PORT)
    ap.add_argument("--id", default=ROBOT_ID)
    ap.add_argument("--seconds", type=float, default=4.0)
    a = ap.parse_args()
    arm = SO101(a.port, a.id)
    try:
        if a.cmd == "read":
            while True:
                raw = arm.read_raw()
                q = arm.raw_to_sim(raw)
                print(" ".join(f"{j[:8]:>8s} {np.degrees(v):+7.1f}" for j, v in zip(JOINTS, q)) + f"  | raw grip {raw[5]:.0f}",
                      flush=True)
                time.sleep(0.2)
        elif a.cmd == "home":
            arm.enable()
            print(f"moving to the sim home pose over {a.seconds:.0f} s", flush=True)
            q = arm.move_to(SIM_HOME, a.seconds)
            print("at home (sim rad):", np.round(q, 3), "target", SIM_HOME, "torque stays ON")
        elif a.cmd == "torque-off":
            print("torque OFF in 2 s: hold the arm, it will drop", flush=True)
            time.sleep(2)
            arm.torque_off()
        elif a.cmd == "grip-cal":
            arm.torque_off(["gripper"])
            input("Gripper torque is OFF. Put the SMALL (40 mm) cube between the jaws, squeeze the jaws shut on it by hand "
                  "and hold them there, then press Enter: ")
            raw = np.median([arm.read_raw()[5] for _ in range(10)])
            jm = load_joint_map()
            jm["gripper_raw_on_small_cube"] = float(raw)
            input("Now open the jaws WIDE by hand and press Enter: ")
            raw_open = np.median([arm.read_raw()[5] for _ in range(10)])
            jm["gripper_sign"] = 1 if raw_open > raw else -1
            save_joint_map(jm)
            print(f"saved: jaws on small cube = raw {raw:.0f}, opening {'increases' if raw_open > raw else 'decreases'} the "
                  f"raw value -> {JOINT_MAP}")
    except KeyboardInterrupt:
        pass
    finally:
        arm.close()


if __name__ == "__main__":
    main()
