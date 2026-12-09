import argparse
import time

import numpy as np
from scipy.optimize import least_squares

from expert import IK, top_down_quat
from real.config import ARM_JOINTS, SIM_HOME
from real.deploy import Kinematics
from real.so101 import SO101, load_joint_map, save_joint_map

HELD_OFFSET = np.array([0.0068, -0.0004, -0.0043])
FIT = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]


def poses(n, rng):
    out = []
    for _ in range(n):
        r, th = rng.uniform(0.15, 0.27), rng.uniform(-0.5, 0.5)
        z, yaw = rng.uniform(0.04, 0.12), rng.uniform(-0.6, 0.6)
        out.append((np.array([r * np.cos(th), r * np.sin(th), z]), yaw))
    return out


def predict(kin, q, off, held):
    qq = q.copy()
    qq[:4] += off
    kin.d.qpos[:6] = qq
    import mujoco
    mujoco.mj_kinematics(kin.m, kin.d)
    R = kin.d.site_xmat[kin.sid].reshape(3, 3)
    return kin.d.site_xpos[kin.sid] + R @ held


def main():
    ap = argparse.ArgumentParser(description="Fit joint zero offsets from a cube held in the gripper, seen by the scene camera")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from real.camera import Camera
    from real.vision import CubeDetector, load_extrinsics, load_intrinsics
    K, dist, _ = load_intrinsics()
    det = CubeDetector(K, dist, load_extrinsics())
    kin = Kinematics()
    ik = IK(kin.m)
    arm = SO101()
    cam = Camera()
    data = []
    try:
        arm.enable()
        open_q = SIM_HOME.copy(); open_q[5] = 0.9
        arm.move_to(open_q, 3)
        input("Hold the SMALL cube between the open jaws (marker faces sideways, cube square in the jaws), press Enter, "
              "keep holding until the jaws close: ")
        q = arm.read(); q[5] = 0.2
        for _ in range(20):
            arm.command(q, arm.read()); time.sleep(0.05)
        time.sleep(0.5)
        if arm.read()[5] < 0.3:
            raise SystemExit("jaws closed past the cube: no cube held")
        print("holding. Let go of the cube. Moving through poses ...", flush=True)
        qfull = kin.d.qpos.copy()
        for i, (p, yaw) in enumerate(poses(a.n, np.random.default_rng(a.seed))):
            qfull[:6] = arm.read()
            qt = ik.solve(qfull, p, top_down_quat(yaw))
            tgt = np.append(qt, 0.2)
            arm.move_to(tgt, 2.0, gripper=True)
            time.sleep(0.8)
            obs = []
            for _ in range(10):
                f, _, _ = cam.read()
                r, _ = det.detect(f)
                if "small" in r:
                    obs.append(r["small"]["pos"])
                time.sleep(0.05)
            qm = arm.read()
            if len(obs) >= 5:
                c = np.median(obs, axis=0)
                data.append((qm, c))
                print(f"  pose {i + 1}: cube seen at {np.round(c * 100, 1)} cm, FK predicts {np.round(predict(kin, qm, np.zeros(4), HELD_OFFSET) * 100, 1)}",
                      flush=True)
            else:
                print(f"  pose {i + 1}: cube not seen, skipped", flush=True)
        arm.move_to(open_q, 3, gripper=False)
    finally:
        cam.close()
    if len(data) < 8:
        arm.close()
        raise SystemExit(f"only {len(data)} usable poses")

    def resid(x):
        off, held = x[:4], x[4:]
        return np.concatenate([predict(kin, q, off, held) - c for q, c in data])

    x0 = np.concatenate([np.zeros(4), HELD_OFFSET])
    before = np.sqrt(np.mean(resid(x0).reshape(-1, 3) ** 2, 0))
    sol = least_squares(resid, x0, bounds=([-0.25] * 4 + [-0.03] * 3, [0.25] * 4 + [0.03] * 3))
    after = np.sqrt(np.mean(sol.fun.reshape(-1, 3) ** 2, 0))
    off = sol.x[:4]
    print(f"\nRMS error x/y/z before {np.round(before * 1000, 1)} mm, after {np.round(after * 1000, 1)} mm")
    print("joint offsets (deg): " + ", ".join(f"{j} {np.degrees(o):+.2f}" for j, o in zip(FIT, off)))
    print(f"held cube offset in the gripper frame (mm): {np.round(sol.x[4:] * 1000, 1)}")
    jm = load_joint_map()
    if input("Save these joint offsets (added to the current ones)? [y/N] ").strip().lower() == "y":
        for j, o in zip(FIT, off):
            jm["offset_deg"][j] = float(jm["offset_deg"][j] + np.degrees(o))
        save_joint_map(jm)
        print("saved real/calib/joint_map.json")
    print("opening the gripper: take the cube")
    q = arm.read(); q[5] = 0.9
    arm.command(q, arm.read())
    arm.close()


if __name__ == "__main__":
    main()
