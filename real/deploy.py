import argparse
import json
import math
import threading
import time
from collections import deque

import cv2
import mujoco
import numpy as np
import torch

from obs import Obs
from policy import DiffusionPolicy
from real.config import LOG_DIR, PORT, ROBOT_ID, SIM_HOME, SIM_XML

SPAWN_R = (0.16, 0.26)
SPAWN_THETA = 0.6
SMALL_HALF, LARGE_HALF = 0.020, 0.025


class Kinematics:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(SIM_XML))
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site("gripper").id
        self.lo, self.hi = self.m.actuator_ctrlrange.T.copy()

    def site(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.sid].copy()


class ObsFilter:
    def __init__(self, policy, margin=0.05):
        sc = policy.obs_norm.scale.numpy().astype(np.float64)
        off = policy.obs_norm.offset.numpy().astype(np.float64)
        self.lo = (-1 - margin - off) / sc
        self.hi = (1 + margin - off) / sc
        self.clipped = np.zeros(len(sc), int)

    def __call__(self, obs, held):
        o = obs.copy()
        o[16] = LARGE_HALF
        if not held and o[11] < SMALL_HALF + 0.012:
            o[11] = SMALL_HALF
        c = np.clip(o, self.lo, self.hi)
        self.clipped += c != o
        return c


class Planner:
    def __init__(self, policy: DiffusionPolicy, ddim_steps: int):
        self.p, self.ddim = policy, ddim_steps
        self.lock = threading.Lock()
        self.busy, self.result = False, None
        self.gen = torch.Generator().manual_seed(0)

    def _run(self, obs_hist, step):
        t = time.perf_counter()
        p = self.p
        with torch.inference_mode():
            cond = p._cond(torch.from_numpy(obs_hist).float()[None])
            shape = (1, p.T_p, p.action_dim)
            if self.ddim:
                a = p.ddpm.ddim_sample(p.model, shape, cond, self.ddim, self.gen)
            else:
                a = p.ddpm.sample(p.model, shape, cond, self.gen)
            a = p.action_norm.unnormalize(a)[0, p.T_o - 1:].numpy().astype(np.float64)
        with self.lock:
            self.result = (step, a, time.perf_counter() - t)
            self.busy = False

    def start(self, obs_hist, step):
        self.busy = True
        threading.Thread(target=self._run, args=(obs_hist.copy(), step), daemon=True).start()

    def run_sync(self, obs_hist, step):
        self.busy = True
        self._run(obs_hist, step)
        return self.take()

    def take(self):
        with self.lock:
            r, self.result = self.result, None
        return r


class SimBackend:
    name = "sim"

    def __init__(self, seed):
        from env import Env
        self.env = Env(seed=seed)
        self.seed = seed

    def new_trial(self, k):
        self.env.reset(seed=self.seed + k)

    def read(self):
        return self.env.data.qpos[:6].copy()

    def enable(self):
        pass

    def command(self, q, q_now):
        self.env.step(q)
        return q

    def move_to(self, q, seconds=2.0, hz=20):
        q0 = self.read()
        for s in np.linspace(0, 1, max(2, int(seconds * hz))):
            self.env.step(q0 + (3 * s ** 2 - 2 * s ** 3) * (np.asarray(q) - q0))

    def cubes(self, t, grip_pos, q):
        o = Obs.from_data(self.env.model, self.env.data)
        return {"small_pos": o.small_pos, "small_yaw": o.small_yaw, "large_pos": o.large_pos, "large_yaw": o.large_yaw,
                "held": bool(self.env.small_touching_robot()), "seen": (True, True)}

    def frame(self):
        return None

    def extra_success(self):
        return bool(self.env.is_success())

    def close(self):
        pass


class RealBackend:
    name = "real"

    def __init__(self, port, robot_id, dry, kp, grip_torque):
        from real.camera import Camera
        from real.so101 import SO101
        from real.vision import CubeDetector, CubeTracker, load_extrinsics, load_intrinsics
        self.K, self.dist, size = load_intrinsics()
        self.T = load_extrinsics()
        self.cam = Camera()
        if tuple(self.cam.size) != tuple(size):
            self.cam.close()
            raise SystemExit(f"camera gives {self.cam.size} but the intrinsics are for {size}")
        self.det = CubeDetector(self.K, self.dist, self.T)
        self.tracker_cls = CubeTracker
        self.tracker = CubeTracker(self.det)
        self.arm = SO101(port, robot_id, kp=kp, grip_torque=grip_torque)
        self.dry = dry
        self._frame = None

    def new_trial(self, k):
        self.tracker = self.tracker_cls(self.det)

    def read(self):
        return self.arm.read()

    def enable(self):
        if not self.dry:
            self.arm.enable()

    def command(self, q, q_now):
        if self.dry:
            return q
        return self.arm.command(q, q_now)

    def move_to(self, q, seconds=4.0, hz=20):
        if not self.dry:
            self.arm.move_to(q, seconds, hz)

    def cubes(self, t, grip_pos, q):
        frame, _, _ = self.cam.read()
        self._frame = frame
        st = self.tracker.update(frame, t, grip_pos, q[5])
        if not self.tracker.ready():
            return None
        sp, sy, lp, ly = self.tracker.features()
        return {"small_pos": sp, "small_yaw": sy, "large_pos": lp, "large_yaw": ly, "held": self.tracker.held is not None,
                "seen": (st["small"]["seen"], st["large"]["seen"])}

    def frame(self):
        if self._frame is None:
            return None
        from real.vision import draw_overlay
        return draw_overlay(self._frame, self.tracker.faces, self.tracker.state, self.K, self.dist, self.T)

    def extra_success(self):
        return None

    def close(self):
        self.cam.close()
        self.arm.close()


def in_spawn_region(p):
    r, th = math.hypot(p[0], p[1]), math.atan2(p[1], p[0])
    return SPAWN_R[0] - 0.02 <= r <= SPAWN_R[1] + 0.02 and abs(th) <= SPAWN_THETA + 0.1


def wait_for_cubes(be, kin, timeout, viewer):
    t0 = time.time()
    last = 0
    while time.time() - t0 < timeout:
        q = be.read()
        c = be.cubes(time.time(), kin.site(q), q)
        if viewer is not None and be.frame() is not None:
            viewer.show(be.frame(), ["waiting for both cubes"])
        if c is not None:
            return c
        if time.time() - last > 2:
            print("  waiting for both cube markers to be seen ...", flush=True)
            last = time.time()
        time.sleep(0.05)
    return None


def run_trial(a, be, kin, planner, policy, viewer, k):
    hz, dt = a.hz, 1.0 / a.hz
    T_o, T_a = policy.T_o, policy.T_a
    horizon = policy.T_p - T_o + 1
    be.new_trial(k)
    be.enable()
    print(f"\n=== trial {k + 1}: moving to the start pose ===", flush=True)
    be.move_to(SIM_HOME, a.home_seconds)
    c = wait_for_cubes(be, kin, 60, viewer)
    if c is None:
        print("cubes not seen for 60 s: trial skipped")
        return None
    for n in ("small", "large"):
        p = c[f"{n}_pos"]
        msg = "" if in_spawn_region(p) else "  <-- OUTSIDE the training region (r 16-26 cm from the base origin, |angle| < 34 deg)"
        print(f"  {n:5s} cube at x {p[0] * 100:+5.1f} y {p[1] * 100:+5.1f} z {p[2] * 100:+5.1f} cm{msg}")
    if be.name == "real" and not a.yes:
        if input("Enter to start, s to skip, q to quit: ").strip().lower() in ("s", "q"):
            return "quit"

    small_z0 = c["small_pos"][2]
    hist = deque(maxlen=T_o)
    obs_filter = ObsFilter(policy)
    queue = {}
    lat = 0.3 if a.ddim else 2.5
    target = be.read()
    step, holds, lost_ticks, success_ticks = 0, 0, 0, 0
    stages = {"grasp": False, "lift": False, "place": False, "success": False}
    log = {k_: [] for k_ in ("t", "q", "obs", "target", "planned", "held", "seen")}
    writer = None
    if a.record and be.name == "real":
        LOG_DIR.mkdir(exist_ok=True)
        f0 = be.frame()
        path = LOG_DIR / f"trial_{time.strftime('%Y%m%d_%H%M%S')}_{k + 1}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), hz, f0.shape[1::-1])
    t_start = time.perf_counter()
    why = "timeout"
    last_print = 0
    try:
        while time.perf_counter() - t_start < a.seconds if not a.fast else step < a.seconds * hz:
            tick = time.perf_counter()
            q = be.read()
            grip = kin.site(q)
            c = be.cubes(tick, grip, q)
            obs = np.concatenate([q, grip, c["small_pos"], c["small_yaw"], c["large_pos"], c["large_yaw"]])
            hist.append(obs_filter(obs, c["held"]))
            while len(hist) < T_o:
                hist.appendleft(hist[0])
            obs_hist = np.array(hist, np.float32)
            lost_ticks = 0 if all(c["seen"]) else lost_ticks + 1

            r = planner.take()
            if r is not None:
                s0, acts, lat_s = r
                lat = 0.7 * lat + 0.3 * lat_s
                lead = 0 if a.sync else min(math.ceil(lat / dt) + 1, horizon - T_a)
                queue = {s0 + j: acts[j] for j in range(min(horizon, T_a + lead)) if s0 + j >= step}
            queue = {s: v for s, v in queue.items() if s >= step}
            if a.sync:
                if not queue:
                    s0, acts, lat_s = planner.run_sync(obs_hist, step)
                    lat = 0.7 * lat + 0.3 * lat_s
                    queue = {s0 + j: acts[j] for j in range(T_a)}
            else:
                lead = min(math.ceil(lat / dt) + 1, horizon - T_a)
                if not planner.busy and len(queue) <= lead:
                    planner.start(obs_hist, step)

            planned = step in queue
            if planned:
                cand = np.clip(queue.pop(step), kin.lo, kin.hi)
                z = kin.site(cand)[2]
                if z < a.min_z or np.linalg.norm(kin.site(cand)[:2]) > a.max_reach:
                    holds += 1
                    if holds % 10 == 1:
                        print(f"  SAFETY: target puts the gripper at z {z * 100:.1f} cm / reach "
                              f"{np.linalg.norm(kin.site(cand)[:2]) * 100:.1f} cm: holding", flush=True)
                else:
                    target = cand
            sent = be.command(target, q)

            held = c["held"]
            if held and c["small_pos"][2] > small_z0 + 0.005:
                stages["grasp"] = True
            if held and c["small_pos"][2] > small_z0 + 0.03:
                stages["lift"] = True
            dxy = np.linalg.norm(c["small_pos"][:2] - c["large_pos"][:2])
            dz = c["small_pos"][2] - c["large_pos"][2] - (SMALL_HALF + LARGE_HALF)
            stacked = dxy < a.xy_tol and abs(dz) < a.z_tol
            if stacked:
                stages["place"] = True
            released = q[5] > 0.6 and np.linalg.norm(grip - c["small_pos"]) > 0.03
            success_ticks = success_ticks + 1 if stacked and released else 0
            extra = be.extra_success()
            if (extra if extra is not None else success_ticks >= hz):
                stages["success"] = True
                why = "success"
                break
            if a.max_lost and lost_ticks > a.max_lost * hz:
                why = f"a cube marker was not seen for {a.max_lost:.0f} s"
                break

            for key, v in zip(log, (tick - t_start, q, obs, sent, planned, held, c["seen"])):
                log[key].append(v)
            fr = be.frame() if (viewer is not None or writer is not None) else None
            if fr is not None:
                lines = [f"trial {k + 1}  t {tick - t_start:4.1f}s  plan {lat * 1000:.0f} ms  queue {len(queue)}",
                         " ".join(f"{s_}:{'Y' if v else '-'}" for s_, v in stages.items()) + f"  held {held}"]
                if writer is not None:
                    writer.write(fr)
                if viewer is not None and "q" in viewer.show(fr, lines):
                    why = "quit from viewer"
                    break
            if tick - last_print > 1.0:
                last_print = tick
                print(f"  {tick - t_start:5.1f}s grip {np.round(grip * 100, 1)} cm | small {np.round(c['small_pos'] * 100, 1)} "
                      f"| gripper {q[5]:+.2f} -> {target[5]:+.2f} | plan {lat * 1000:.0f} ms | "
                      + " ".join(k_ for k_, v in stages.items() if v), flush=True)
            if not a.fast:
                time.sleep(max(0.0, dt - (time.perf_counter() - tick)))
            step += 1
    except KeyboardInterrupt:
        why = "Ctrl+C"
    finally:
        if writer is not None:
            writer.release()
    dur = time.perf_counter() - t_start
    names = ["q0", "q1", "q2", "q3", "q4", "grip_q", "gx", "gy", "gz", "sx", "sy", "sz", "syc", "sys", "lx", "ly", "lz", "lyc", "lys"]
    clipped = {n: int(v) for n, v in zip(names, obs_filter.clipped) if v}
    if clipped:
        print(f"  inputs clamped to the training range (ticks): {clipped}")
    print(f"trial {k + 1}: {why} after {dur:.1f} s | " + "  ".join(f"{s_} {'YES' if v else 'no'}" for s_, v in stages.items())
          + (f" | safety holds {holds}" if holds else ""))
    LOG_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    np.savez(LOG_DIR / f"{be.name}_trial_{stamp}_{k + 1}.npz", **{k_: np.array(v) for k_, v in log.items()}, why=why)
    res = {"trial": k + 1, "backend": be.name, "time": stamp, "why": why, "seconds": round(dur, 2), **stages,
           "dry": bool(getattr(be, "dry", False)), "ddim": a.ddim, "sync": a.sync}
    if why == "Ctrl+C":
        res["interrupted"] = True
    return res


def main():
    ap = argparse.ArgumentParser(description="Run the diffusion policy on the SO-101 (or the sim stand-in)")
    ap.add_argument("--policy", default="results/policy/policy.pt")
    ap.add_argument("--sim", action="store_true", help="MuJoCo arm and cubes instead of the hardware (tests this loop)")
    ap.add_argument("--dry", action="store_true", help="real: read the arm and camera, never write the motors")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--hz", type=float, default=20)
    ap.add_argument("--ddim", type=int, default=10, help="DDIM steps; 0 = the full 100-step DDPM sampler (slow on CPU)")
    ap.add_argument("--sync", action="store_true", help="plan, then execute T_a actions (as in sim eval); default plans ahead")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--min-z", type=float, default=0.008, help="never command the gripper site below this height (m)")
    ap.add_argument("--max-reach", type=float, default=0.38)
    ap.add_argument("--xy-tol", type=float, default=0.015)
    ap.add_argument("--z-tol", type=float, default=0.012)
    ap.add_argument("--max-lost", type=float, default=0, help="end the trial if a cube is unseen this many seconds; 0 = never")
    ap.add_argument("--home-seconds", type=float, default=4.0)
    ap.add_argument("--port", default=PORT)
    ap.add_argument("--id", default=ROBOT_ID)
    ap.add_argument("--kp", type=int, default=32)
    ap.add_argument("--grip-torque", type=int, default=150, help="gripper Torque_Limit (0-1000); servo overload trips near 200")
    ap.add_argument("--view", action="store_true", help="live camera window with the tracked cubes")
    ap.add_argument("--record", action="store_true", help="save the camera view of each trial to logs/*.mp4")
    ap.add_argument("--yes", action="store_true", help="do not wait for Enter between trials")
    ap.add_argument("--fast", action="store_true", help="sim: no real-time pacing")
    ap.add_argument("--seed", type=int, default=20000)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    cv2.setNumThreads(2)
    policy = DiffusionPolicy.load(a.policy).eval()
    planner = Planner(policy, a.ddim)
    t = time.perf_counter()
    planner.run_sync(np.zeros((policy.T_o, policy.obs_dim), np.float32), 0)
    print(f"policy {a.policy}: T_o {policy.T_o} T_p {policy.T_p} T_a {policy.T_a}, "
          f"{'DDIM ' + str(a.ddim) if a.ddim else 'DDPM 100'} steps, first plan {(time.perf_counter() - t) * 1000:.0f} ms")
    kin = Kinematics()
    be = SimBackend(a.seed) if a.sim else RealBackend(a.port, a.id, a.dry, a.kp, a.grip_torque)
    viewer = None
    if a.view and not a.sim:
        from real.view import Viewer
        viewer = Viewer("deploy")
    results = []
    out = LOG_DIR / f"{be.name}_trials.jsonl"
    try:
        for k in range(a.trials):
            r = run_trial(a, be, kin, planner, policy, viewer, k)
            if r == "quit":
                break
            if r is None:
                continue
            results.append(r)
            LOG_DIR.mkdir(exist_ok=True)
            with open(out, "a") as f:
                f.write(json.dumps(r) + "\n")
            if r.get("interrupted"):
                break
            if be.name == "real" and not a.dry:
                q = be.read()
                q[5] = 0.8
                be.command(q, be.read())
                time.sleep(0.5)
                print("  opening the gripper and going back to the start pose", flush=True)
                be.move_to(SIM_HOME, a.home_seconds)
            if be.name == "real" and k + 1 < a.trials and not a.yes:
                if input("Rearrange the cubes, then Enter for the next trial (q to stop): ").strip().lower() == "q":
                    break
    finally:
        if viewer is not None:
            viewer.close()
        be.close()
    if results:
        n = len(results)
        print(f"\n{n} trial(s): " + "  ".join(f"{s} {sum(r[s] for r in results)}/{n}" for s in ("grasp", "lift", "place", "success"))
              + f"   (appended to {out})")
    if be.name == "real" and not a.dry:
        print("Torque is still ON (the arm holds). Release: venv/bin/python -m real.so101 torque-off")


if __name__ == "__main__":
    main()
