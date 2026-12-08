import argparse
import time
from pathlib import Path

import mujoco.viewer
import numpy as np

from env import Env
from expert import ScriptedExpert


def saved_episode(path, idx):
    d = np.load(path)
    ends = d["episode_ends"]
    if not 0 <= idx < len(ends):
        raise SystemExit(f"{path} has {len(ends)} episodes; --episode must be 0..{len(ends) - 1}")
    start = 0 if idx == 0 else ends[idx - 1]
    return int(d["seeds"][idx]), d["action"][start:ends[idx]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/demos.npz"))
    p.add_argument("--episode", type=int, default=0, help="which saved episode to replay")
    p.add_argument("--seed", type=int, default=None, help="run the expert live on this seed instead")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed (1.0 = real time)")
    args = p.parse_args()

    env = Env(max_steps=400)

    if args.seed is None:
        seed, actions = saved_episode(args.data, args.episode)
        print(f"replaying episode {args.episode} (seed {seed}, {len(actions)} steps) from {args.data}")
        next_action = iter(actions).__next__
        n_steps = len(actions)
    else:
        seed = args.seed
        expert = ScriptedExpert(env, rng=np.random.default_rng(seed))
        print(f"running the expert live on seed {seed}")
        next_action = expert.act
        n_steps = env.max_steps

    env.reset(seed=seed)
    if args.seed is not None:
        expert.reset()

    dt = env.control_dt / args.speed
    with mujoco.viewer.launch_passive(env.model, env.data) as v:
        for _ in range(n_steps):
            if not v.is_running():
                return
            t0 = time.time()
            env.step(next_action())
            v.sync()
            time.sleep(max(0.0, dt - (time.time() - t0)))
            if args.seed is not None and expert.done:
                break

        print(f"{'SUCCESS' if env.is_success() else 'FAIL'}  placement error {env.placement_error() * 1000:.1f} mm"
              f"  ({env.time:.1f} s sim time). Close the window to exit.")
        while v.is_running():
            v.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
