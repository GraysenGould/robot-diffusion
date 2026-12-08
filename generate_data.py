import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from env import Env
from expert import ScriptedExpert

HOLD_STEPS = 10


def run_episode(env, expert, seed, viewer=None):
    obs = env.reset(seed=seed)
    expert.rng = np.random.default_rng(seed)
    expert.reset()
    obs_list, act_list = [], []
    hold = 0
    while env.steps < env.max_steps and hold < HOLD_STEPS:
        t0 = time.time()
        action = expert.act()
        obs_list.append(obs.to_array())
        act_list.append(action.astype(np.float32))
        obs = env.step(action)
        if expert.done:
            hold += 1
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
            time.sleep(max(0, env.control_dt - (time.time() - t0)))
    return np.stack(obs_list), np.stack(act_list), env.is_success()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=500, help="number of expert rollouts to attempt")
    p.add_argument("--seed", type=int, default=0, help="first episode seed; episode i uses seed + i")
    p.add_argument("--out", type=Path, default=Path("data/demos.npz"))
    p.add_argument("--view", action="store_true", help="show the MuJoCo viewer (and don't save)")
    args = p.parse_args()

    env = Env(max_steps=400)
    expert = ScriptedExpert(env, rng=np.random.default_rng(args.seed))

    if args.view:
        with mujoco.viewer.launch_passive(env.model, env.data) as v:
            for i in range(args.episodes):
                if not v.is_running():
                    break
                _, _, ok = run_episode(env, expert, args.seed + i, viewer=v)
                print(f"episode {i}: {'success' if ok else 'FAIL'}  placement error {env.placement_error()*1000:.1f} mm")
        return

    all_obs, all_act, episode_ends, kept_seeds = [], [], [], []
    n_total = 0
    for i in range(args.episodes):
        obs, act, ok = run_episode(env, expert, args.seed + i)
        if ok:
            all_obs.append(obs); all_act.append(act)
            n_total += len(obs)
            episode_ends.append(n_total)
            kept_seeds.append(args.seed + i)
        if (i + 1) % 10 == 0 or i + 1 == args.episodes:
            print(f"{i + 1}/{args.episodes} episodes, {len(episode_ends)} kept ({len(episode_ends) / (i + 1):.0%})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        obs=np.concatenate(all_obs),
        action=np.concatenate(all_act),
        episode_ends=np.array(episode_ends),
        seeds=np.array(kept_seeds),
        control_hz=1.0 / env.control_dt,
    )
    print(f"saved {len(episode_ends)} episodes / {n_total} steps to {args.out}")


if __name__ == "__main__":
    main()
