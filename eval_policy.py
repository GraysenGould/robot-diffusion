import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from env import Env
from policy import DiffusionPolicy

STAGES = ["grasp", "lift", "place", "release"]


def run_batch(policy, seeds, device, max_steps, record=0):
    envs = [Env(max_steps=max_steps) for _ in seeds]
    obs = [e.reset(seed=s).to_array() for e, s in zip(envs, seeds)]
    hist = [[o] * policy.T_o for o in obs]
    n = len(envs)
    stage = {k: np.zeros(n, bool) for k in STAGES}
    success_step = np.full(n, -1)
    active = np.ones(n, bool)
    frames = [[] for _ in range(min(record, n))]
    gen = torch.Generator(device=device).manual_seed(int(seeds[0]))

    step = 0
    while active.any() and step < max_steps:
        idx = np.flatnonzero(active)
        o = torch.as_tensor(np.stack([np.stack(hist[i][-policy.T_o:]) for i in idx]), device=device)
        actions = policy.predict_action(o, generator=gen).cpu().numpy()
        for k in range(policy.T_a):
            for j, i in enumerate(idx):
                if not active[i]:
                    continue
                env = envs[i]
                ob = env.step(actions[j, k]).to_array()
                hist[i].append(ob)
                touching = env.small_touching_robot()
                lifted = env.is_lifted()
                stage["grasp"][i] |= touching and lifted
                stage["lift"][i] |= lifted
                stage["place"][i] |= env.is_stacked() and touching
                if env.is_success():
                    stage["release"][i] = True
                    success_step[i] = env.steps
                    active[i] = False
                if i < len(frames):
                    frames[i].append(env.render(width=480, height=360))
            step += 1
            if step >= max_steps:
                break

    place_err = np.array([e.placement_error() * 1000 for e in envs])
    for e in envs:
        e.close()
    return stage, success_step, place_err, frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=Path, default=Path("results/policy/policy.pt"))
    p.add_argument("--out", type=Path, default=Path("results/eval"))
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=10000, help="first eval seed; training demos used seeds < 1000")
    p.add_argument("--batch", type=int, default=50, help="episodes rolled out in parallel")
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--videos", type=int, default=0, help="record this many episodes to mp4 (needs MUJOCO_GL=egl, imageio)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    policy = DiffusionPolicy.load(args.policy, map_location=device).to(device).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"policy {args.policy}: T_o={policy.T_o} T_p={policy.T_p} T_a={policy.T_a}, "
          f"{args.episodes} episodes from seed {args.seed}, device {device}")

    seeds = np.arange(args.seed, args.seed + args.episodes)
    stage = {k: [] for k in STAGES}
    success_step, place_err, videos = [], [], []
    t0 = time.time()
    for b in range(0, len(seeds), args.batch):
        batch = seeds[b:b + args.batch]
        rec = max(0, args.videos - len(videos))
        st, ss, pe, frames = run_batch(policy, batch, device, args.max_steps, record=rec)
        for k in STAGES:
            stage[k].extend(st[k].tolist())
        success_step.extend(ss.tolist())
        place_err.extend(pe.tolist())
        videos.extend(zip(batch[:len(frames)].tolist(), frames))
        print(f"{b + len(batch)}/{len(seeds)} episodes, success so far {np.mean(stage['release']):.0%}, "
              f"{time.time() - t0:.0f}s")

    ss = np.array(success_step)
    pe = np.array(place_err)
    ok = ss >= 0
    control_dt = Env().control_dt
    results = {
        "episodes": len(seeds),
        "seeds": seeds.tolist(),
        "stage_success_rate": {k: float(np.mean(stage[k])) for k in STAGES},
        "success_rate": float(ok.mean()),
        "placement_error_mm_successful": {"mean": float(pe[ok].mean()) if ok.any() else None,
                                          "median": float(np.median(pe[ok])) if ok.any() else None},
        "placement_error_mm_all_median": float(np.median(pe)),
        "time_to_success_s": {"mean": float(ss[ok].mean() * control_dt) if ok.any() else None,
                              "median": float(np.median(ss[ok]) * control_dt) if ok.any() else None},
        "per_episode": [{"seed": int(s), **{k: bool(stage[k][i]) for k in STAGES},
                         "success_step": int(ss[i]), "placement_error_mm": float(pe[i])}
                        for i, s in enumerate(seeds)],
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2))

    print("\nstage success rates:")
    for k in STAGES:
        print(f"  {k:8s} {results['stage_success_rate'][k]:.0%}")
    print(f"stack success {results['success_rate']:.0%} over {len(seeds)} episodes")
    if ok.any():
        print(f"placement error (successful) mean {pe[ok].mean():.1f} mm, median {np.median(pe[ok]):.1f} mm")
        print(f"time to success mean {ss[ok].mean() * control_dt:.1f} s")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    rates = [results["stage_success_rate"][k] * 100 for k in STAGES]
    axes[0].bar(STAGES, rates, color="#4C72B0")
    for i, r in enumerate(rates):
        axes[0].text(i, r + 1, f"{r:.0f}%", ha="center")
    axes[0].set(ylim=(0, 110), ylabel="% of episodes", title=f"Stage success ({len(seeds)} episodes)")
    axes[1].hist(np.clip(pe, 0, 100), bins=30, color="#DD8452")
    axes[1].axvline(15, color="k", ls="--", lw=1, label="stack tolerance (15 mm)")
    axes[1].set(xlabel="final placement error (mm, clipped at 100)", ylabel="episodes", title="Placement error")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(args.out / "eval.png", dpi=150)

    if videos:
        try:
            import imageio.v2 as imageio
            for seed, fr in videos:
                ok_s = results["per_episode"][int(seed - args.seed)]["release"]
                path = args.out / f"rollout_seed{seed}_{'success' if ok_s else 'fail'}.mp4"
                imageio.mimsave(path, fr, fps=round(1 / control_dt))
                print("wrote", path)
        except ImportError:
            print("imageio not installed; skipped videos")
    print(f"results in {args.out}")


if __name__ == "__main__":
    main()
