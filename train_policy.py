import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import Normalizer, SequenceDataset, load_episodes
from policy import EMA, DiffusionPolicy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/demos.npz"))
    p.add_argument("--out", type=Path, default=Path("results/policy"))
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--T-o", type=int, default=2, help="observation history length")
    p.add_argument("--T-p", type=int, default=16, help="predicted action horizon (divisible by 4)")
    p.add_argument("--T-a", type=int, default=8, help="actions executed per replan")
    p.add_argument("--episodes", type=int, default=300, help="use only the first N demos in the file (0 = all)")
    p.add_argument("--val-frac", type=float, default=0.05, help="fraction of episodes held out for val loss")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    episodes = load_episodes(args.data)
    if args.episodes:
        episodes = episodes[:args.episodes]
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(episodes))
    n_val = max(1, int(round(args.val_frac * len(episodes))))
    val_eps = [episodes[i] for i in order[:n_val]]
    train_eps = [episodes[i] for i in order[n_val:]]
    train_ds = SequenceDataset(train_eps, args.T_o, args.T_p, args.T_a)
    val_ds = SequenceDataset(val_eps, args.T_o, args.T_p, args.T_a)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                          num_workers=2, persistent_workers=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)

    obs_dim, action_dim = train_eps[0][0].shape[1], train_eps[0][1].shape[1]
    print(f"{len(train_eps)} train / {len(val_eps)} val episodes, {len(train_ds)} train windows, "
          f"obs_dim {obs_dim}, action_dim {action_dim}, device {device}")

    policy = DiffusionPolicy(obs_dim, action_dim, args.T_o, args.T_p, args.T_a)
    policy.set_normalizers(Normalizer.fit(np.concatenate([o for o, _ in train_eps])),
                           Normalizer.fit(np.concatenate([a for _, a in train_eps])))
    policy.to(device)
    ema = EMA(policy)
    print(f"{sum(p.numel() for p in policy.parameters()) / 1e6:.1f}M parameters")

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-6)
    total_steps = args.epochs * len(train_dl)
    lr_at = lambda s: s / args.warmup_steps if s < args.warmup_steps else \
        0.5 * (1 + math.cos(math.pi * (s - args.warmup_steps) / max(1, total_steps - args.warmup_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    history = {"train_loss": [], "val_loss": [], "epoch": []}
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        policy.train()
        losses = []
        for obs, action in train_dl:
            loss = policy.compute_loss(obs.to(device), action.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            ema.update(policy)
            losses.append(loss.item())

        with torch.no_grad():
            val = [ema.model.compute_loss(o.to(device), a.to(device)).item() for o, a in val_dl]
        history["epoch"].append(epoch)
        history["train_loss"].append(float(np.mean(losses)))
        history["val_loss"].append(float(np.mean(val)))
        print(f"epoch {epoch:4d}  train {history['train_loss'][-1]:.4f}  val(ema) {history['val_loss'][-1]:.4f}  "
              f"lr {sched.get_last_lr()[0]:.2e}  {time.time() - t_start:.0f}s")

    ema.model.save(args.out / "policy.pt")
    (args.out / "history.json").write_text(json.dumps(history))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(history["epoch"], history["train_loss"], label="train")
        ax.plot(history["epoch"], history["val_loss"], label="val (EMA)")
        ax.set(xlabel="epoch", ylabel="noise-prediction MSE", yscale="log", title="Diffusion Policy training")
        ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
        fig.savefig(args.out / "loss.png", dpi=150)
    except ImportError:
        pass
    print(f"done; model saved to {args.out / 'policy.pt'}")


if __name__ == "__main__":
    main()
