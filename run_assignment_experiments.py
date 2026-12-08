"""Train and plot every experiment required by the diffusion homework."""

import argparse
import json
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import make_grid

from train import DiffusionSampler, FullyConnectedNet
from UNet_2D import UNet


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def config_name(schedule, timesteps):
    return f"{schedule}_{timesteps}_steps"


def save_history(history, path):
    path.write_text(json.dumps(history))


def load_history(path):
    return json.loads(path.read_text())


def plot_loss(history, title, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history, linewidth=1)
    ax.set(title=title, xlabel="Training iteration", ylabel="MSE loss")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_loss_comparison(histories, title, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, history in histories.items():
        values = np.asarray(history)
        window = min(100, max(1, len(values) // 20))
        if window > 1:
            values = np.convolve(values, np.ones(window) / window, mode="valid")
        ax.plot(values, label=label.replace("_", " "))
    ax.set(title=title, xlabel="Training iteration", ylabel="MSE loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def sample_spiral(n_samples, device):
    """Generate a balanced two-arm spiral and standardize it."""
    half = n_samples // 2
    theta = torch.sqrt(torch.rand(half, device=device)) * 3.5 * math.pi
    radius = theta
    arm = torch.stack((radius * theta.cos(), radius * theta.sin()), dim=1)
    points = torch.cat((arm, -arm), dim=0)
    if points.shape[0] < n_samples:
        points = torch.cat((points, points[:1]), dim=0)
    points = points + 0.25 * torch.randn_like(points)
    return points / points.std(dim=0, keepdim=True)


@torch.no_grad()
def plot_spiral_samples(model, sampler, device, path, n_samples=2000):
    model.eval()
    generated = sampler.p_sample_loop(model, torch.randn(n_samples, 2, device=device))
    target = sample_spiral(n_samples, device)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].scatter(target[:, 0].cpu(), target[:, 1].cpu(), s=3, alpha=0.5)
    axes[0].set_title("Target spiral")
    axes[1].scatter(generated[:, 0].cpu(), generated[:, 1].cpu(), s=3, alpha=0.5)
    axes[1].set_title("DDPM samples")
    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def train_spiral(schedule, timesteps, args, device, output_dir):
    seed_everything(args.seed)
    name = config_name(schedule, timesteps)
    checkpoint = output_dir / f"{name}.pt"
    history_path = output_dir / f"{name}_loss.json"
    model = FullyConnectedNet(3, [128] * 3, 2, timesteps, "relu").to(device)
    sampler = DiffusionSampler(timesteps, schedule).to(device)

    if checkpoint.exists() and history_path.exists() and not args.force:
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        history = load_history(history_path)
        print(f"Reusing {checkpoint}")
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.spiral_lr)
        history = []
        model.train()
        for iteration in range(args.spiral_iterations):
            x0 = sample_spiral(args.spiral_batch_size, device)
            t = torch.randint(0, timesteps, (x0.shape[0],), device=device)
            xt, noise = sampler.q_sample(x0, t)
            loss = F.mse_loss(model(xt, t), noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            history.append(loss.item())
            if (iteration + 1) % max(1, args.spiral_iterations // 10) == 0:
                print(f"Spiral {name}: {iteration + 1}/{args.spiral_iterations}, loss={loss.item():.5f}")
        torch.save(model.state_dict(), checkpoint)
        save_history(history, history_path)

    plot_loss(history, f"Spiral loss: {name}", output_dir / f"{name}_loss.png")
    plot_spiral_samples(model, sampler, device, output_dir / f"{name}_samples.png", args.spiral_samples)
    return history


def mnist_model(device):
    return UNet(in_channels=1, heads=2, dim_head=16, time_emb_dim=64).to(device)


def mnist_loader(args, device):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    if args.mnist_limit:
        dataset = Subset(dataset, range(min(args.mnist_limit, len(dataset))))
    return DataLoader(
        dataset,
        batch_size=args.mnist_batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )


def plot_forward_process(sampler, image, timesteps, title, path):
    sample_times = sorted(set([0, timesteps // 4, timesteps // 2, 3 * timesteps // 4, timesteps - 1]))
    generator = torch.Generator(device=image.device).manual_seed(1234)
    noise = torch.randn(image.shape, device=image.device, generator=generator)
    images = []
    for step in sample_times:
        t = torch.full((image.shape[0],), step, dtype=torch.long, device=image.device)
        noisy, _ = sampler.q_sample(image, t, noise=noise)
        images.append(noisy[0, 0].cpu())

    fig, axes = plt.subplots(1, len(images), figsize=(2.2 * len(images), 2.4))
    for ax, noisy, step in zip(axes, images, sample_times):
        ax.imshow(((noisy + 1) / 2).clamp(0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"t={step}")
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


@torch.no_grad()
def reverse_states(model, sampler, shape, device):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(1234)
    xt = torch.randn(shape, device=device, generator=generator)
    targets = {sampler.timesteps - 1, 3 * sampler.timesteps // 4,
               sampler.timesteps // 2, sampler.timesteps // 4, 0}
    states = []
    for step in reversed(range(sampler.timesteps)):
        t = torch.full((shape[0],), step, dtype=torch.long, device=device)
        xt = sampler.p_sample(model, xt, t)
        if step in targets:
            states.append((step, xt.detach().cpu()))
    return states


def plot_reverse_process(model, sampler, device, title, path):
    states = reverse_states(model, sampler, (1, 1, 28, 28), device)
    fig, axes = plt.subplots(1, len(states), figsize=(2.2 * len(states), 2.4))
    for ax, (step, image) in zip(axes, states):
        ax.imshow(((image[0, 0] + 1) / 2).clamp(0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"t={step}")
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


@torch.no_grad()
def plot_mnist_samples(model, sampler, device, path, n_samples):
    model.eval()
    samples = sampler.p_sample_loop(model, torch.randn(n_samples, 1, 28, 28, device=device))
    grid = make_grid(((samples + 1) / 2).clamp(0, 1), nrow=max(1, int(math.sqrt(n_samples))))
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(grid.permute(1, 2, 0).cpu())
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def train_mnist(schedule, timesteps, args, device, output_dir, loader, example_image):
    seed_everything(args.seed)
    name = config_name(schedule, timesteps)
    checkpoint = output_dir / f"{name}.pt"
    history_path = output_dir / f"{name}_loss.json"
    model = mnist_model(device)
    sampler = DiffusionSampler(timesteps, schedule).to(device)

    if checkpoint.exists() and history_path.exists() and not args.force:
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        history = load_history(history_path)
        print(f"Reusing {checkpoint}")
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.mnist_lr)
        history = []
        model.train()
        for epoch in range(args.mnist_epochs):
            for batch_index, (x0, _) in enumerate(loader):
                x0 = x0.to(device, non_blocking=True)
                t = torch.randint(0, timesteps, (x0.shape[0],), device=device)
                xt, noise = sampler.q_sample(x0, t)
                loss = F.mse_loss(model(xt, t), noise)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                history.append(loss.item())
                if args.max_mnist_batches and batch_index + 1 >= args.max_mnist_batches:
                    break
            print(f"MNIST {name}: epoch {epoch + 1}/{args.mnist_epochs}, loss={history[-1]:.5f}")
        torch.save(model.state_dict(), checkpoint)
        save_history(history, history_path)

    plot_loss(history, f"MNIST loss: {name}", output_dir / f"{name}_loss.png")
    plot_forward_process(sampler, example_image, timesteps, f"Forward process: {name}",
                         output_dir / f"{name}_forward.png")
    plot_reverse_process(model, sampler, device, f"Reverse process: {name}",
                         output_dir / f"{name}_reverse.png")
    plot_mnist_samples(model, sampler, device, output_dir / f"{name}_samples.png", args.mnist_samples)
    return history


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("all", "spiral", "mnist"), default="mnist")
    parser.add_argument("--schedules", nargs="+", default=["scaled_linear", "cosine"])
    parser.add_argument("--timesteps", nargs="+", type=int, default=[100, 500])
    parser.add_argument("--output-dir", type=Path, default=Path("assignment_results"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="Retrain even when checkpoints exist")
    parser.add_argument("--spiral-iterations", type=int, default=1000)
    parser.add_argument("--spiral-batch-size", type=int, default=1024)
    parser.add_argument("--spiral-samples", type=int, default=2000)
    parser.add_argument("--spiral-lr", type=float, default=1e-3)
    parser.add_argument("--mnist-epochs", type=int, default=2)
    parser.add_argument("--mnist-batch-size", type=int, default=128)
    parser.add_argument("--mnist-samples", type=int, default=4)
    parser.add_argument("--mnist-lr", type=float, default=2e-4)
    parser.add_argument("--mnist-limit", type=int, default=0)
    parser.add_argument("--max-mnist-batches", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configurations = [(schedule, steps) for schedule in args.schedules for steps in args.timesteps]

    if args.dataset in ("all", "spiral"):
        output_dir = args.output_dir / "spiral"
        output_dir.mkdir(parents=True, exist_ok=True)
        histories = {}
        for schedule, steps in configurations:
            name = config_name(schedule, steps)
            histories[name] = train_spiral(schedule, steps, args, device, output_dir)
        plot_loss_comparison(histories, "Spiral DDPM loss comparison",
                             output_dir / "spiral_loss_comparison.png")

    if args.dataset in ("all", "mnist"):
        output_dir = args.output_dir / "mnist"
        output_dir.mkdir(parents=True, exist_ok=True)
        loader = mnist_loader(args, device)
        example_image = next(iter(loader))[0][:1].to(device)
        histories = {}
        for schedule, steps in configurations:
            name = config_name(schedule, steps)
            histories[name] = train_mnist(
                schedule, steps, args, device, output_dir, loader, example_image
            )
        plot_loss_comparison(histories, "MNIST UNet DDPM loss comparison",
                             output_dir / "mnist_loss_comparison.png")

    print(f"Finished. Plots and checkpoints are in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
