import copy

import torch
from torch import nn, Tensor

from dataset import Normalizer
from diffusion import DDPM
from film_net import FiLMUNet1D


class DiffusionPolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, T_o: int = 2, T_p: int = 16, T_a: int = 8,
                 diffusion_steps: int = 100, down_dims=(128, 256, 512), kernel_size: int = 5):
        super().__init__()
        self.config = dict(obs_dim=obs_dim, action_dim=action_dim, T_o=T_o, T_p=T_p, T_a=T_a,
                           diffusion_steps=diffusion_steps, down_dims=tuple(down_dims), kernel_size=kernel_size)
        self.obs_dim, self.action_dim, self.T_o, self.T_p, self.T_a = obs_dim, action_dim, T_o, T_p, T_a
        self.model = FiLMUNet1D(action_dim, global_cond_dim=T_o * obs_dim,
                                down_dims=down_dims, kernel_size=kernel_size)
        self.ddpm = DDPM(diffusion_steps)
        self.obs_norm = Normalizer(obs_dim)
        self.action_norm = Normalizer(action_dim)

    def set_normalizers(self, obs_norm: Normalizer, action_norm: Normalizer):
        self.obs_norm.load_state_dict(obs_norm.state_dict())
        self.action_norm.load_state_dict(action_norm.state_dict())

    def _cond(self, obs: Tensor) -> Tensor:
        return self.obs_norm.normalize(obs).flatten(1)

    def compute_loss(self, obs: Tensor, action: Tensor) -> Tensor:
        return self.ddpm.loss(self.model, self.action_norm.normalize(action), self._cond(obs))

    @torch.no_grad()
    def predict_action(self, obs: Tensor, generator=None, ddim_steps: int = 0) -> Tensor:
        shape = (obs.shape[0], self.T_p, self.action_dim)
        if ddim_steps:
            a = self.ddpm.ddim_sample(self.model, shape, self._cond(obs), ddim_steps, generator)
        else:
            a = self.ddpm.sample(self.model, shape, self._cond(obs), generator)
        a = self.action_norm.unnormalize(a)
        start = self.T_o - 1
        return a[:, start:start + self.T_a]

    def save(self, path):
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, map_location="cpu") -> "DiffusionPolicy":
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        policy = cls(**ckpt["config"])
        policy.load_state_dict(ckpt["state_dict"])
        return policy


class EMA:
    def __init__(self, model: nn.Module, power: float = 0.75, max_decay: float = 0.9999):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.power, self.max_decay, self.step = power, max_decay, 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.step += 1
        decay = min(self.max_decay, max(0.0, 1 - (1 + self.step) ** -self.power))
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p, 1 - decay)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)
