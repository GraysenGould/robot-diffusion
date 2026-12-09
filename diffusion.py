import torch
import torch.nn.functional as F
from torch import nn, Tensor


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> Tensor:
    x = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999).float()


def _extract(v: Tensor, t: Tensor, x: Tensor) -> Tensor:
    return v.gather(0, t).reshape(-1, *[1] * (x.dim() - 1))


class DDPM(nn.Module):
    def __init__(self, timesteps: int = 100, clip_sample: bool = True):
        super().__init__()
        self.clip_sample = clip_sample
        beta = cosine_beta_schedule(timesteps)
        alpha = 1.0 - beta
        alpha_bar = alpha.cumprod(dim=0)
        alpha_bar_prev = F.pad(alpha_bar[:-1], (1, 0), value=1.0)
        self.register_buffer("beta", beta)
        self.register_buffer("alpha", alpha)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("alpha_bar_prev", alpha_bar_prev)
        self.register_buffer("post_c0", beta * alpha_bar_prev.sqrt() / (1 - alpha_bar))
        self.register_buffer("post_ct", (1 - alpha_bar_prev) * alpha.sqrt() / (1 - alpha_bar))
        self.register_buffer("post_var", beta * (1 - alpha_bar_prev) / (1 - alpha_bar))

    @property
    def timesteps(self) -> int:
        return len(self.beta)

    def q_sample(self, x0: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        ab = _extract(self.alpha_bar, t, x0)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def loss(self, model: nn.Module, x0: Tensor, cond: Tensor) -> Tensor:
        t = torch.randint(0, self.timesteps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t, cond), noise)

    @torch.no_grad()
    def p_sample(self, model: nn.Module, xt: Tensor, t: Tensor, cond: Tensor, generator=None) -> Tensor:
        eps = model(xt, t, cond)
        ab = _extract(self.alpha_bar, t, xt)
        x0 = (xt - (1 - ab).sqrt() * eps) / ab.sqrt()
        if self.clip_sample:
            x0 = x0.clamp(-1, 1)
        mean = _extract(self.post_c0, t, xt) * x0 + _extract(self.post_ct, t, xt) * xt
        noise = torch.randn(xt.shape, device=xt.device, generator=generator)
        not_last = (t > 0).float().reshape(-1, *[1] * (xt.dim() - 1))
        return mean + not_last * _extract(self.post_var, t, xt).sqrt() * noise

    @torch.no_grad()
    def sample(self, model: nn.Module, shape, cond: Tensor, generator=None) -> Tensor:
        x = torch.randn(shape, device=cond.device, generator=generator)
        for k in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), k, device=cond.device, dtype=torch.long)
            x = self.p_sample(model, x, t, cond, generator)
        return x

    @torch.no_grad()
    def ddim_sample(self, model: nn.Module, shape, cond: Tensor, steps: int = 10, generator=None) -> Tensor:
        x = torch.randn(shape, device=cond.device, generator=generator)
        ks = torch.linspace(self.timesteps - 1, 0, steps).round().long().tolist()
        for i, k in enumerate(ks):
            t = torch.full((shape[0],), k, device=cond.device, dtype=torch.long)
            eps = model(x, t, cond)
            ab = self.alpha_bar[k]
            x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
            if self.clip_sample:
                x0 = x0.clamp(-1, 1)
                eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            if i == len(ks) - 1:
                return x0
            ab_next = self.alpha_bar[ks[i + 1]]
            x = ab_next.sqrt() * x0 + (1 - ab_next).sqrt() * eps
        return x
