import math

import torch
from torch import nn, Tensor


class SinusoidalEmbeddings(nn.Module):
    def __init__(self, dim: int, theta: int = 10000):
        super().__init__()
        self.dim, self.theta = dim, theta

    def forward(self, x: Tensor) -> Tensor:
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, device=x.device) * -(math.log(self.theta) / (half - 1)))
        emb = x.float()[:, None] * freqs[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class FiLM(nn.Module):
    def forward(self, x: Tensor, gamma: Tensor, beta: Tensor) -> Tensor:
        return gamma.unsqueeze(-1) * x + beta.unsqueeze(-1)


class Conv1dBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, n_groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_ch),
            nn.Mish(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class FiLMResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, kernel_size: int = 5, n_groups: int = 8):
        super().__init__()
        self.block1 = Conv1dBlock(in_ch, out_ch, kernel_size, n_groups)
        self.block2 = Conv1dBlock(out_ch, out_ch, kernel_size, n_groups)
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, out_ch * 2))
        self.film = FiLM()
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        gamma, beta = self.cond_encoder(cond).chunk(2, dim=-1)
        h = self.film(self.block1(x), gamma, beta)
        h = self.block2(h)
        return h + self.skip(x)


class FiLMUNet1D(nn.Module):
    def __init__(self, action_dim: int, global_cond_dim: int, step_embed_dim: int = 256,
                 down_dims=(256, 512, 1024), kernel_size: int = 5, n_groups: int = 8):
        super().__init__()
        self.step_encoder = nn.Sequential(
            SinusoidalEmbeddings(step_embed_dim),
            nn.Linear(step_embed_dim, step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(step_embed_dim * 4, step_embed_dim),
        )
        cond_dim = step_embed_dim + global_cond_dim
        dims = [action_dim, *down_dims]
        res = lambda i, o: FiLMResBlock1D(i, o, cond_dim, kernel_size, n_groups)

        self.downs = nn.ModuleList()
        for i, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
            last = i == len(down_dims) - 1
            self.downs.append(nn.ModuleList([
                res(d_in, d_out),
                res(d_out, d_out),
                nn.Conv1d(d_out, d_out, 3, stride=2, padding=1) if not last else nn.Identity(),
            ]))

        self.mid = nn.ModuleList([res(down_dims[-1], down_dims[-1]), res(down_dims[-1], down_dims[-1])])

        self.ups = nn.ModuleList()
        rev = list(reversed(down_dims))
        for d_in, d_out in zip(rev[:-1], rev[1:]):
            self.ups.append(nn.ModuleList([
                res(d_in * 2, d_out),
                res(d_out, d_out),
                nn.ConvTranspose1d(d_out, d_out, 4, stride=2, padding=1),
            ]))

        self.final = nn.Sequential(
            Conv1dBlock(down_dims[0], down_dims[0], kernel_size, n_groups),
            nn.Conv1d(down_dims[0], action_dim, 1),
        )

    def forward(self, sample: Tensor, timestep: Tensor, global_cond: Tensor) -> Tensor:
        x = sample.transpose(1, 2)
        cond = torch.cat([self.step_encoder(timestep), global_cond], dim=-1)

        skips = []
        for res1, res2, down in self.downs:
            x = res2(res1(x, cond), cond)
            skips.append(x)
            x = down(x)

        for block in self.mid:
            x = block(x, cond)

        for res1, res2, up in self.ups:
            x = torch.cat([x, skips.pop()], dim=1)
            x = res2(res1(x, cond), cond)
            x = up(x)

        return self.final(x).transpose(1, 2)


if __name__ == "__main__":
    B, T_o, T_p, obs_dim, action_dim = 4, 2, 16, 19, 6
    net = FiLMUNet1D(action_dim, global_cond_dim=T_o * obs_dim)
    out = net(torch.randn(B, T_p, action_dim), torch.randint(0, 100, (B,)), torch.randn(B, T_o * obs_dim))
    print("out", tuple(out.shape), f"params {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M")
