import numpy as np
import torch
from torch import nn, Tensor
from torch.utils.data import Dataset


class Normalizer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("scale", torch.ones(dim))
        self.register_buffer("offset", torch.zeros(dim))

    @classmethod
    def fit(cls, data: np.ndarray, eps: float = 1e-4) -> "Normalizer":
        lo, hi = data.min(axis=0), data.max(axis=0)
        span = hi - lo
        const = span < eps
        scale = np.where(const, 1.0, 2.0 / np.where(const, 1.0, span))
        offset = np.where(const, -(hi + lo) / 2, -1.0 - lo * scale)
        n = cls(data.shape[1])
        n.scale.copy_(torch.as_tensor(scale, dtype=torch.float32))
        n.offset.copy_(torch.as_tensor(offset, dtype=torch.float32))
        return n

    def normalize(self, x: Tensor) -> Tensor:
        return x * self.scale + self.offset

    def unnormalize(self, x: Tensor) -> Tensor:
        return (x - self.offset) / self.scale


def load_episodes(path):
    d = np.load(path)
    ends = d["episode_ends"]
    starts = np.r_[0, ends[:-1]]
    return [(d["obs"][s:e].astype(np.float32), d["action"][s:e].astype(np.float32)) for s, e in zip(starts, ends)]


class SequenceDataset(Dataset):
    def __init__(self, episodes, T_o: int = 2, T_p: int = 16, T_a: int = 8):
        self.episodes, self.T_o, self.T_p = episodes, T_o, T_p
        pad_before, pad_after = T_o - 1, T_a - 1
        self.index = [(ep, s)
                      for ep, (obs, _) in enumerate(episodes)
                      for s in range(-pad_before, len(obs) - T_p + pad_after + 1)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ep, s = self.index[i]
        obs, act = self.episodes[ep]
        steps = np.clip(np.arange(s, s + self.T_p), 0, len(obs) - 1)
        return torch.from_numpy(obs[steps[:self.T_o]]), torch.from_numpy(act[steps])
