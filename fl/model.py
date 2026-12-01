"""2-layer fully connected network: 784 -> 128 (ReLU) -> 62."""
from __future__ import annotations

import torch
import torch.nn as nn

from .data import IMG_PIXELS, NUM_CLASSES


class MLP(nn.Module):
    def __init__(self, in_dim: int = IMG_PIXELS, hidden: int = 128, out_dim: int = NUM_CLASSES):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def make_model(seed: int = 0) -> MLP:
    g = torch.random.fork_rng(devices=[])
    with g:
        torch.manual_seed(seed)
        m = MLP()
    return m


def get_flat(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).clone()


def set_flat(model: nn.Module, flat: torch.Tensor) -> None:
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(flat[i:i + n].view_as(p))
            i += n
    assert i == flat.numel(), "flat vector size mismatch"
