from collections import deque
from typing import override

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gear_nas.space import CellType
from gear_nas.supernet import Supernet

STATE_DIM = 128
HISTORY = 8


def mgda_weight(*, nat: Tensor, adv: Tensor) -> Tensor:
    diff = nat - adv
    return (torch.dot(adv, adv - nat) / diff.dot(diff).clamp_min(1e-12)).clamp(
        0, 1
    )


class GradientProxy(nn.Module):
    def __init__(self, *, outputs: int, hidden: int) -> None:
        super().__init__()
        head = nn.Linear(hidden, 2 * outputs)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        self.net = nn.Sequential(nn.Linear(STATE_DIM, hidden), nn.ReLU(), head)
        self.scale = nn.Parameter(torch.zeros(()), requires_grad=False)
        self.anchor = nn.Parameter(
            torch.zeros(2 * outputs), requires_grad=False
        )

    def residual(self, h: Tensor) -> Tensor:
        return self.net(h) * self.scale.exp()

    @override
    def forward(self, h: Tensor) -> tuple[Tensor, Tensor]:
        nat, adv = (self.anchor + self.residual(h)).chunk(2)
        return nat, adv


class SearchState:
    def __init__(self) -> None:
        self.losses = {
            key: deque([0.0] * HISTORY, maxlen=HISTORY)
            for key in ("train_nat", "train_adv", "val_nat", "val_adv")
        }
        self.grad_stats = deque([0.0] * 16, maxlen=16)

    def record(self, key: str, value: float) -> None:
        self.losses[key].append(value)

    def record_grads(self, *, supernet: Supernet) -> None:
        grads = [
            p.grad for p in supernet.weight_parameters() if p.grad is not None
        ]
        stacked = torch.stack(torch._foreach_norm(grads))
        self.grad_stats.extend(
            torch.stack([
                stacked.norm(),
                stacked.mean(),
                stacked.std(),
                stacked.max(),
            ]).tolist()
        )

    def vector(self, *, supernet: Supernet) -> Tensor:
        parts = [torch.tensor([v for d in self.losses.values() for v in d])]
        for cell_type in CellType:
            probs = supernet.probabilities(cell_type).detach().cpu()
            mean = probs.mean(dim=0)
            entropy = -(probs.clamp_min(1e-12).log() * probs).sum(dim=1).mean()
            parts.append(
                torch.cat([
                    mean,
                    entropy[None],
                    probs.max(dim=1).values.mean()[None],
                ])
            )
        parts.append(torch.tensor(list(self.grad_stats)))
        flat = torch.cat(parts).float()
        return F.pad(flat, (0, STATE_DIM - flat.numel()))[:STATE_DIM]


def flatten_grads(*, supernet: Supernet) -> Tensor:
    return torch.cat([p.grad.flatten() for p in supernet.arch_parameters()])


def assign_grads(*, supernet: Supernet, flat: Tensor) -> None:
    offset = 0
    for p in supernet.arch_parameters():
        p.grad = flat[offset : offset + p.numel()].view_as(p).clone()
        offset += p.numel()


def arch_size(*, supernet: Supernet) -> int:
    return sum(p.numel() for p in supernet.arch_parameters())
