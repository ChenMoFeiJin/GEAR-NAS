from collections.abc import Generator
from contextlib import contextmanager
from typing import override

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from gear_nas.ops import OPS, FactorizedReduce, ReLUConvBN
from gear_nas.space import (
    EDGES,
    STEPS,
    CellType,
    PruneScore,
    SearchSpace,
    cell_layout,
)


class Normalize(nn.Module):
    def __init__(
        self, *, mean: tuple[float, ...], std: tuple[float, ...]
    ) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean)[None, :, None, None])
        self.register_buffer("std", torch.tensor(std)[None, :, None, None])

    @override
    def forward(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.std


class MixedOp(nn.Module):
    def __init__(self, *, ops: tuple[str, ...], c: int, stride: int) -> None:
        super().__init__()
        self.ops = nn.ModuleList(OPS[op](c, stride, False) for op in ops)

    @override
    def forward(self, x: Tensor, weights: Tensor, active: list[int]) -> Tensor:
        return sum(weights[k] * self.ops[k](x) for k in active)


class SearchCell(nn.Module):
    def __init__(
        self,
        *,
        ops: tuple[str, ...],
        c_pp: int,
        c_p: int,
        c: int,
        reduction: bool,
        reduction_prev: bool,
    ) -> None:
        super().__init__()
        self.pre0 = (
            FactorizedReduce(c_in=c_pp, c_out=c, affine=False)
            if reduction_prev
            else ReLUConvBN(
                c_in=c_pp, c_out=c, kernel=1, stride=1, padding=0, affine=False
            )
        )
        self.pre1 = ReLUConvBN(
            c_in=c_p, c_out=c, kernel=1, stride=1, padding=0, affine=False
        )
        self.edges = nn.ModuleList(
            MixedOp(ops=ops, c=c, stride=2 if reduction and j < 2 else 1)
            for node in range(STEPS)
            for j in range(2 + node)
        )

    @override
    def forward(
        self, s0: Tensor, s1: Tensor, weights: Tensor, active: list[int]
    ) -> Tensor:
        states = [self.pre0(s0), self.pre1(s1)]
        offset = 0
        for node in range(STEPS):
            states.append(
                sum(
                    self.edges[offset + j](h, weights[offset + j], active)
                    for j, h in enumerate(states)
                )
            )
            offset += len(states) - 1
        return torch.cat(states[-STEPS:], dim=1)


class Supernet(nn.Module):
    def __init__(
        self,
        *,
        space: SearchSpace,
        classes: int,
        channels: int,
        cells: int,
        mean: tuple[float, ...],
        std: tuple[float, ...],
    ) -> None:
        super().__init__()
        self.space = space
        self.layout = cell_layout(cells=cells)
        self.normalize = Normalize(mean=mean, std=std)
        c_curr = 3 * channels
        self.stem = nn.Sequential(
            nn.Conv2d(3, c_curr, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_curr),
        )
        c_pp, c_p, c = c_curr, c_curr, channels
        reduction_prev = False
        self.cells = nn.ModuleList()
        for cell_type in self.layout:
            reduction = cell_type is CellType.REDUCTION
            if reduction:
                c *= 2
            self.cells.append(
                SearchCell(
                    ops=space.ops(cell_type=cell_type),
                    c_pp=c_pp,
                    c_p=c_p,
                    c=c,
                    reduction=reduction,
                    reduction_prev=reduction_prev,
                )
            )
            reduction_prev = reduction
            c_pp, c_p = c_p, STEPS * c
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c_p, classes)
        )
        self.alphas = nn.ParameterDict({
            t.value: nn.Parameter(
                1e-3 * torch.randn(EDGES, len(space.ops(cell_type=t)))
            )
            for t in CellType
        })
        for t in CellType:
            self.register_buffer(
                f"active_{t.value}",
                torch.ones(len(space.ops(cell_type=t)), dtype=torch.bool),
            )
        self.active_index = {
            t: list(range(len(space.ops(cell_type=t)))) for t in CellType
        }
        self.recompute = False

    @contextmanager
    def recomputing(self) -> Generator[None]:
        self.recompute = True
        try:
            yield
        finally:
            self.recompute = False

    def active(self, cell_type: CellType) -> Tensor:
        return self.get_buffer(f"active_{cell_type.value}")

    def probabilities(self, cell_type: CellType) -> Tensor:
        logits = self.alphas[cell_type.value].masked_fill(
            ~self.active(cell_type), -torch.inf
        )
        return logits.softmax(dim=-1)

    def arch_parameters(self) -> list[nn.Parameter]:
        return list(self.alphas.values())

    def weight_parameters(self) -> list[nn.Parameter]:
        arch = {id(p) for p in self.arch_parameters()}
        return [p for p in self.parameters() if id(p) not in arch]

    def type_means(self) -> dict[str, dict[str, float]]:
        return {
            t.value: {
                self.space.ops(cell_type=t)[k]: float(p)
                for k, p in enumerate(
                    self.probabilities(t).detach().mean(dim=0).tolist()
                )
                if k in self.active_index[t]
            }
            for t in CellType
        }

    def type_scores(self, *, score: PruneScore) -> dict[str, dict[str, float]]:
        if score is PruneScore.TYPE_MEAN:
            return self.type_means()
        return {
            t.value: {
                self.space.ops(cell_type=t)[k]: float(p)
                for k, p in enumerate(
                    self.probabilities(t).detach().amax(dim=0).tolist()
                )
                if k in self.active_index[t]
            }
            for t in CellType
        }

    def weak_types(
        self,
        *,
        tau: float,
        normalized: bool,
        weakest: bool,
        exempt: tuple[str, ...],
        score: PruneScore,
    ) -> dict[str, list[CellType]]:
        weak: dict[str, list[CellType]] = {}
        for t, means in self.type_scores(score=score).items():
            scale = len(means) if normalized else 1
            ranked = sorted(
                ((op, p) for op, p in means.items() if op not in exempt),
                key=lambda kv: kv[1],
            )
            for op, p in ranked[:1] if weakest else ranked:
                if scale * p < tau:
                    weak.setdefault(op, []).append(CellType(t))
        return weak

    def prune(
        self, *, op: str, types: list[CellType], floor: int
    ) -> list[CellType]:
        removed: list[CellType] = []
        for t in CellType:
            ops = self.space.ops(cell_type=t)
            mask = self.active(t)
            if (
                t in types
                and op in ops
                and bool(mask[ops.index(op)])
                and int(mask.sum()) > floor
            ):
                mask[ops.index(op)] = False
                removed.append(t)
            self.active_index[t] = mask.nonzero().flatten().tolist()
        return removed

    def active_ops(self) -> dict[str, list[str]]:
        return {
            t.value: [
                self.space.ops(cell_type=t)[k] for k in self.active_index[t]
            ]
            for t in CellType
        }

    @override
    def forward(self, x: Tensor) -> Tensor:
        weights = {t: self.probabilities(t) for t in CellType}
        s0 = s1 = self.stem(self.normalize(x))
        for cell_type, cell in zip(self.layout, self.cells, strict=True):
            args = (s0, s1, weights[cell_type], self.active_index[cell_type])
            s0, s1 = (
                s1,
                checkpoint(cell, *args, use_reentrant=False)
                if self.recompute
                else cell(*args),
            )
        return self.head(s1)
