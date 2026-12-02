import json
from pathlib import Path
from typing import override

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn

from gear_nas.ops import OPS, FactorizedReduce, ReLUConvBN
from gear_nas.space import STEPS, CellType, cell_layout
from gear_nas.supernet import Normalize, Supernet


class Edge(BaseModel):
    model_config = ConfigDict(frozen=True)

    op: str
    source: int


class Genotype(BaseModel):
    model_config = ConfigDict(frozen=True)

    cells: dict[CellType, list[Edge]]

    @classmethod
    def load(cls, path: Path) -> "Genotype":
        raw = json.loads(path.read_text())
        return cls.model_validate(raw.get("genotype", raw))

    @classmethod
    def derive(
        cls, supernet: Supernet, max_skip: int | None = None
    ) -> "Genotype":
        return cls.from_probabilities(
            ops={t: supernet.space.ops(cell_type=t) for t in CellType},
            probabilities={
                t: supernet.probabilities(t).detach().cpu() for t in CellType
            },
            max_skip=max_skip,
        )

    @classmethod
    def from_probabilities(
        cls,
        *,
        ops: dict[CellType, tuple[str, ...]],
        probabilities: dict[CellType, Tensor],
        max_skip: int | None,
    ) -> "Genotype":
        return cls(
            cells={
                t: cls._cell(
                    ops=ops[t], probs=probabilities[t], max_skip=max_skip
                )
                for t in CellType
            }
        )

    @staticmethod
    def _select(
        *, ops: tuple[str, ...], probs: Tensor
    ) -> list[tuple[int, Edge]]:
        chosen: list[tuple[int, Edge]] = []
        offset = 0
        for node in range(STEPS):
            block = probs[offset : offset + 2 + node]
            strength, best = block.max(dim=1)
            for source in (
                strength.argsort(descending=True)[:2].sort().values.tolist()
            ):
                chosen.append((
                    offset + source,
                    Edge(op=ops[int(best[source])], source=source),
                ))
            offset += 2 + node
        return chosen

    @classmethod
    def _cell(
        cls, *, ops: tuple[str, ...], probs: Tensor, max_skip: int | None
    ) -> list[Edge]:
        probs = probs.clone()
        chosen = cls._select(ops=ops, probs=probs)
        if max_skip is not None and "skip_connect" in ops:
            skip = ops.index("skip_connect")
            while (
                sum(edge.op == "skip_connect" for _, edge in chosen) > max_skip
            ):
                row = min(
                    (row for row, edge in chosen if edge.op == "skip_connect"),
                    key=lambda r: float(probs[r, skip]),
                )
                probs[row, skip] = 0.0
                chosen = cls._select(ops=ops, probs=probs)
        return [edge for _, edge in chosen]


class EvalCell(nn.Module):
    def __init__(
        self,
        *,
        edges: list[Edge],
        c_pp: int,
        c_p: int,
        c: int,
        reduction: bool,
        reduction_prev: bool,
    ) -> None:
        super().__init__()
        self.pre0 = (
            FactorizedReduce(c_in=c_pp, c_out=c, affine=True)
            if reduction_prev
            else ReLUConvBN(
                c_in=c_pp, c_out=c, kernel=1, stride=1, padding=0, affine=True
            )
        )
        self.pre1 = ReLUConvBN(
            c_in=c_p, c_out=c, kernel=1, stride=1, padding=0, affine=True
        )
        self.sources = [e.source for e in edges]
        self.ops = nn.ModuleList(
            OPS[e.op](c, 2 if reduction and e.source < 2 else 1, True)
            for e in edges
        )

    @override
    def forward(self, s0: Tensor, s1: Tensor) -> Tensor:
        states = [self.pre0(s0), self.pre1(s1)]
        for node in range(STEPS):
            a, b = 2 * node, 2 * node + 1
            states.append(
                self.ops[a](states[self.sources[a]])
                + self.ops[b](states[self.sources[b]])
            )
        return torch.cat(states[-STEPS:], dim=1)


class EvalNetwork(nn.Module):
    def __init__(
        self,
        *,
        genotype: Genotype,
        classes: int,
        channels: int,
        cells: int,
        mean: tuple[float, ...],
        std: tuple[float, ...],
    ) -> None:
        super().__init__()
        self.normalize = Normalize(mean=mean, std=std)
        c_curr = 3 * channels
        self.stem = nn.Sequential(
            nn.Conv2d(3, c_curr, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_curr),
        )
        c_pp, c_p, c = c_curr, c_curr, channels
        reduction_prev = False
        self.cells = nn.ModuleList()
        for cell_type in cell_layout(cells=cells):
            reduction = cell_type is CellType.REDUCTION
            if reduction:
                c *= 2
            self.cells.append(
                EvalCell(
                    edges=genotype.cells[cell_type],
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

    @override
    def forward(self, x: Tensor) -> Tensor:
        s0 = s1 = self.stem(self.normalize(x))
        for cell in self.cells:
            s0, s1 = s1, cell(s0, s1)
        return self.head(s1)
