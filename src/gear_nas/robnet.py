import operator
from enum import StrEnum
from functools import reduce
from typing import override

import torch
from torch import Tensor, nn

from gear_nas.ops import FactorizedReduce, ReLUConvBN, SepConv

CELL_INPUTS = 2
ROBNET_FREE_CIFAR10 = (
    "11 10 11 11 10 11 01 01 10 11 11 00 11 01",
    "11 00 01 10 01 00 10 10 00 01 11 10 11 00",
    "11 11 11 01 01 11 01 00 10 00 10 10 00 11",
    "10 11 10 01 01 10 10 01 10 11 00 00 01 10",
    "11 11 01 00 10 10 10 01 10 01 00 10 01 11",
    "11 10 11 11 11 01 10 11 00 10 01 11 01 11",
    "11 11 11 10 10 01 11 10 01 10 10 10 01 10",
    "01 11 11 11 01 11 11 11 01 11 01 11 10 00",
    "11 11 11 11 11 01 01 11 10 01 00 10 01 11",
    "10 11 01 00 11 11 10 11 01 11 11 11 11 00",
    "11 10 11 00 00 00 11 00 01 10 00 01 10 11",
    "01 11 01 11 11 10 10 11 10 11 01 11 10 00",
    "11 11 10 10 01 00 10 11 11 01 10 10 00 01",
    "01 11 11 11 01 01 11 01 01 11 11 01 10 10",
    "01 11 11 11 11 01 00 01 10 10 11 10 10 11",
    "11 11 00 11 11 01 00 01 10 00 11 01 11 11",
    "11 11 01 11 11 10 11 10 10 10 10 10 11 11",
    "10 11 01 11 11 01 11 00 11 11 00 10 00 01",
    "11 10 11 11 11 11 11 10 11 00 11 01 11 11",
    "11 11 01 01 11 11 01 00 00 10 00 01 01 11",
)


class Zero(nn.Module):
    def __init__(self, *, stride: int) -> None:
        super().__init__()
        self.stride = stride

    @override
    def forward(self, x: Tensor) -> Tensor:
        return x[:, :, :: self.stride, :: self.stride].mul(0.0)


class ResSepConv(nn.Module):
    def __init__(self, *, c: int, stride: int) -> None:
        super().__init__()
        self.conv = SepConv(c=c, kernel=3, stride=stride, affine=False)
        self.res = (
            nn.Identity()
            if stride == 1
            else FactorizedReduce(c_in=c, c_out=c, affine=False)
        )

    @override
    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x) + self.res(x)


class RobNetOp(StrEnum):
    ZERO = "00"
    SEP_CONV = "01"
    IDENTITY = "10"
    RES_SEP_CONV = "11"

    def build(self, *, c: int, stride: int) -> nn.Module:
        match self:
            case RobNetOp.ZERO:
                return Zero(stride=stride)
            case RobNetOp.SEP_CONV:
                return SepConv(c=c, kernel=3, stride=stride, affine=False)
            case RobNetOp.IDENTITY:
                return (
                    nn.Identity()
                    if stride == 1
                    else FactorizedReduce(c_in=c, c_out=c, affine=False)
                )
            case RobNetOp.RES_SEP_CONV:
                return ResSepConv(c=c, stride=stride)


class RobNetCell(nn.Module):
    def __init__(
        self,
        *,
        code: str,
        steps: int,
        multiplier: int,
        c_prev_prev: int,
        c_prev: int,
        c: int,
        reduction: bool,
        reduction_prev: bool,
    ) -> None:
        super().__init__()
        self.steps = steps
        self.multiplier = multiplier
        self.preprocess0 = (
            FactorizedReduce(c_in=c_prev_prev, c_out=c, affine=False)
            if reduction_prev
            else ReLUConvBN(
                c_in=c_prev_prev,
                c_out=c,
                kernel=1,
                stride=1,
                padding=0,
                affine=False,
            )
        )
        self.preprocess1 = ReLUConvBN(
            c_in=c_prev, c_out=c, kernel=1, stride=1, padding=0, affine=False
        )
        ops = iter(RobNetOp(token) for token in code.split())
        self.ops = nn.ModuleList(
            next(ops).build(
                c=c, stride=2 if reduction and j < CELL_INPUTS else 1
            )
            for i in range(steps)
            for j in range(CELL_INPUTS + i)
        )

    @override
    def forward(self, s0: Tensor, s1: Tensor) -> Tensor:
        states = [self.preprocess0(s0), self.preprocess1(s1)]
        offset = 0
        for _ in range(self.steps):
            edges = [self.ops[offset + j](h) for j, h in enumerate(states)]
            offset += len(states)
            states.append(reduce(operator.add, edges))
        return torch.cat(states[-self.multiplier :], dim=1)


class RobNet(nn.Module):
    def __init__(
        self,
        *,
        codes: tuple[str, ...],
        classes: int,
        c: int = 36,
        steps: int = 4,
        multiplier: int = 4,
        stem_multiplier: int = 3,
    ) -> None:
        super().__init__()
        layers = len(codes)
        c_curr = stem_multiplier * c
        self.stem = nn.Sequential(
            nn.Conv2d(3, c_curr, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_curr),
        )
        c_prev_prev, c_prev, c_curr = c_curr, c_curr, c
        reduction_prev = False
        cells: list[RobNetCell] = []
        for i, code in enumerate(codes):
            reduction = i in {layers // 3, 2 * layers // 3}
            if reduction:
                c_curr *= 2
            cells.append(
                RobNetCell(
                    code=code,
                    steps=steps,
                    multiplier=multiplier,
                    c_prev_prev=c_prev_prev,
                    c_prev=c_prev,
                    c=c_curr,
                    reduction=reduction,
                    reduction_prev=reduction_prev,
                )
            )
            reduction_prev = reduction
            c_prev_prev, c_prev = c_prev, multiplier * c_curr
        self.cells = nn.ModuleList(cells)
        self.global_pooling = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(c_prev, classes)

    @override
    def forward(self, x: Tensor) -> Tensor:
        s0 = s1 = self.stem(x)
        for cell in self.cells:
            s0, s1 = s1, cell(s0, s1)
        return self.classifier(self.global_pooling(s1).flatten(1))
