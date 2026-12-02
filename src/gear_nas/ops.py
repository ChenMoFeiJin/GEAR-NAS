from collections.abc import Callable
from typing import override

import torch
from torch import Tensor, nn


class ReLUConvBN(nn.Sequential):
    def __init__(
        self,
        *,
        c_in: int,
        c_out: int,
        kernel: int,
        stride: int,
        padding: int,
        affine: bool,
    ) -> None:
        super().__init__(
            nn.ReLU(inplace=False),
            nn.Conv2d(c_in, c_out, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(c_out, affine=affine),
        )


class DilConv(nn.Sequential):
    def __init__(
        self, *, c: int, kernel: int, stride: int, dilation: int, affine: bool
    ) -> None:
        padding = dilation * (kernel - 1) // 2
        super().__init__(
            nn.ReLU(inplace=False),
            nn.Conv2d(
                c,
                c,
                kernel,
                stride,
                padding,
                dilation=dilation,
                groups=c,
                bias=False,
            ),
            nn.Conv2d(c, c, 1, bias=False),
            nn.BatchNorm2d(c, affine=affine),
        )


class SepConv(nn.Sequential):
    def __init__(
        self, *, c: int, kernel: int, stride: int, affine: bool
    ) -> None:
        super().__init__(
            DilConv(
                c=c, kernel=kernel, stride=stride, dilation=1, affine=affine
            ),
            DilConv(c=c, kernel=kernel, stride=1, dilation=1, affine=affine),
        )


class FactorizedReduce(nn.Module):
    def __init__(self, *, c_in: int, c_out: int, affine: bool) -> None:
        super().__init__()
        self.relu = nn.ReLU(inplace=False)
        self.left = nn.Conv2d(c_in, c_out // 2, 1, 2, bias=False)
        self.right = nn.Conv2d(c_in, c_out - c_out // 2, 1, 2, bias=False)
        self.bn = nn.BatchNorm2d(c_out, affine=affine)

    @override
    def forward(self, x: Tensor) -> Tensor:
        x = self.relu(x)
        return self.bn(
            torch.cat([self.left(x), self.right(x[:, :, 1:, 1:])], dim=1)
        )


class PoolBN(nn.Sequential):
    def __init__(self, *, pool: nn.Module, c: int, affine: bool) -> None:
        super().__init__(pool, nn.BatchNorm2d(c, affine=affine))


type OpFactory = Callable[[int, int, bool], nn.Module]

OPS: dict[str, OpFactory] = {
    "skip_connect": lambda c, s, a: (
        nn.Identity()
        if s == 1
        else FactorizedReduce(c_in=c, c_out=c, affine=a)
    ),
    "sep_conv_3x3": lambda c, s, a: SepConv(c=c, kernel=3, stride=s, affine=a),
    "sep_conv_5x5": lambda c, s, a: SepConv(c=c, kernel=5, stride=s, affine=a),
    "dil_conv_3x3": lambda c, s, a: DilConv(
        c=c, kernel=3, stride=s, dilation=2, affine=a
    ),
    "dil_conv_5x5": lambda c, s, a: DilConv(
        c=c, kernel=5, stride=s, dilation=2, affine=a
    ),
    "max_pool_3x3": lambda c, s, a: PoolBN(
        pool=nn.MaxPool2d(3, s, 1), c=c, affine=a
    ),
    "avg_pool_3x3": lambda c, s, a: PoolBN(
        pool=nn.AvgPool2d(3, s, 1, count_include_pad=False), c=c, affine=a
    ),
}
