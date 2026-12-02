from typing import override

from torch import Tensor, nn

from gear_nas.network import Edge, EvalCell
from gear_nas.space import STEPS

NADAR_A = (
    Edge(op="dil_conv_3x3", source=1),
    Edge(op="sep_conv_5x5", source=0),
    Edge(op="dil_conv_5x5", source=1),
    Edge(op="dil_conv_5x5", source=2),
    Edge(op="skip_connect", source=1),
    Edge(op="sep_conv_5x5", source=3),
    Edge(op="dil_conv_5x5", source=3),
    Edge(op="dil_conv_5x5", source=4),
)
NADAR_B = (
    Edge(op="dil_conv_5x5", source=0),
    Edge(op="sep_conv_3x3", source=1),
    Edge(op="sep_conv_3x3", source=0),
    Edge(op="dil_conv_3x3", source=2),
    Edge(op="dil_conv_3x3", source=0),
    Edge(op="sep_conv_5x5", source=3),
    Edge(op="sep_conv_5x5", source=3),
    Edge(op="sep_conv_5x5", source=4),
)


class WideBlock(nn.Module):
    def __init__(self, *, c_in: int, c_out: int, stride: int) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(c_in)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.shortcut = (
            None
            if c_in == c_out and stride == 1
            else nn.Conv2d(c_in, c_out, 1, stride, 0, bias=False)
        )

    @override
    def forward(self, x: Tensor) -> Tensor:
        act = self.relu1(self.bn1(x))
        out = self.conv2(self.relu2(self.bn2(self.conv1(act))))
        return out + (x if self.shortcut is None else self.shortcut(act))


class WideGroup(nn.Sequential):
    def __init__(
        self, *, blocks: int, c_in: int, c_out: int, stride: int
    ) -> None:
        super().__init__(
            *(
                WideBlock(
                    c_in=c_in if i == 0 else c_out,
                    c_out=c_out,
                    stride=stride if i == 0 else 1,
                )
                for i in range(blocks)
            )
        )


class WideResNet(nn.Module):
    def __init__(
        self, *, classes: int, depth: int = 34, widen: int = 10
    ) -> None:
        super().__init__()
        blocks = (depth - 4) // 6
        self.stem_channels = 16
        self.widths = (16 * widen, 32 * widen, 64 * widen)
        self.strides = (1, 2, 2)
        self.stem = nn.Conv2d(3, self.stem_channels, 3, 1, 1, bias=False)
        c_ins = (self.stem_channels, *self.widths[:-1])
        self.groups = nn.ModuleList(
            WideGroup(blocks=blocks, c_in=c_in, c_out=c_out, stride=stride)
            for c_in, c_out, stride in zip(
                c_ins, self.widths, self.strides, strict=True
            )
        )
        self.head = nn.Sequential(
            nn.BatchNorm2d(self.widths[-1]),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.widths[-1], classes),
        )
        for module in self.modules():
            match module:
                case nn.Conv2d():
                    nn.init.kaiming_normal_(
                        module.weight, mode="fan_out", nonlinearity="relu"
                    )
                case nn.Linear():
                    nn.init.zeros_(module.bias)
                case _:
                    pass

    @override
    def forward(self, x: Tensor) -> Tensor:
        z = self.stem(x)
        for group in self.groups:
            z = group(z)
        return self.head(z)


class DilationBlock(nn.Module):
    def __init__(
        self,
        *,
        edges: tuple[Edge, ...],
        cells: int,
        c_pp: int,
        c_p: int,
        width: int,
        reduction: bool,
        reduction_prev: bool,
    ) -> None:
        super().__init__()
        c = width // STEPS
        layers: list[EvalCell] = []
        for i in range(cells):
            layers.append(
                EvalCell(
                    edges=list(edges),
                    c_pp=c_pp,
                    c_p=c_p,
                    c=c,
                    reduction=reduction and i == 0,
                    reduction_prev=(reduction_prev and i == 0)
                    or (reduction and i == 1),
                )
            )
            c_pp, c_p = c_p, STEPS * c
        self.cells = nn.ModuleList(layers)

    @override
    def forward(self, z_pp: Tensor, z_p: Tensor) -> Tensor:
        s0, s1 = z_pp, z_p
        for cell in self.cells:
            s0, s1 = s1, cell(s0, s1)
        return s1


class HybridNetwork(nn.Module):
    def __init__(
        self, *, edges: tuple[Edge, ...], classes: int, cells: int = 6
    ) -> None:
        super().__init__()
        self.backbone = WideResNet(classes=classes)
        channels = (self.backbone.stem_channels, *self.backbone.widths)
        downsample = (False, *(s > 1 for s in self.backbone.strides))
        self.dilations = nn.ModuleList(
            DilationBlock(
                edges=edges,
                cells=cells,
                c_pp=channels[max(level - 1, 0)],
                c_p=channels[level],
                width=channels[level + 1],
                reduction=downsample[level + 1],
                reduction_prev=downsample[level],
            )
            for level in range(len(self.backbone.widths))
        )

    @override
    def forward(self, x: Tensor) -> Tensor:
        z_pp = z_p = self.backbone.stem(x)
        for group, dilation in zip(
            self.backbone.groups, self.dilations, strict=True
        ):
            z_pp, z_p = z_p, group(z_p) + dilation(z_pp, z_p)
        return self.backbone.head(z_p)
