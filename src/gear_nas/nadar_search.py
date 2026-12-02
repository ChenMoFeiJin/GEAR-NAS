import math
from collections.abc import Callable
from pathlib import Path
from typing import override

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gear_nas.data import DatasetName, ImageSet, load, search_split
from gear_nas.nadar import WideResNet
from gear_nas.nadar_settings import SETTINGS
from gear_nas.ops import OPS, FactorizedReduce, ReLUConvBN
from gear_nas.search_cost import (
    SearchCostMethod,
    Setting,
    Stage,
    StepLog,
    WorkloadSearchCost,
    parameter_mb,
)

PRIMITIVES = (
    "none",
    "max_pool_3x3",
    "avg_pool_3x3",
    "skip_connect",
    "sep_conv_3x3",
    "sep_conv_5x5",
    "dil_conv_3x3",
    "dil_conv_5x5",
)
NODES = 4
EDGES = sum(2 + node for node in range(NODES))
EPS = 8 / 255
RHO = 1.0
TAU = 1.0
REPLAYS = 8
CELLS = 3
PARTIAL = 4
EPOCHS = 15
BATCH_SIZE = 256
MICRO_BATCH = 128
TRAIN_IMAGES = 25_000


def channel_shuffle(x: Tensor, groups: int) -> Tensor:
    b, c, h, w = x.shape
    return (
        x
        .view(b, groups, c // groups, h, w)
        .transpose(1, 2)
        .reshape(b, c, h, w)
    )


def conv_macs(module: nn.Module, x: Tensor) -> float:
    total = 0.0

    def hook(conv: nn.Module, _: tuple[Tensor, ...], out: Tensor) -> None:
        nonlocal total
        assert isinstance(conv, nn.Conv2d)
        k = conv.kernel_size[0] * conv.kernel_size[1]
        total += out.numel() * conv.in_channels // conv.groups * k

    handles = [
        m.register_forward_hook(hook)
        for m in module.modules()
        if isinstance(m, nn.Conv2d)
    ]
    with torch.no_grad():
        module(x)
    for handle in handles:
        handle.remove()
    return total


class PartialMixedOp(nn.Module):
    def __init__(self, *, c: int, stride: int, k: int, size: int) -> None:
        super().__init__()
        self.k = k
        self.stride = stride
        self.ops = nn.ModuleList(
            OPS[p](c // k, stride, False) for p in PRIMITIVES[1:]
        )
        self.pool = nn.MaxPool2d(2, 2)
        probe = torch.zeros(1, c // k, size, size)
        self.macs = torch.tensor(
            [0.0] + [conv_macs(op, probe) for op in self.ops]
        )

    @override
    def forward(self, x: Tensor, weights: Tensor) -> Tensor:
        part = x.shape[1] // self.k
        head, tail = x[:, :part], x[:, part:]
        mixed = sum(
            w * op(head) for w, op in zip(weights[1:], self.ops, strict=True)
        )
        tail = self.pool(tail) if self.stride == 2 else tail
        return channel_shuffle(torch.cat([mixed, tail], dim=1), self.k)


class SearchCell(nn.Module):
    table: Tensor

    def __init__(
        self,
        *,
        c_pp: int,
        c_p: int,
        c: int,
        reduction: bool,
        reduction_prev: bool,
        k: int,
        size: int,
    ) -> None:
        super().__init__()
        self.reduction = reduction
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
        edges = [
            PartialMixedOp(
                c=c, stride=2 if reduction and j < 2 else 1, k=k, size=size
            )
            for i in range(NODES)
            for j in range(2 + i)
        ]
        self.edges = nn.ModuleList(edges)
        self.register_buffer(
            "table", torch.stack([edge.macs for edge in edges])
        )

    def flops(self, alpha: Tensor, beta: Tensor) -> Tensor:
        return (beta * (alpha * self.table).sum(1)).sum()

    @override
    def forward(
        self, s0: Tensor, s1: Tensor, alpha: Tensor, beta: Tensor
    ) -> Tensor:
        states = [self.pre0(s0), self.pre1(s1)]
        offset = 0
        for _ in range(NODES):
            states.append(
                sum(
                    beta[offset + j]
                    * self.edges[offset + j](h, alpha[offset + j])
                    for j, h in enumerate(states)
                )
            )
            offset += len(states) - 1
        return torch.cat(states[-NODES:], dim=1)


class HybridSearch(nn.Module):
    def __init__(self, *, classes: int, cells: int, k: int) -> None:
        super().__init__()
        self.backbone = WideResNet(classes=classes)
        self.backbone.requires_grad_(False)
        channels = (self.backbone.stem_channels, *self.backbone.widths)
        downsample = (False, *(s > 1 for s in self.backbone.strides))
        blocks: list[list[SearchCell]] = []
        size = 32
        for level in range(len(self.backbone.widths)):
            reduction = downsample[level + 1]
            c_pp, c_p = channels[max(level - 1, 0)], channels[level]
            c = channels[level + 1] // NODES
            layers: list[SearchCell] = []
            for i in range(cells):
                layers.append(
                    SearchCell(
                        c_pp=c_pp,
                        c_p=c_p,
                        c=c,
                        reduction=reduction and i == 0,
                        reduction_prev=(downsample[level] and i == 0)
                        or (reduction and i == 1),
                        k=k,
                        size=size,
                    )
                )
                size //= 2 if reduction and i == 0 else 1
                c_pp, c_p = c_p, NODES * c
            blocks.append(layers)
        self.cells = nn.ModuleList(cell for block in blocks for cell in block)
        self.blocks = blocks
        self.alpha = nn.ParameterDict({
            t: nn.Parameter(1e-3 * torch.randn(EDGES, len(PRIMITIVES)))
            for t in ("normal", "reduce")
        })
        self.beta = nn.ParameterDict({
            t: nn.Parameter(1e-3 * torch.randn(EDGES))
            for t in ("normal", "reduce")
        })

    def arch_parameters(self) -> list[nn.Parameter]:
        return [*self.alpha.values(), *self.beta.values()]

    def weight_parameters(self) -> list[nn.Parameter]:
        return list(self.cells.parameters())

    def weights(self) -> dict[str, tuple[Tensor, Tensor]]:
        out = {}
        for t in ("normal", "reduce"):
            beta = torch.cat([
                self.beta[t][s : s + 2 + i].softmax(-1)
                for i, s in enumerate((0, 2, 5, 9))
            ])
            out[t] = (self.alpha[t].softmax(-1), beta)
        return out

    def expected_flops(self) -> Tensor:
        w = self.weights()
        return torch.stack([
            cell.flops(*w["reduce" if cell.reduction else "normal"])
            for block in self.blocks
            for cell in block
        ]).sum()

    def backbone_only(self, x: Tensor) -> Tensor:
        z = self.backbone.stem(x)
        for group in self.backbone.groups:
            z = group(z)
        return self.backbone.head(z)

    @override
    def forward(self, x: Tensor) -> Tensor:
        w = self.weights()
        z_pp = z_p = self.backbone.stem(x)
        for group, block in zip(
            self.backbone.groups, self.blocks, strict=True
        ):
            s0, s1 = z_pp, z_p
            for cell in block:
                s0, s1 = (
                    s1,
                    cell(s0, s1, *w["reduce" if cell.reduction else "normal"]),
                )
            z_pp, z_p = z_p, group(z_p) + s1
        return self.backbone.head(z_p)


class FreeStream:
    def __init__(
        self, *, data: ImageSet, batch_size: int, generator: torch.Generator
    ) -> None:
        self.data = data
        self.batch_size = batch_size
        self.generator = generator
        self.delta = torch.zeros(0)

    def draw(self) -> tuple[Tensor, Tensor]:
        return self.data.sample(
            size=self.batch_size, augment=True, generator=self.generator
        )

    def perturbation(self, x: Tensor) -> Tensor:
        if self.delta.shape != x.shape:
            self.delta = torch.zeros_like(x)
        return self.delta

    def update(self, grad: Tensor) -> None:
        self.delta = (self.delta + EPS * grad.sign()).clamp(-EPS, EPS)


class NadarSearchCost(WorkloadSearchCost):
    def __init__(
        self,
        *,
        data_root: Path,
        device: torch.device,
        seed: int,
        batch_size: int = BATCH_SIZE,
        micro_batch: int = MICRO_BATCH,
    ) -> None:
        super().__init__(device=device)
        torch.manual_seed(seed)
        self.micro = micro_batch
        generator = torch.Generator(device=device).manual_seed(seed)
        full = load(root=data_root, name=DatasetName.CIFAR10, train=True)
        weights, architecture = search_split(
            data=full, fraction=1.0, seed=seed
        )
        self.train = FreeStream(
            data=weights.to(device), batch_size=batch_size, generator=generator
        )
        self.valid = FreeStream(
            data=architecture.to(device),
            batch_size=batch_size,
            generator=generator,
        )
        self.model = HybridSearch(classes=10, cells=CELLS, k=PARTIAL).to(
            device
        )
        self.model.backbone.eval()
        self.weights = torch.optim.SGD(
            self.model.weight_parameters(),
            lr=0.1,
            momentum=0.9,
            weight_decay=3e-4,
        )
        self.architecture = torch.optim.Adam(
            self.model.arch_parameters(),
            lr=6e-4,
            betas=(0.5, 0.999),
            weight_decay=1e-3,
        )
        with torch.no_grad():
            self.gamma = (
                1 / math.log(self.model.expected_flops().item()) ** TAU
            )
        self.lambdas = {"train": 0.0, "valid": 0.0}
        self.drawn = self.train.draw()

    @property
    @override
    def method(self) -> SearchCostMethod:
        return SearchCostMethod.NADAR

    @property
    @override
    def settings(self) -> tuple[Setting, ...]:
        return SETTINGS

    def params_mb(self) -> float:
        return parameter_mb(self.model) - parameter_mb(self.model.backbone)

    def stages(self) -> tuple[Stage, ...]:
        batches = math.ceil(TRAIN_IMAGES / BATCH_SIZE)
        return (("search", EPOCHS * REPLAYS * batches, True, self.replay),)

    def replay(self, steps: StepLog) -> None:
        step = len(steps.points)
        if step % REPLAYS == 0 and step > 0:
            self.drawn = self.train.draw()
        x, y = self.drawn
        self.weights.zero_grad(set_to_none=True)
        loss, accuracy = self.constrained(
            stream=self.train,
            x=x,
            y=y,
            backbone=self.backbone_loss(x=x, y=y),
            scale=self.unit,
            key="train",
        )
        self.weights.step()
        x_valid, y_valid = self.valid.draw()
        self.architecture.zero_grad(set_to_none=True)
        self.constrained(
            stream=self.valid,
            x=x_valid,
            y=y_valid,
            backbone=self.backbone_loss(x=x_valid, y=y_valid),
            scale=self.flops_term,
            key="valid",
        )
        self.architecture.step()
        steps.step(loss=loss, accuracy=accuracy)

    def unit(self) -> Tensor:
        return torch.ones((), device=self.device)

    def flops_term(self) -> Tensor:
        return self.gamma * torch.log(self.model.expected_flops()) ** TAU

    def backbone_loss(self, *, x: Tensor, y: Tensor) -> Tensor:
        with torch.no_grad():
            return torch.cat([
                F.cross_entropy(
                    self.model.backbone_only(x[s : s + self.micro]),
                    y[s : s + self.micro],
                    reduction="none",
                )
                for s in range(0, x.shape[0], self.micro)
            ])

    def constrained(
        self,
        *,
        stream: FreeStream,
        x: Tensor,
        y: Tensor,
        backbone: Tensor,
        scale: Callable[[], Tensor],
        key: str,
    ) -> tuple[float, float]:
        delta = stream.perturbation(x)
        grads = []
        correct = 0
        adversarial_total = 0.0
        constraint_total = 0.0
        for s in range(0, x.shape[0], self.micro):
            xs, ys = x[s : s + self.micro], y[s : s + self.micro]
            ds = delta[s : s + self.micro].clone().requires_grad_(True)
            frac = xs.shape[0] / x.shape[0]
            logits = self.model((xs + ds).clamp(0, 1))
            adversarial = F.cross_entropy(logits, ys)
            (scale() * adversarial * frac).backward()
            grads.append(ds.grad)
            correct += (logits.argmax(1) == ys).sum().item()
            adversarial_total += adversarial.item() * frac
            constraint = (
                F.cross_entropy(self.model(xs), ys)
                - backbone[s : s + self.micro].mean()
            )
            (
                (
                    self.lambdas[key] * constraint
                    + RHO / 2 * F.relu(constraint) ** 2
                )
                * frac
            ).backward()
            constraint_total += constraint.item() * frac
        stream.update(torch.cat([grad for grad in grads if grad is not None]))
        self.lambdas[key] += RHO * constraint_total
        return adversarial_total, correct / x.shape[0] * 100
