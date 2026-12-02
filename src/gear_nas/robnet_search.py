import math
import random
from pathlib import Path
from typing import override

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gear_nas.attack import PGD
from gear_nas.data import DatasetName, load
from gear_nas.ops import FactorizedReduce, ReLUConvBN, SepConv
from gear_nas.search_cost import (
    SearchCostMethod,
    Setting,
    Stage,
    StepLog,
    WorkloadSearchCost,
    parameter_mb,
)

STATES = ("00", "01", "10", "11")
EPS = 8 / 255
NODES = 4
EDGES = sum(2 + node for node in range(NODES))
FSP_CELLS = 10
CHANNELS = 36
LAYERS = 20
BATCH_SIZE = 48
TRAIN_IMAGES = 50_000

SETTINGS = (
    Setting(
        name="search space",
        value=(
            "cell-free, 20 cells, 14 edges per cell, each edge in {zero, "
            "3x3 separable convolution, identity, separable convolution "
            "with identity}"
        ),
        source=(
            "paper p3-4, p6 (Sec. 3.5); RobNet_free_cifar10 configuration "
            "of the official repository"
        ),
    ),
    Setting(
        name="supernet width",
        value="C = 36, stem multiplier 3, 4 nodes per cell, multiplier 4",
        source=(
            "official repository configuration; the paper does not give the "
            "supernet width"
        ),
    ),
    Setting(
        name="path sampling",
        value=(
            "each edge state is drawn uniformly from the four states, "
            "independently across edges and cells"
        ),
        source=(
            "assumption; Algorithm 1 of the paper (p12) only states that "
            "elements of alpha are set to zero at random"
        ),
    ),
    Setting(
        name="adversarial training in the supernet",
        value="PGD-7, eps 8/255, step size 2/255, random start",
        source=(
            "paper p4 ('7-step PGD ... 0.01 step size'), p6 ('7 attack "
            "iterations and a step size of 2/255')"
        ),
    ),
    Setting(
        name="weight update",
        value=(
            "one SGD step per batch on the adversarial batch, momentum 0.9, "
            "weight decay 1e-4, learning rate 1.2 x 48 / 1536"
        ),
        source=(
            "Algorithm 1 of the paper (p12); official configuration and the "
            "linear scaling rule of the repository README"
        ),
    ),
    Setting(
        name="batch size",
        value="48 per GPU (official total batch 1536)",
        source="official repository configuration",
    ),
    Setting(
        name="supernet epochs",
        value=(
            "300 on the 50k CIFAR-10 training images, "
            "1042 iterations per epoch"
        ),
        source="RobNets author statement",
    ),
    Setting(
        name="candidates for FSP filtering",
        value=(
            "300 architectures; FSP distance averaged over the last 10 cells, "
            "threshold 0.006"
        ),
        source="paper p12 (App. E)",
    ),
    Setting(
        name="FSP data",
        value=(
            "clean and PGD-7 adversarial batch; the number of images is not "
            "stated"
        ),
        source="assumption; not part of the reported search time",
    ),
    Setting(
        name="fine-tuning",
        value=(
            "68 surviving architectures x 3 epochs of PGD-7 adversarial "
            "training"
        ),
        source="paper p12 (App. E), p4 ('finetune each of them for 3 epochs')",
    ),
    Setting(
        name="final selection",
        value=(
            "adversarial accuracy of the 68 fine-tuned networks under PGD-20; "
            "the number of validation images is not stated"
        ),
        source=(
            "assumption; PGD-20 and eps 8/255 with step size 2/255 from the "
            "attack settings of the official repository; not part of the "
            "reported search time"
        ),
    ),
)


class SuperEdge(nn.Module):
    def __init__(self, *, c: int, stride: int) -> None:
        super().__init__()
        self.conv = SepConv(c=c, kernel=3, stride=stride, affine=False)
        self.skip = (
            nn.Identity()
            if stride == 1
            else FactorizedReduce(c_in=c, c_out=c, affine=False)
        )

    @override
    def forward(self, x: Tensor, state: str) -> list[Tensor]:
        skip, conv = state[0] == "1", state[1] == "1"
        return [self.conv(x)] * conv + [self.skip(x)] * skip


class SuperCell(nn.Module):
    def __init__(
        self,
        *,
        c_pp: int,
        c_p: int,
        c: int,
        reduction: bool,
        reduction_prev: bool,
    ) -> None:
        super().__init__()
        self.stride = 2 if reduction else 1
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
            SuperEdge(c=c, stride=self.stride if j < 2 else 1)
            for i in range(NODES)
            for j in range(2 + i)
        )

    @override
    def forward(self, s0: Tensor, s1: Tensor, code: tuple[str, ...]) -> Tensor:
        states = [self.pre0(s0), self.pre1(s1)]
        offset = 0
        for _ in range(NODES):
            outs = [
                out
                for j, h in enumerate(states)
                for out in self.edges[offset + j](h, code[offset + j])
            ]
            offset += len(states)
            node = (
                sum(outs[1:], outs[0])
                if outs
                else torch.zeros_like(
                    states[1][:, :, :: self.stride, :: self.stride]
                )
            )
            states.append(node)
        return torch.cat(states[-NODES:], dim=1)


class RobNetSupernet(nn.Module):
    def __init__(self, *, c: int, layers: int, classes: int) -> None:
        super().__init__()
        c_curr = 3 * c
        self.stem = nn.Sequential(
            nn.Conv2d(3, c_curr, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_curr),
        )
        c_pp, c_p, c_curr = c_curr, c_curr, c
        reduction_prev = False
        cells = []
        for i in range(layers):
            reduction = i in {layers // 3, 2 * layers // 3}
            if reduction:
                c_curr *= 2
            cells.append(
                SuperCell(
                    c_pp=c_pp,
                    c_p=c_p,
                    c=c_curr,
                    reduction=reduction,
                    reduction_prev=reduction_prev,
                )
            )
            reduction_prev = reduction
            c_pp, c_p = c_p, NODES * c_curr
        self.cells = nn.ModuleList(cells)
        self.classifier = nn.Linear(c_p, classes)

    def features(
        self, x: Tensor, codes: list[tuple[str, ...]]
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor]]]:
        s0 = s1 = self.stem(x)
        flows = []
        for index, (cell, code) in enumerate(
            zip(self.cells, codes, strict=True)
        ):
            out = cell(s0, s1, code)
            if index >= len(self.cells) - FSP_CELLS:
                flows.append((s1, out))
            s0, s1 = s1, out
        return (
            self.classifier(F.adaptive_avg_pool2d(s1, 1).flatten(1)),
            flows,
        )

    @override
    def forward(self, x: Tensor, codes: list[tuple[str, ...]]) -> Tensor:
        s0 = s1 = self.stem(x)
        for cell, code in zip(self.cells, codes, strict=True):
            s0, s1 = s1, cell(s0, s1, code)
        return self.classifier(F.adaptive_avg_pool2d(s1, 1).flatten(1))


def fsp(f_in: Tensor, f_out: Tensor) -> Tensor:
    height, width = f_out.shape[-2:]
    f_in = F.adaptive_avg_pool2d(f_in, (height, width))
    return torch.einsum("bihw,bjhw->bij", f_in, f_out) / (height * width)


class RobNetSearchCost(WorkloadSearchCost):
    def __init__(
        self, *, data_root: Path, device: torch.device, seed: int
    ) -> None:
        super().__init__(device=device)
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.data = load(
            root=data_root, name=DatasetName.CIFAR10, train=True
        ).to(device)
        self.model = RobNetSupernet(c=CHANNELS, layers=LAYERS, classes=10).to(
            device
        )
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=1.2 * BATCH_SIZE / 1536,
            momentum=0.9,
            weight_decay=1e-4,
        )
        self.train_attack = PGD(steps=7, step_ratio=0.25)
        self.select_attack = PGD(steps=20, step_ratio=0.25)
        self.finetuned = self.codes()

    @property
    @override
    def method(self) -> SearchCostMethod:
        return SearchCostMethod.ROBNET

    @property
    @override
    def settings(self) -> tuple[Setting, ...]:
        return SETTINGS

    def params_mb(self) -> float:
        return parameter_mb(self.model)

    def stages(self) -> tuple[Stage, ...]:
        per_epoch = math.ceil(TRAIN_IMAGES / BATCH_SIZE)
        return (
            ("supernet", 300 * per_epoch, True, self.supernet_step),
            ("fsp", 0, False, self.filter_step),
            ("finetune", 68 * 3 * per_epoch, True, self.finetune_step),
            ("selection", 0, False, self.select_step),
        )

    def supernet_step(self, steps: StepLog) -> None:
        self.train_step(codes=self.codes(), steps=steps)

    def finetune_step(self, steps: StepLog) -> None:
        self.train_step(codes=self.finetuned, steps=steps)

    def codes(self) -> list[tuple[str, ...]]:
        return [
            tuple(self.rng.choice(STATES) for _ in range(EDGES))
            for _ in range(LAYERS)
        ]

    def batch(self) -> tuple[Tensor, Tensor]:
        return self.data.sample(
            size=BATCH_SIZE, augment=True, generator=self.generator
        )

    def train_step(
        self, *, codes: list[tuple[str, ...]], steps: StepLog
    ) -> None:
        self.model.train()
        x, y = self.batch()
        delta = self.train_attack.perturb(
            model=lambda z: self.model(z, codes), x=x, y=y, eps=EPS
        )
        logits = self.model(x + delta, codes)
        loss = F.cross_entropy(logits, y)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        steps.step(
            loss=loss.item(),
            accuracy=(logits.argmax(1) == y).float().mean().item() * 100,
        )

    def filter_step(self, steps: StepLog) -> None:
        self.model.eval()
        codes = self.codes()
        x, y = self.batch()
        delta = self.train_attack.perturb(
            model=lambda z: self.model(z, codes), x=x, y=y, eps=EPS
        )
        with torch.no_grad():
            _, clean = self.model.features(x, codes)
            _, adversarial = self.model.features(x + delta, codes)
            distance = torch.stack([
                (fsp(*c) - fsp(*a)).pow(2).sum((1, 2)).mean()
                for c, a in zip(clean, adversarial, strict=True)
            ]).mean()
        steps.step(loss=distance.item(), accuracy=0.0)

    def select_step(self, steps: StepLog) -> None:
        self.model.eval()
        x, y = self.batch()
        delta = self.select_attack.perturb(
            model=lambda z: self.model(z, self.finetuned), x=x, y=y, eps=EPS
        )
        with torch.no_grad():
            accuracy = (
                self.model(x + delta, self.finetuned).argmax(1) == y
            ).float().mean().item() * 100
        steps.step(loss=0.0, accuracy=accuracy)
