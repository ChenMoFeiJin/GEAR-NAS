import time
from enum import StrEnum
from pathlib import Path

import torch
from pydantic import BaseModel
from torch import Tensor, nn

from gear_nas.attack import PGD
from gear_nas.backbones import Backbone
from gear_nas.bandits import BanditsTD
from gear_nas.data import MEAN_STD, DatasetName, load
from gear_nas.network import EvalNetwork, Genotype
from gear_nas.train import Classifier


class Weights(StrEnum):
    LAST = "last"
    BEST = "best"


class AttackSuite(StrEnum):
    STANDARD = "standard"
    SQUARE = "square"
    BANDIT = "bandit"
    PGD100 = "pgd100"


class AutoAttackRecord(BaseModel):
    checkpoint: str
    weights: Weights
    suite: AttackSuite
    eps: float
    examples: int
    natural: float
    robust: float
    seconds: float


class AutoAttackEvaluator:
    def __init__(
        self,
        *,
        genotype: Genotype | Backbone,
        dataset: DatasetName,
        channels: int,
        cells: int,
        device: torch.device,
    ) -> None:
        mean, std = MEAN_STD[dataset.value]
        self.dataset = dataset
        self.device = device
        self.model: nn.Module = (
            genotype.build(classes=dataset.classes, mean=mean, std=std)
            if isinstance(genotype, Backbone)
            else EvalNetwork(
                genotype=genotype,
                classes=dataset.classes,
                channels=channels,
                cells=cells,
                mean=mean,
                std=std,
            )
        ).to(device)

    def load(self, *, checkpoint: Path, weights: Weights) -> None:
        state = torch.load(checkpoint, map_location=self.device)
        key = "model" if weights is Weights.LAST else "best_state"
        self.model.load_state_dict(state[key])
        self.model.eval()

    def autoattack(
        self,
        *,
        x: Tensor,
        y: Tensor,
        suite: AttackSuite,
        eps: float,
        batch_size: int,
        log: Path,
    ) -> Tensor:
        from autoattack import AutoAttack

        attack = (
            AutoAttack(
                self.model,
                norm="Linf",
                eps=eps,
                version="standard",
                log_path=str(log),
            )
            if suite is AttackSuite.STANDARD
            else AutoAttack(
                self.model,
                norm="Linf",
                eps=eps,
                version="custom",
                attacks_to_run=["square"],
                log_path=str(log),
            )
        )
        attack.seed = 0
        if suite is AttackSuite.SQUARE:
            attack.square.n_queries = 5000
        return attack.run_standard_evaluation(x, y, bs=batch_size)

    def bandit(
        self, *, x: Tensor, y: Tensor, eps: float, batch_size: int
    ) -> Tensor:
        torch.manual_seed(0)
        attack = BanditsTD()
        return torch.cat([
            attack.perturb(
                model=self.model, x=xb, y=yb, eps=eps, max_queries=10000
            )[0]
            for xb, yb in zip(
                x.split(batch_size), y.split(batch_size), strict=True
            )
        ])

    def pgd(
        self, *, x: Tensor, y: Tensor, eps: float, batch_size: int
    ) -> Tensor:
        torch.manual_seed(0)
        attack = PGD(steps=100, step_ratio=0.02, restarts=10)
        return torch.cat([
            xb + attack.perturb(model=self.model, x=xb, y=yb, eps=eps)
            for xb, yb in zip(
                x.split(batch_size), y.split(batch_size), strict=True
            )
        ])

    @torch.no_grad()
    def accuracy(self, *, x: Tensor, y: Tensor, batch_size: int) -> float:
        correct = sum(
            int((self.model(xb).argmax(1) == yb).sum())
            for xb, yb in zip(
                x.split(batch_size), y.split(batch_size), strict=True
            )
        )
        return 100 * correct / y.shape[0]

    def run(
        self,
        *,
        checkpoint: Path,
        weights: Weights,
        suite: AttackSuite,
        eps: float,
        examples: int,
        batch_size: int,
        log: Path,
        reestimate: bool = False,
    ) -> AutoAttackRecord:
        self.load(checkpoint=checkpoint, weights=weights)
        if reestimate:
            train = load(root=Path("data"), name=self.dataset, train=True)
            Classifier(
                model=self.model, device=self.device, amp=False
            ).reestimate_statistics(
                data=train,
                attack=PGD(steps=7, step_ratio=0.25),
                eps=8 / 255,
                batch_size=128,
            )
        test = load(root=Path("data"), name=self.dataset, train=False)
        x = test.images[:examples].float().div(255).to(self.device)
        y = test.labels[:examples].to(self.device)
        began = time.perf_counter()
        natural = self.accuracy(x=x, y=y, batch_size=batch_size)
        match suite:
            case AttackSuite.BANDIT:
                adversarial = self.bandit(
                    x=x, y=y, eps=eps, batch_size=batch_size
                )
            case AttackSuite.PGD100:
                adversarial = self.pgd(
                    x=x, y=y, eps=eps, batch_size=batch_size
                )
            case AttackSuite.STANDARD | AttackSuite.SQUARE:
                adversarial = self.autoattack(
                    x=x,
                    y=y,
                    suite=suite,
                    eps=eps,
                    batch_size=batch_size,
                    log=log,
                )
        robust = self.accuracy(x=adversarial, y=y, batch_size=batch_size)
        return AutoAttackRecord(
            checkpoint=str(checkpoint),
            weights=weights,
            suite=suite,
            eps=eps,
            examples=examples,
            natural=natural,
            robust=robust,
            seconds=time.perf_counter() - began,
        )
