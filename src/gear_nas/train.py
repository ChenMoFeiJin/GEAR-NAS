import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from pydantic import BaseModel
from torch import Tensor, nn
from torch.nn import functional as F

from gear_nas.attack import PGD, AttackLoss, fgsm
from gear_nas.backbones import Backbone
from gear_nas.config import EvalConfig, TrainConfig
from gear_nas.data import MEAN_STD, ImageSet, load
from gear_nas.network import EvalNetwork, Genotype
from gear_nas.timing import PhaseTimer, peak_memory_gb


class TrainRecord(BaseModel):
    config: TrainConfig
    genotype: Genotype | Backbone
    parameters_m: float
    iterations: int
    iterations_per_epoch: int
    iteration_seconds: list[float]
    phases: dict[str, dict[str, float]]
    peak_memory_gb: float
    wall_seconds: float
    epochs_done: int
    monitor: list[dict[str, float]]
    best_epoch: int | None = None


class EvalRecord(BaseModel):
    config: EvalConfig
    examples: int
    accuracy: dict[str, float]
    seconds: dict[str, float]


class Classifier:
    def __init__(
        self, *, model: nn.Module, device: torch.device, amp: bool
    ) -> None:
        self.model = model
        self.device = device
        self.amp = amp

    def __call__(self, x: Tensor) -> Tensor:
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.amp,
        ):
            return self.model(x).float()

    @contextmanager
    def frozen_statistics(self) -> Iterator[None]:
        norms = [
            m for m in self.model.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        momenta = [m.momentum for m in norms]
        for m in norms:
            m.momentum = 0.0
        try:
            yield
        finally:
            for m, momentum in zip(norms, momenta, strict=True):
                m.momentum = momentum

    def reestimate_statistics(
        self, *, data: ImageSet, attack: PGD, eps: float, batch_size: int
    ) -> None:
        norms = [
            m for m in self.model.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        momenta = [m.momentum for m in norms]
        for m in norms:
            m.momentum = None
        self.model.train()
        generator = torch.Generator(device=self.device).manual_seed(0)
        try:
            for x, y in data.batches(
                batch_size=batch_size,
                augment=False,
                shuffle=True,
                generator=generator,
            ):
                delta = attack.perturb(model=self, x=x, y=y, eps=eps)
                with torch.no_grad():
                    self(x + delta)
        finally:
            for m, momentum in zip(norms, momenta, strict=True):
                m.momentum = momentum
            self.model.eval()


class AdversarialTrainer:
    def __init__(
        self,
        *,
        config: TrainConfig,
        genotype: Genotype | Backbone,
        device: torch.device,
    ) -> None:
        self.config = config
        self.genotype = genotype
        self.device = device
        torch.manual_seed(config.seed)
        data = load(root=config.data_root, name=config.dataset, train=True)
        order = torch.randperm(
            len(data), generator=torch.Generator().manual_seed(0)
        )
        cut = len(data) - config.holdout
        self.train: ImageSet = data.subset(order[:cut]).to(device)
        self.holdout: ImageSet = data.subset(order[cut:]).to(device)
        mean, std = MEAN_STD[config.dataset.value]
        network = (
            genotype.build(classes=config.dataset.classes, mean=mean, std=std)
            if isinstance(genotype, Backbone)
            else EvalNetwork(
                genotype=genotype,
                classes=config.dataset.classes,
                channels=config.channels,
                cells=config.cells,
                mean=mean,
                std=std,
            )
        )
        self.model = network.to(device, memory_format=torch.channels_last)
        self.classifier = Classifier(
            model=self.model, device=device, amp=config.amp
        )
        self.opt = torch.optim.SGD(
            self.model.parameters(),
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
        self.iterations_per_epoch = math.ceil(
            len(self.train) / config.batch_size
        )
        self.schedule = torch.optim.lr_scheduler.MultiStepLR(
            self.opt,
            milestones=[
                round(m * config.epochs) * self.iterations_per_epoch
                for m in config.milestones
            ],
            gamma=0.1,
        )
        self.pgd = PGD(
            steps=config.pgd_steps, step_ratio=config.pgd_step_ratio
        )
        self.timer = PhaseTimer(device=device)
        self.generator = torch.Generator(device=device).manual_seed(
            config.seed
        )
        self.best_score = -1.0
        self.best_epoch: int | None = None
        self.best_state: dict[str, Tensor] = {}

    def track_best(self, *, epoch: int, score: float) -> None:
        if self.config.select_best and score > self.best_score:
            self.best_score = score
            self.best_epoch = epoch
            self.best_state = {
                k: v.detach().clone()
                for k, v in self.model.state_dict().items()
            }

    def use_best(self) -> None:
        self.model.load_state_dict(self.best_state)

    def monitor(self, *, epoch: int) -> dict[str, float]:
        self.model.eval()
        probe = self.holdout.subset(
            torch.arange(min(self.config.monitor_examples, len(self.holdout)))
        )
        attack = PGD(steps=10, step_ratio=0.25)
        natural = robust = 0
        for x, y in probe.batches(
            batch_size=self.config.batch_size,
            augment=False,
            shuffle=False,
            generator=torch.Generator(device=self.device).manual_seed(0),
        ):
            delta = attack.perturb(
                model=self.classifier, x=x, y=y, eps=self.config.eps
            )
            with torch.no_grad():
                natural += int((self.classifier(x).argmax(1) == y).sum())
                robust += int(
                    (self.classifier(x + delta).argmax(1) == y).sum()
                )
        point = {
            "epoch": float(epoch),
            "natural": 100 * natural / len(probe),
            "pgd10": 100 * robust / len(probe),
        }
        print(point, flush=True)
        return point

    def save(
        self,
        *,
        path: Path,
        epoch: int,
        t: int,
        seconds: list[float],
        monitor: list[dict[str, float]],
    ) -> None:
        state = {
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "schedule": self.schedule.state_dict(),
            "generator": self.generator.get_state(),
            "epoch": epoch,
            "t": t,
            "seconds": seconds,
            "monitor": monitor,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "best_state": self.best_state,
        }
        partial = path.with_suffix(".partial")
        torch.save(state, partial)
        partial.replace(path)

    def run(self, *, checkpoint: Path | None = None) -> TrainRecord:
        config = self.config
        seconds: list[float] = []
        monitor: list[dict[str, float]] = []
        torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        t = 0
        first = 0
        if checkpoint is not None and checkpoint.exists():
            state = torch.load(checkpoint, map_location=self.device)
            self.model.load_state_dict(state["model"])
            self.opt.load_state_dict(state["opt"])
            self.schedule.load_state_dict(state["schedule"])
            self.generator.set_state(state["generator"].cpu())
            first, t = state["epoch"], state["t"]
            seconds, monitor = state["seconds"], state["monitor"]
            self.best_score = state.get("best_score", -1.0)
            self.best_epoch = state.get("best_epoch")
            self.best_state = state.get("best_state", {})
        epoch = first
        for epoch in range(first + 1, config.epochs + 1):
            self.model.train()
            for x, y in self.train.batches(
                batch_size=config.batch_size,
                augment=True,
                shuffle=True,
                generator=self.generator,
            ):
                t += 1
                began = time.perf_counter()
                with (
                    self.timer.phase("pgd_train"),
                    self.classifier.frozen_statistics(),
                ):
                    delta = self.pgd.perturb(
                        model=self.classifier, x=x, y=y, eps=config.eps
                    )
                with self.timer.phase("weight_step"):
                    loss = F.cross_entropy(self.classifier(x + delta), y)
                    if not config.adv_only:
                        loss = loss + F.cross_entropy(self.classifier(x), y)
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), config.grad_clip
                    )
                    self.opt.step()
                    self.schedule.step()
                seconds.append(time.perf_counter() - began)
                if (
                    config.max_iterations is not None
                    and t >= config.max_iterations
                ):
                    break
            if (
                config.max_iterations is not None
                and t >= config.max_iterations
            ):
                break
            if (
                config.monitor_every
                and len(self.holdout)
                and epoch % config.monitor_every == 0
            ):
                point = self.monitor(epoch=epoch)
                monitor.append(point)
                self.track_best(epoch=epoch, score=point["pgd10"])
            if checkpoint is not None:
                self.save(
                    path=checkpoint,
                    epoch=epoch,
                    t=t,
                    seconds=seconds,
                    monitor=monitor,
                )
        return TrainRecord(
            config=config,
            genotype=self.genotype,
            parameters_m=sum(p.numel() for p in self.model.parameters()) / 1e6,
            iterations=t,
            iterations_per_epoch=self.iterations_per_epoch,
            iteration_seconds=seconds,
            phases=self.timer.summary(),
            peak_memory_gb=peak_memory_gb(self.device),
            wall_seconds=time.perf_counter() - start,
            epochs_done=epoch,
            monitor=monitor,
            best_epoch=self.best_epoch,
        )


class RobustEvaluator:
    def __init__(
        self, *, config: EvalConfig, classifier: Classifier, test: ImageSet
    ) -> None:
        self.config = config
        self.classifier = classifier
        self.test = test
        self.attacks = {
            "pgd": PGD(
                steps=config.pgd_steps,
                step_ratio=config.pgd_step_ratio,
                restarts=config.restarts,
            ),
            "cw": PGD(
                steps=config.pgd_steps,
                step_ratio=config.pgd_step_ratio,
                restarts=config.restarts,
                loss=AttackLoss.CW,
            ),
        }

    def run(self) -> EvalRecord:
        config = self.config
        self.classifier.model.eval()
        correct: dict[str, int] = {
            "natural": 0,
            "fgsm": 0,
            **dict.fromkeys(self.attacks, 0),
        }
        seconds: dict[str, float] = dict.fromkeys(correct, 0.0)
        examples = 0
        generator = torch.Generator(
            device=self.test.images.device
        ).manual_seed(0)
        batches = self.test.batches(
            batch_size=config.batch_size,
            augment=False,
            shuffle=False,
            generator=generator,
        )
        for index, (x, y) in enumerate(batches):
            if config.max_batches is not None and index >= config.max_batches:
                break
            examples += y.shape[0]
            for name in correct:
                began = time.perf_counter()
                match name:
                    case "natural":
                        delta = torch.zeros_like(x)
                    case "fgsm":
                        delta = fgsm(
                            model=self.classifier, x=x, y=y, eps=config.eps
                        )
                    case _:
                        delta = self.attacks[name].perturb(
                            model=self.classifier, x=x, y=y, eps=config.eps
                        )
                with torch.no_grad():
                    correct[name] += int(
                        (self.classifier(x + delta).argmax(1) == y).sum()
                    )
                torch.cuda.synchronize()
                seconds[name] += time.perf_counter() - began
        return EvalRecord(
            config=config,
            examples=examples,
            accuracy={k: 100 * v / examples for k, v in correct.items()},
            seconds={k: round(v, 3) for k, v in seconds.items()},
        )
