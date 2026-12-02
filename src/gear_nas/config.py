from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from gear_nas.data import DatasetName
from gear_nas.space import PruneScore, SpaceKind


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ArchUpdate(StrEnum):
    PROXY = "proxy"
    EXACT = "exact"
    CLEAN = "clean"


class SearchConfig(Frozen):
    seed: int = 0
    data_root: Path = Path("data")
    dataset: DatasetName = DatasetName.CIFAR10
    fraction: float = Field(default=0.2, gt=0, le=1)
    space: SpaceKind = SpaceKind.HETEROGENEOUS
    cells: int = 8
    channels: int = 16
    epochs: int = 30
    batch_size: int = 128
    weight_lr: float = 0.025
    weight_lr_min: float = 0.001
    weight_momentum: float = 0.9
    weight_decay: float = 3e-4
    arch_lr: float = 1e-3
    arch_decay: float = 0.0
    arch_beta1: float = 0.9
    pgd_steps: int = 7
    pgd_step_ratio: float = 0.25
    eps_init: float = 8 / 255
    eps_min: float = 4 / 255
    eps_max: float = 12 / 255
    eps_lr: float = 1e-4
    adapt_eps: bool = True
    eps_every_step: bool = False
    fixed_omega: float | None = Field(default=None, ge=0, le=1)
    arch_update: ArchUpdate = ArchUpdate.PROXY
    correction_period: int = 10
    correction_weight: float = 0.1
    proxy_hidden: int = 64
    proxy_lr: float = 1e-3
    proxy_replay: int = 32
    proxy_steps: int = 10
    anchor_momentum: float = Field(default=0.9, ge=0, lt=1)
    correction_batches: int = Field(default=1, ge=1)
    warmup_epochs: int = Field(default=0, ge=0)
    average_epochs: int = Field(default=5, ge=1)
    prune: bool = True
    prune_period_epochs: int = 5
    tau: float = 0.9
    tau_normalized: bool = True
    kappa: int = 1
    prune_weak_only: bool = True
    prune_floor: int = Field(default=2, ge=1)
    prune_exempt: tuple[str, ...] = ()
    prune_score: PruneScore = PruneScore.TYPE_MEAN
    prune_final: bool = True
    selection_batches: int = Field(default=8, ge=0)
    max_iterations: int | None = None
    amp: bool = True


class TrainConfig(Frozen):
    seed: int = 0
    data_root: Path = Path("data")
    dataset: DatasetName = DatasetName.CIFAR10
    cells: int = 20
    channels: int = 64
    epochs: int = 150
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    grad_clip: float = 5.0
    milestones: tuple[float, float] = (0.5, 0.8)
    holdout: int = Field(default=0, ge=0)
    adv_only: bool = True
    monitor_every: int = Field(default=0, ge=0)
    monitor_examples: int = 1000
    select_best: bool = False
    eps: float = 8 / 255
    pgd_steps: int = 7
    pgd_step_ratio: float = 0.25
    max_iterations: int | None = None
    amp: bool = True


class EvalConfig(Frozen):
    eps: float = 8 / 255
    pgd_steps: int = 100
    pgd_step_ratio: float = 0.02
    restarts: int = 10
    batch_size: int = 200
    max_batches: int | None = None
