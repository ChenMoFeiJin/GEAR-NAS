import math
import time
from collections import deque

import torch
from pydantic import BaseModel, Field
from torch import Tensor, nn
from torch.nn import functional as F

from gear_nas.attack import PGD
from gear_nas.config import ArchUpdate, SearchConfig
from gear_nas.data import MEAN_STD, ImageSet, load, search_split
from gear_nas.network import Genotype
from gear_nas.proxy import (
    GradientProxy,
    SearchState,
    arch_size,
    assign_grads,
    mgda_weight,
)
from gear_nas.radius import radius_hypergradient
from gear_nas.selection import PerturbationSelector, Selection
from gear_nas.space import CellType, SearchSpace
from gear_nas.supernet import Supernet
from gear_nas.timing import PhaseTimer, peak_memory_gb


class SearchRecord(BaseModel):
    config: SearchConfig
    genotype: Genotype
    active_ops: dict[str, list[str]]
    type_means: dict[str, dict[str, float]]
    probabilities: dict[str, list[list[float]]]
    averaged_probabilities: dict[str, list[list[float]]] = Field(
        default_factory=dict
    )
    perturbation_scores: dict[str, list[list[float]]] = Field(
        default_factory=dict
    )
    pruned: list[tuple[int, str]]
    eps_trace: list[float]
    omega_trace: list[float]
    proxy_cosine: list[tuple[float, float]]
    exact_cosine: list[float]
    iterations: int
    iterations_per_epoch: int
    iteration_seconds: list[float]
    phases: dict[str, dict[str, float]]
    peak_memory_gb: float
    wall_seconds: float

    def selection_table(
        self, *, selection: Selection
    ) -> dict[str, list[list[float]]]:
        match selection:
            case Selection.FINAL:
                return self.probabilities
            case Selection.AVERAGED:
                return self.averaged_probabilities
            case Selection.PERTURBATION:
                return self.perturbation_scores


class GearSearch:
    def __init__(self, *, config: SearchConfig, device: torch.device) -> None:
        self.config = config
        self.device = device
        torch.manual_seed(config.seed)
        data = load(root=config.data_root, name=config.dataset, train=True)
        train, val = search_split(
            data=data, fraction=config.fraction, seed=config.seed
        )
        self.train: ImageSet = train.to(device)
        self.val: ImageSet = val.to(device)
        mean, std = MEAN_STD[config.dataset.value]
        self.supernet = Supernet(
            space=SearchSpace(kind=config.space),
            classes=config.dataset.classes,
            channels=config.channels,
            cells=config.cells,
            mean=mean,
            std=std,
        ).to(device)
        self.proxy = GradientProxy(
            outputs=arch_size(supernet=self.supernet),
            hidden=config.proxy_hidden,
        ).to(device)
        self.weight_opt = torch.optim.SGD(
            self.supernet.weight_parameters(),
            lr=config.weight_lr,
            momentum=config.weight_momentum,
            weight_decay=config.weight_decay,
        )
        self.arch_opt = torch.optim.Adam(
            self.supernet.arch_parameters(),
            lr=config.arch_lr,
            betas=(config.arch_beta1, 0.999),
            weight_decay=config.arch_decay,
        )
        self.proxy_opt = torch.optim.Adam(
            self.proxy.net.parameters(), lr=config.proxy_lr
        )
        self.iterations_per_epoch = math.ceil(
            len(self.train) / config.batch_size
        )
        total = config.epochs * self.iterations_per_epoch
        self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.weight_opt, T_max=total, eta_min=config.weight_lr_min
        )
        self.pgd = PGD(
            steps=config.pgd_steps, step_ratio=config.pgd_step_ratio
        )
        self.state = SearchState()
        self.timer = PhaseTimer(device=device)
        self.generator = torch.Generator(device=device).manual_seed(
            config.seed
        )
        self.eps = config.eps_init
        self.eps_param = nn.Parameter(
            torch.tensor(config.eps_init), requires_grad=False
        )
        self.eps_opt = torch.optim.Adam([self.eps_param], lr=config.eps_lr)
        self.replay: deque[tuple[Tensor, Tensor]] = deque(
            maxlen=config.proxy_replay
        )
        self.last_exact: Tensor | None = None
        self.exact_cosine: list[float] = []
        self.grad_norm = 0.0
        self.pruned: list[tuple[int, str]] = []
        self.cosines: list[tuple[float, float]] = []

    def logits(self, x: Tensor) -> Tensor:
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.config.amp,
        ):
            return self.supernet(x).float()

    @property
    def clean(self) -> bool:
        return self.config.arch_update is ArchUpdate.CLEAN

    def weight_step(self, *, x: Tensor, y: Tensor) -> Tensor:
        if self.clean:
            delta = torch.zeros_like(x)
        else:
            with self.timer.phase("pgd_train"):
                delta = self.pgd.perturb(
                    model=self.logits, x=x, y=y, eps=self.eps
                )
        with self.timer.phase("weight_step"):
            self.weight_opt.zero_grad(set_to_none=True)
            nat = F.cross_entropy(self.logits(x), y)
            nat.backward()
            adv = nat
            if not self.clean:
                adv = F.cross_entropy(self.logits(x + delta), y)
                adv.backward()
            for p in self.supernet.arch_parameters():
                p.grad = None
            self.weight_opt.step()
            self.schedule.step()
            self.state.record_grads(supernet=self.supernet)
            self.state.record("train_nat", float(nat.detach()))
            self.state.record("train_adv", float(adv.detach()))
        return delta

    def exact_grads(
        self, *, xv: Tensor, yv: Tensor, delta_v: Tensor
    ) -> tuple[Tensor, Tensor]:
        with self.timer.phase("exact_grads"):
            arch = self.supernet.arch_parameters()
            nat = F.cross_entropy(self.logits(xv), yv)
            g_nat = torch.cat([
                g.flatten() for g in torch.autograd.grad(nat, arch)
            ])
            adv = F.cross_entropy(self.logits(xv + delta_v), yv)
            g_adv = torch.cat([
                g.flatten() for g in torch.autograd.grad(adv, arch)
            ])
            self.state.record("val_nat", float(nat.detach()))
            self.state.record("val_adv", float(adv.detach()))
        return g_nat, g_adv

    def mix(self, *, nat: Tensor, adv: Tensor) -> Tensor | float:
        if self.config.fixed_omega is not None:
            return self.config.fixed_omega
        return mgda_weight(nat=nat, adv=adv)

    def clean_arch_step(self, *, xv: Tensor, yv: Tensor) -> None:
        with self.timer.phase("exact_grads"):
            arch = self.supernet.arch_parameters()
            nat = F.cross_entropy(self.logits(xv), yv)
            g = torch.cat([
                g.flatten() for g in torch.autograd.grad(nat, arch)
            ])
            self.state.record("val_nat", float(nat.detach()))
        with self.timer.phase("arch_update"):
            assign_grads(supernet=self.supernet, flat=g)
            self.arch_opt.step()

    def arch_step(
        self, *, t: int, xv: Tensor, yv: Tensor, delta_v: Tensor | None
    ) -> tuple[float, Tensor | None]:
        if self.clean:
            self.clean_arch_step(xv=xv, yv=yv)
            return 1.0, None
        with self.timer.phase("proxy"):
            h = self.state.vector(supernet=self.supernet).to(self.device)
            g_nat_hat, g_adv_hat = self.proxy(h)
            omega = self.mix(nat=g_nat_hat.detach(), adv=g_adv_hat.detach())
            g = omega * g_nat_hat.detach() + (1 - omega) * g_adv_hat.detach()
        exact = self.config.arch_update is ArchUpdate.EXACT
        if exact or t % self.config.correction_period == 0:
            if delta_v is None:
                with self.timer.phase("pgd_val"):
                    delta_v = self.pgd.perturb(
                        model=self.logits, x=xv, y=yv, eps=self.eps
                    )
            g_nat, g_adv = self.exact_grads(xv=xv, yv=yv, delta_v=delta_v)
            extra = 1 if exact else self.config.correction_batches
            for _ in range(extra - 1):
                cx, cy = self.val.sample(
                    size=yv.shape[0], augment=True, generator=self.generator
                )
                with self.timer.phase("pgd_val"):
                    cd = self.pgd.perturb(
                        model=self.logits, x=cx, y=cy, eps=self.eps
                    )
                cn, ca = self.exact_grads(xv=cx, yv=cy, delta_v=cd)
                g_nat, g_adv = g_nat + cn, g_adv + ca
            g_nat, g_adv = g_nat / extra, g_adv / extra
            with self.timer.phase("proxy_fit"):
                norm = (
                    0.5
                    * float(g_nat.norm() + g_adv.norm())
                    / math.sqrt(g_nat.numel())
                )
                self.grad_norm = (
                    norm
                    if self.grad_norm == 0
                    else 0.9 * self.grad_norm + 0.1 * norm
                )
                self.proxy.scale.fill_(math.log(max(self.grad_norm, 1e-12)))
                target = torch.cat([g_nat, g_adv])
                self.replay.append((h, target - self.proxy.anchor.detach()))
                inputs = torch.stack([s for s, _ in self.replay])
                targets = torch.stack([r for _, r in self.replay])
                for _ in range(self.config.proxy_steps):
                    loss = (
                        (self.proxy.residual(inputs) - targets)
                        .square()
                        .sum(1)
                        .mean()
                    )
                    self.proxy_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    self.proxy_opt.step()
                if self.last_exact is not None:
                    self.exact_cosine.append(
                        float(
                            F.cosine_similarity(self.last_exact, target, dim=0)
                        )
                    )
                self.last_exact = target
                beta = (
                    self.config.anchor_momentum
                    if self.proxy.anchor.any()
                    else 0.0
                )
                self.proxy.anchor.mul_(beta).add_(target, alpha=1 - beta)
                self.cosines.append((
                    float(
                        F.cosine_similarity(g_nat_hat.detach(), g_nat, dim=0)
                    ),
                    float(
                        F.cosine_similarity(g_adv_hat.detach(), g_adv, dim=0)
                    ),
                ))
            if exact:
                omega = self.mix(nat=g_nat, adv=g_adv)
                g = omega * g_nat + (1 - omega) * g_adv
            else:
                g_star = omega * g_nat + (1 - omega) * g_adv
                g = g + self.config.correction_weight * (g_star - g)
        with self.timer.phase("arch_update"):
            assign_grads(supernet=self.supernet, flat=g)
            self.arch_opt.step()
        return float(omega), delta_v

    def radius_step(
        self,
        *,
        omega: float,
        x: Tensor,
        y: Tensor,
        delta: Tensor,
        xv: Tensor,
        yv: Tensor,
        delta_v: Tensor,
    ) -> None:
        with self.timer.phase("radius"), self.supernet.recomputing():
            grad = radius_hypergradient(
                supernet=self.supernet,
                eps=self.eps,
                omega=omega,
                lr=self.schedule.get_last_lr()[0],
                train=(x, y, delta),
                val=(xv, yv, delta_v),
            )
            self.eps_param.grad = torch.tensor(float(grad))
            self.eps_opt.step()
            with torch.no_grad():
                self.eps_param.clamp_(self.config.eps_min, self.config.eps_max)
            self.eps = float(self.eps_param)

    def prune_step(self, *, epoch: int) -> None:
        with self.timer.phase("pruning"):
            for op, types in self.supernet.weak_types(
                tau=self.config.tau,
                normalized=self.config.tau_normalized,
                weakest=self.config.prune_weak_only,
                exempt=self.config.prune_exempt,
                score=self.config.prune_score,
            ).items():
                if len(types) >= self.config.kappa:
                    scope = (
                        types
                        if self.config.prune_weak_only
                        else list(CellType)
                    )
                    removed = self.supernet.prune(
                        op=op, types=scope, floor=self.config.prune_floor
                    )
                    if removed:
                        self.pruned.append((
                            epoch,
                            f"{op}@{'+'.join(t.value for t in removed)}",
                        ))

    def run(self) -> SearchRecord:
        config = self.config
        self.supernet.train()
        eps_trace: list[float] = []
        omega_trace: list[float] = []
        seconds: list[float] = []
        torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        averaged = {
            cell_type: torch.zeros_like(self.supernet.probabilities(cell_type))
            for cell_type in CellType
        }
        counted = dict.fromkeys(CellType, 0)
        t = 0
        for epoch in range(1, config.epochs + 1):
            train = self.train.batches(
                batch_size=config.batch_size,
                augment=True,
                shuffle=True,
                generator=self.generator,
            )
            val = self.val.batches(
                batch_size=config.batch_size,
                augment=True,
                shuffle=True,
                generator=self.generator,
            )
            for (x, y), (xv, yv) in zip(train, val, strict=False):
                t += 1
                began = time.perf_counter()
                delta = self.weight_step(x=x, y=y)
                if epoch <= config.warmup_epochs:
                    eps_trace.append(self.eps)
                    seconds.append(time.perf_counter() - began)
                    continue
                omega, delta_v = self.arch_step(
                    t=t, xv=xv, yv=yv, delta_v=None
                )
                if (
                    config.adapt_eps
                    and not self.clean
                    and (
                        config.eps_every_step
                        or t % config.correction_period == 0
                    )
                ):
                    if delta_v is None:
                        with self.timer.phase("pgd_val"):
                            delta_v = self.pgd.perturb(
                                model=self.logits, x=xv, y=yv, eps=self.eps
                            )
                    self.radius_step(
                        omega=omega,
                        x=x,
                        y=y,
                        delta=delta,
                        xv=xv,
                        yv=yv,
                        delta_v=delta_v,
                    )
                eps_trace.append(self.eps)
                omega_trace.append(omega)
                seconds.append(time.perf_counter() - began)
                if (
                    config.max_iterations is not None
                    and t >= config.max_iterations
                ):
                    break
            searching = epoch > config.warmup_epochs
            if (
                searching
                and config.prune
                and epoch % config.prune_period_epochs == 0
                and (config.prune_final or epoch < config.epochs)
            ):
                self.prune_step(epoch=epoch)
            if searching and epoch > config.epochs - config.average_epochs:
                for cell_type in CellType:
                    averaged[cell_type] += self.supernet.probabilities(
                        cell_type
                    ).detach()
                    counted[cell_type] += 1
            spread = {
                k: round(max(v.values()) - min(v.values()), 3)
                for k, v in self.supernet.type_means().items()
            }
            print(
                f"epoch {epoch} t {t} elapsed "
                f"{time.perf_counter() - start:.0f}s eps {self.eps * 255:.2f} "
                f"omega {omega_trace[-1] if omega_trace else 0.5:.3f} "
                f"pruned {self.pruned} spread {spread}",
                flush=True,
            )
            if (
                config.max_iterations is not None
                and t >= config.max_iterations
            ):
                break
        scores: dict[str, list[list[float]]] = {}
        if config.selection_batches:
            recent = omega_trace[-self.iterations_per_epoch :]
            with self.timer.phase("selection"):
                scores = PerturbationSelector(
                    supernet=self.supernet,
                    logits=self.logits,
                    pgd=self.pgd,
                    val=self.val,
                    batches=config.selection_batches,
                    batch_size=config.batch_size,
                    seed=config.seed,
                ).scores(
                    eps=self.eps,
                    omega=sum(recent) / len(recent) if recent else 0.5,
                )
        return SearchRecord(
            config=config,
            genotype=Genotype.derive(self.supernet),
            active_ops=self.supernet.active_ops(),
            type_means=self.supernet.type_means(),
            probabilities={
                t.value: self.supernet.probabilities(t).detach().cpu().tolist()
                for t in CellType
            },
            averaged_probabilities={
                t.value: (averaged[t] / max(counted[t], 1)).cpu().tolist()
                for t in CellType
            },
            perturbation_scores=scores,
            pruned=self.pruned,
            eps_trace=eps_trace,
            omega_trace=omega_trace,
            proxy_cosine=self.cosines,
            exact_cosine=self.exact_cosine,
            iterations=t,
            iterations_per_epoch=self.iterations_per_epoch,
            iteration_seconds=seconds,
            phases=self.timer.summary(),
            peak_memory_gb=peak_memory_gb(self.device),
            wall_seconds=time.perf_counter() - start,
        )
