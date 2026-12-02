from collections.abc import Callable
from enum import StrEnum

import torch
from torch import Tensor
from torch.nn import functional as F

from gear_nas.attack import PGD
from gear_nas.data import ImageSet
from gear_nas.space import CellType
from gear_nas.supernet import Supernet


class Selection(StrEnum):
    FINAL = "final"
    AVERAGED = "averaged"
    PERTURBATION = "perturbation"


class PerturbationSelector:
    def __init__(
        self,
        *,
        supernet: Supernet,
        logits: Callable[[Tensor], Tensor],
        pgd: PGD,
        val: ImageSet,
        batches: int,
        batch_size: int,
        seed: int,
    ) -> None:
        self.supernet = supernet
        self.logits = logits
        self.pgd = pgd
        self.val = val
        self.batches = batches
        self.batch_size = batch_size
        self.seed = seed

    def objective(
        self, *, data: list[tuple[Tensor, Tensor, Tensor]], omega: float
    ) -> float:
        total = 0.0
        with torch.no_grad():
            for x, y, delta in data:
                nat = F.cross_entropy(self.logits(x), y)
                adv = F.cross_entropy(self.logits(x + delta), y)
                total += float(omega * nat + (1 - omega) * adv)
        return total / len(data)

    def fixed_batches(
        self, *, eps: float
    ) -> list[tuple[Tensor, Tensor, Tensor]]:
        generator = torch.Generator(device=self.val.images.device).manual_seed(
            self.seed
        )
        data: list[tuple[Tensor, Tensor, Tensor]] = []
        for x, y in self.val.batches(
            batch_size=self.batch_size,
            augment=False,
            shuffle=True,
            generator=generator,
        ):
            delta = self.pgd.perturb(model=self.logits, x=x, y=y, eps=eps)
            data.append((x, y, delta.detach()))
            if len(data) == self.batches:
                break
        return data

    def scores(
        self, *, eps: float, omega: float
    ) -> dict[str, list[list[float]]]:
        data = self.fixed_batches(eps=eps)
        base = self.objective(data=data, omega=omega)
        result: dict[str, list[list[float]]] = {}
        for cell_type in CellType:
            alpha = self.supernet.alphas[cell_type.value]
            active = self.supernet.active(cell_type)
            table = torch.full(alpha.shape, -1e9)
            for edge in range(alpha.shape[0]):
                for op in range(alpha.shape[1]):
                    if not bool(active[op]):
                        continue
                    kept = alpha.data[edge, op].clone()
                    alpha.data[edge, op] = -torch.inf
                    table[edge, op] = (
                        self.objective(data=data, omega=omega) - base
                    )
                    alpha.data[edge, op] = kept
            result[cell_type.value] = table.tolist()
        return result
