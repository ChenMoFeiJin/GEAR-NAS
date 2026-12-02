from collections.abc import Callable
from enum import StrEnum

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor
from torch.nn import functional as F

type Classifier = Callable[[Tensor], Tensor]


class AttackLoss(StrEnum):
    CE = "ce"
    CW = "cw"

    def __call__(self, logits: Tensor, y: Tensor) -> Tensor:
        match self:
            case AttackLoss.CE:
                return F.cross_entropy(logits, y, reduction="none")
            case AttackLoss.CW:
                true = logits.gather(1, y[:, None]).squeeze(1)
                other = logits.masked_fill(
                    F.one_hot(y, logits.shape[1]).bool(), -torch.inf
                )
                return other.amax(1) - true


class PGD(BaseModel):
    model_config = ConfigDict(frozen=True)

    steps: int
    step_ratio: float
    restarts: int = 1
    random_start: bool = True
    loss: AttackLoss = AttackLoss.CE

    def _run(
        self, *, model: Classifier, x: Tensor, y: Tensor, eps: float
    ) -> Tensor:
        step = self.step_ratio * eps
        delta = (
            torch.empty_like(x).uniform_(-eps, eps)
            if self.random_start
            else torch.zeros_like(x)
        )
        delta = ((x + delta).clamp(0, 1) - x).detach()
        for _ in range(self.steps):
            delta.requires_grad_(True)
            loss = self.loss(model(x + delta), y)
            (grad,) = torch.autograd.grad(loss.sum(), delta)
            delta = (delta.detach() + step * grad.sign()).clamp(-eps, eps)
            delta = ((x + delta).clamp(0, 1) - x).detach()
        return delta

    def perturb(
        self, *, model: Classifier, x: Tensor, y: Tensor, eps: float
    ) -> Tensor:
        if self.restarts == 1:
            return self._run(model=model, x=x, y=y, eps=eps)
        best = torch.zeros_like(x)
        with torch.no_grad():
            alive = (model(x).argmax(1) == y).nonzero().flatten()
        for _ in range(self.restarts):
            if alive.numel() == 0:
                break
            delta = self._run(model=model, x=x[alive], y=y[alive], eps=eps)
            best[alive] = delta
            with torch.no_grad():
                fooled = model(x[alive] + delta).argmax(1) != y[alive]
            alive = alive[~fooled]
        return best


def fgsm(*, model: Classifier, x: Tensor, y: Tensor, eps: float) -> Tensor:
    delta = torch.zeros_like(x, requires_grad=True)
    (grad,) = torch.autograd.grad(F.cross_entropy(model(x + delta), y), delta)
    return ((x + eps * grad.sign()).clamp(0, 1) - x).detach()
