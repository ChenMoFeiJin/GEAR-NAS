from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from gear_nas.supernet import Supernet

FINITE_DIFFERENCE = 0.01


def _mixed_gradients(
    *,
    supernet: Supernet,
    weights: Sequence[Tensor],
    omega: float,
    x: Tensor,
    y: Tensor,
    delta: Tensor,
) -> list[Tensor]:
    total = [torch.zeros_like(w) for w in weights]
    for weight, inputs in ((omega, x), (1 - omega, x + delta)):
        loss = weight * F.cross_entropy(supernet(inputs), y)
        for t, g in zip(
            total,
            torch.autograd.grad(loss, weights, allow_unused=True),
            strict=True,
        ):
            if g is not None:
                t.add_(g)
    return total


def _input_slope(
    *,
    supernet: Supernet,
    x: Tensor,
    y: Tensor,
    delta: Tensor,
    direction: Tensor,
) -> Tensor:
    adv = (x + delta).requires_grad_(True)
    (grad,) = torch.autograd.grad(F.cross_entropy(supernet(adv), y), adv)
    return (grad * direction).sum()


def radius_hypergradient(
    *,
    supernet: Supernet,
    eps: float,
    omega: float,
    lr: float,
    train: tuple[Tensor, Tensor, Tensor],
    val: tuple[Tensor, Tensor, Tensor],
) -> float:
    weights = supernet.weight_parameters()
    original = [w.detach().clone() for w in weights]
    buffers = [b.detach().clone() for b in supernet.buffers()]
    x, y, delta = train
    xv, yv, delta_v = val
    direction = delta / eps
    grads = _mixed_gradients(
        supernet=supernet, weights=weights, omega=omega, x=x, y=y, delta=delta
    )
    with torch.no_grad():
        for w, g in zip(weights, grads, strict=True):
            w.sub_(lr * g)
    v = _mixed_gradients(
        supernet=supernet,
        weights=weights,
        omega=omega,
        x=xv,
        y=yv,
        delta=delta_v,
    )
    r = FINITE_DIFFERENCE / torch.stack(torch._foreach_norm(v)).norm()
    slopes = []
    for sign in (1.0, -1.0):
        with torch.no_grad():
            for w, w0, g in zip(weights, original, v, strict=True):
                w.copy_(w0 + sign * r * g)
        slopes.append(
            _input_slope(
                supernet=supernet, x=x, y=y, delta=delta, direction=direction
            )
        )
    with torch.no_grad():
        for w, w0 in zip(weights, original, strict=True):
            w.copy_(w0)
        for b, b0 in zip(supernet.buffers(), buffers, strict=True):
            b.copy_(b0)
    second = (slopes[0] - slopes[1]) / (2 * r)
    return float(-lr * (1 - omega) * second)
