import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor
from torch.nn import functional as F

from gear_nas.attack import AttackLoss, Classifier


class BanditsTD(BaseModel):
    model_config = ConfigDict(frozen=True)

    fd_eta: float = 0.1
    image_lr: float = 0.01
    online_lr: float = 0.1
    exploration: float = 0.1
    prior_size: int = 16
    loss: AttackLoss = AttackLoss.CE

    def _probe(
        self, *, model: Classifier, x: Tensor, y: Tensor, direction: Tensor
    ) -> Tensor:
        q = F.interpolate(direction, size=x.shape[-2:], mode="nearest")
        n = q.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        n += (n == 0).float() * 1e-8
        return self.loss(model(x + self.fd_eta * q / n), y)

    def _update_prior(
        self, *, model: Classifier, x: Tensor, y: Tensor, prior: Tensor
    ) -> Tensor:
        noise = (
            self.exploration
            * torch.randn_like(prior)
            / prior[0].numel() ** 0.5
        )
        l1 = self._probe(model=model, x=x, y=y, direction=prior + noise)
        l2 = self._probe(model=model, x=x, y=y, direction=prior - noise)
        deriv = (l1 - l2) / (self.fd_eta * self.exploration)
        grad = deriv.view(-1, 1, 1, 1) * noise
        real = (prior + 1) / 2
        pos = real * torch.exp(self.online_lr * grad)
        neg = (1 - real) * torch.exp(-self.online_lr * grad)
        return pos / (pos + neg) * 2 - 1

    def _image_step(
        self, *, x: Tensor, adv: Tensor, prior: Tensor, eps: float
    ) -> Tensor:
        g = F.interpolate(prior, size=x.shape[-2:], mode="nearest")
        step = adv + self.image_lr * g.sign()
        return (x + (step - x).clamp(-eps, eps)).clamp(0, 1)

    @torch.no_grad()
    def perturb(
        self,
        *,
        model: Classifier,
        x: Tensor,
        y: Tensor,
        eps: float,
        max_queries: int,
    ) -> tuple[Tensor, Tensor]:
        adv = x.clone()
        queries = torch.zeros(y.shape[0], dtype=torch.long, device=x.device)
        prior = x.new_zeros(
            y.shape[0], x.shape[1], self.prior_size, self.prior_size
        )
        active = (model(x).argmax(1) == y).nonzero().flatten()
        t = 2
        while active.numel() > 0 and t < max_queries:
            xa, ya = x[active], y[active]
            pa = self._update_prior(
                model=model, x=adv[active], y=ya, prior=prior[active]
            )
            ia = self._image_step(x=xa, adv=adv[active], prior=pa, eps=eps)
            prior[active] = pa
            adv[active] = ia
            queries[active] += 2
            active = active[model(ia).argmax(1) == ya]
            t += 2
        return adv, queries
