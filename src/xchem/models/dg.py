"""Domain-generalization algorithms for cross-chemistry cycle-life regression.

All methods share the backbone (backbone.py) and differ only in the training objective, so
the bake-off measures the objective, not the architecture. Everything is REGRESSION
(log10 cycle life, standardised), so the classification-oriented DomainBed penalties are
adapted to squared error where needed -- notably IRM's dummy-classifier gradient penalty and
V-REx's risk-variance penalty, both of which are defined on scalar per-environment risks and
so carry over directly. See the class docstrings for the exact regression forms and the
citations they come from.

Design of the comparison:
  * ERM is the reference. DomainBed (Gulrajani & Lopez-Paz, ICLR 2021) found ERM with proper
    model selection matches or beats every DG method; with only 2 source chemistries per LOCO
    fold, IRM/V-REx are additionally in the regime where they are provably weak
    (Rosenfeld et al., ICLR 2021: need #environments > dim(spurious)). We report whatever
    happens.
  * Model selection is target-blind (a held-out SOURCE domain), handled by the trainer.

Each Algorithm exposes:
    update(minibatches) -> dict of scalar losses     # one optimisation step
    predict(x) -> tensor                             # standardised-target prediction
where `minibatches` is a list of (x, y) tensors, one per training environment/domain.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from xchem.models.backbone import Featurizer, GradientReversal, MixStyleFeaturizer, Regressor

__all__ = ["ALGORITHMS", "make_algorithm", "HParams"]


@dataclass
class HParams:
    hidden: int = 64
    depth: int = 2
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    penalty_weight: float = 1.0     # method-specific regulariser strength (lambda)
    penalty_anneal_steps: int = 0   # steps before the penalty is switched on (IRM/VREx)
    groupdro_eta: float = 1e-2
    mixstyle_p: float = 0.5
    extra: dict = field(default_factory=dict)


class _Base(nn.Module):
    """Common featurizer+regressor scaffold and optimiser."""

    def __init__(self, n_features: int, n_domains: int, hp: HParams, *, mixstyle: bool = False):
        super().__init__()
        if mixstyle:
            self.featurizer = MixStyleFeaturizer(n_features, hp.hidden, hp.depth, hp.dropout,
                                                 p=hp.mixstyle_p)
        else:
            self.featurizer = Featurizer(n_features, hp.hidden, hp.depth, hp.dropout)
        self.regressor = Regressor(self.featurizer.n_outputs)
        self.hp = hp
        self.n_domains = n_domains
        self._step = 0

    def _params(self):
        return list(self.featurizer.parameters()) + list(self.regressor.parameters())

    def configure_optimizer(self):
        self.opt = torch.optim.Adam(self.parameters(), lr=self.hp.lr,
                                    weight_decay=self.hp.weight_decay)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.regressor(self.featurizer(x))

    def _mse_per_env(self, minibatches):
        return [F.mse_loss(self.predict(x), y) for x, y in minibatches]


class ERM(_Base):
    """Empirical risk minimisation: pool all domains, minimise mean squared error."""

    def update(self, minibatches):
        x = torch.cat([b[0] for b in minibatches])
        y = torch.cat([b[1] for b in minibatches])
        loss = F.mse_loss(self.predict(x), y)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self._step += 1
        return {"loss": loss.item()}


class DANN(_Base):
    """Domain-adversarial NN (Ganin et al. 2016). A domain classifier is trained to predict
    the domain from the representation, and a gradient-reversal layer pushes the featurizer to
    make domains indistinguishable. Regression head unchanged; discriminator is classification
    over domains, so no regression adaptation is needed."""

    def __init__(self, n_features, n_domains, hp: HParams):
        super().__init__(n_features, n_domains, hp)
        self.grl = GradientReversal(alpha=1.0)
        self.discriminator = nn.Sequential(
            nn.Linear(self.featurizer.n_outputs, hp.hidden), nn.ReLU(),
            nn.Linear(hp.hidden, n_domains),
        )

    def configure_optimizer(self):
        self.opt = torch.optim.Adam(self.parameters(), lr=self.hp.lr,
                                    weight_decay=self.hp.weight_decay)

    def update(self, minibatches):
        # ramp the reversal strength as in Ganin et al. (0 -> penalty_weight)
        p = min(1.0, (self._step + 1) / max(1, self.hp.penalty_anneal_steps or 1))
        self.grl.alpha = self.hp.penalty_weight * (2.0 / (1.0 + torch.e ** (-10 * p)) - 1.0)

        feats, ys, doms = [], [], []
        for d, (x, y) in enumerate(minibatches):
            z = self.featurizer(x)
            feats.append(z); ys.append((z, y))
            doms.append(torch.full((x.size(0),), d, dtype=torch.long, device=x.device))
        reg_loss = torch.stack([F.mse_loss(self.regressor(z), y) for z, y in ys]).mean()
        z_all = torch.cat(feats)
        d_all = torch.cat(doms)
        dom_logits = self.discriminator(self.grl(z_all))
        dom_loss = F.cross_entropy(dom_logits, d_all)
        loss = reg_loss + dom_loss
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self._step += 1
        return {"loss": loss.item(), "reg": reg_loss.item(), "domain": dom_loss.item()}


class CORAL(_Base):
    """Deep CORAL (Sun & Saenko 2016): penalise the difference in feature second-order
    statistics (mean + covariance) between every pair of domains. Operates on features only,
    so it is task-agnostic and needs no regression adaptation."""

    def _coral(self, zs):
        # mean + covariance discrepancy averaged over domain pairs
        loss = zs[0].new_zeros(())
        n = len(zs)
        pairs = 0
        for i in range(n):
            for j in range(i + 1, n):
                loss = loss + self._pair(zs[i], zs[j])
                pairs += 1
        return loss / max(1, pairs)

    @staticmethod
    def _pair(a, b):
        ma, mb = a.mean(0), b.mean(0)
        mean_diff = ((ma - mb) ** 2).sum()
        ca = torch.cov(a.T) if a.size(0) > 1 else torch.zeros(a.size(1), a.size(1), device=a.device)
        cb = torch.cov(b.T) if b.size(0) > 1 else torch.zeros(b.size(1), b.size(1), device=b.device)
        cov_diff = ((ca - cb) ** 2).sum()
        return mean_diff + cov_diff

    def update(self, minibatches):
        zs = [self.featurizer(x) for x, _ in minibatches]
        reg = torch.stack([F.mse_loss(self.regressor(z), y)
                           for z, (_, y) in zip(zs, minibatches)]).mean()
        pen = self._coral(zs)
        loss = reg + self.hp.penalty_weight * pen
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self._step += 1
        return {"loss": loss.item(), "reg": reg.item(), "coral": float(pen.item())}


class IRM(_Base):
    """Invariant Risk Minimisation (Arjovsky et al. 2019), regression form.

    Penalty = squared gradient of the per-environment risk w.r.t. a dummy scalar classifier
    w fixed at 1.0. For MSE this forces each environment's OLS slope of y on the representation
    to 1. We use the paper's UNBIASED two-half estimator: split each env's batch, take the
    dummy-gradient on each half, and use their product (squaring a batch-mean gradient is
    biased upward by gradient variance -- worse for MSE, whose gradients are unbounded)."""

    def _penalty(self, logits, y):
        scale = torch.ones((1,), device=logits.device, requires_grad=True)
        n = logits.size(0)
        if n < 2:
            g = torch.autograd.grad((F.mse_loss(logits * scale, y)), [scale], create_graph=True)[0]
            return (g ** 2).sum()
        h = n // 2
        l1 = F.mse_loss(logits[:h] * scale, y[:h])
        l2 = F.mse_loss(logits[h:] * scale, y[h:])
        g1 = torch.autograd.grad(l1, [scale], create_graph=True)[0]
        g2 = torch.autograd.grad(l2, [scale], create_graph=True)[0]
        return (g1 * g2).sum()

    def update(self, minibatches):
        anneal = self._step >= self.hp.penalty_anneal_steps
        lam = self.hp.penalty_weight if anneal else 1.0
        risks, pens = [], []
        for x, y in minibatches:
            pred = self.predict(x)
            risks.append(F.mse_loss(pred, y))
            pens.append(self._penalty(pred, y))
        risk = torch.stack(risks).mean()
        pen = torch.stack(pens).mean()
        loss = risk + lam * pen
        # DomainBed rescales when the penalty turns on, to keep the effective LR stable.
        if lam > 1.0:
            loss = loss / lam
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self._step += 1
        return {"loss": loss.item(), "risk": risk.item(), "irm": float(pen.item())}


class VREx(_Base):
    """V-REx (Krueger et al. 2021): penalise the VARIANCE of per-environment risks, pushing
    equal risk across domains. Defined on scalar risks, so it applies to regression unchanged.
    NB with only 2 source domains the variance penalty degenerates to (1/4)(R1-R2)^2 -- a
    single constraint."""

    def update(self, minibatches):
        anneal = self._step >= self.hp.penalty_anneal_steps
        lam = self.hp.penalty_weight if anneal else 1.0
        risks = torch.stack(self._mse_per_env(minibatches))
        mean_risk = risks.mean()
        var_risk = risks.var(unbiased=False) if risks.numel() > 1 else risks.new_zeros(())
        loss = mean_risk + lam * var_risk
        if lam > 1.0:
            loss = loss / lam
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self._step += 1
        return {"loss": loss.item(), "mean_risk": mean_risk.item(), "vrex": float(var_risk.item())}


class GroupDRO(_Base):
    """Group Distributionally Robust Optimisation (Sagawa et al. 2020): minimise the WORST
    domain's risk via exponentiated-gradient reweighting of domain losses. Loss type
    irrelevant to the reweighting, so regression is fine."""

    def __init__(self, n_features, n_domains, hp: HParams):
        super().__init__(n_features, n_domains, hp)
        self.register_buffer("q", torch.ones(n_domains))

    def update(self, minibatches):
        risks = self._mse_per_env(minibatches)
        with torch.no_grad():
            for d, r in enumerate(risks):
                self.q[d] *= torch.exp(self.hp.groupdro_eta * r.detach())
            self.q /= self.q.sum()
        loss = torch.stack([self.q[d] * risks[d] for d in range(len(risks))]).sum()
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self._step += 1
        return {"loss": loss.item()}


class MixStyle(_Base):
    """ERM objective over a MixStyle featurizer (Zhou et al. 2021): synthesise novel feature
    'styles' by mixing per-sample feature statistics, as a domain-generalisation regulariser."""

    def __init__(self, n_features, n_domains, hp: HParams):
        super().__init__(n_features, n_domains, hp, mixstyle=True)

    def update(self, minibatches):
        x = torch.cat([b[0] for b in minibatches])
        y = torch.cat([b[1] for b in minibatches])
        loss = F.mse_loss(self.predict(x), y)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self._step += 1
        return {"loss": loss.item()}


ALGORITHMS = {
    "erm": ERM,
    "dann": DANN,
    "coral": CORAL,
    "irm": IRM,
    "vrex": VREx,
    "groupdro": GroupDRO,
    "mixstyle": MixStyle,
}


def make_algorithm(name: str, n_features: int, n_domains: int, hp: HParams) -> _Base:
    if name not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {name!r}; known: {sorted(ALGORITHMS)}")
    model = ALGORITHMS[name](n_features, n_domains, hp)
    model.configure_optimizer()
    return model
