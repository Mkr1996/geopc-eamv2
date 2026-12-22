"""Independent conditional probabilistic circuits for sparse EAMv2 columns.

Tree scopes partition all target and anchor coordinates. Every sum is normalized
over alternatives with equal scope. Entirely absent slots and padding integrate
to one. Posterior moments use the full mixture, not the most likely path.
"""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

LOG2PI = math.log(2 * math.pi)
# pc_value_matched: value-only control with about GeoPC's parameter count
# (21 repetitions, 16 channels: 860,160 vs 865,664) and no geometry input.
VARIANTS = ("pc_value", "geopc", "geopc_geoleaf", "pc_value_matched")
MATCHED = dict(reps=21, c=16)


class Prediction(NamedTuple):
    weight: torch.Tensor  # batch x variable x mixture component
    mean: torch.Tensor
    variance: torch.Tensor
    joint: torch.Tensor  # log p(y | x, geometry), or None during pure prediction

    def moments(self):
        avg = (self.weight * self.mean).sum(-1)
        var = (
            self.weight * (self.variance + (self.mean - avg.unsqueeze(-1)).square())
        ).sum(-1)
        return avg, var


def features(geom, mask):
    # Great-circle km, east projection, north projection, cosine, presence.
    g = torch.where(mask[..., None], geom, 0.0)
    return torch.cat(
        [g[..., :1] / 3000.0, g[..., 1:], mask[..., None].to(g)], -1
    ).flatten(1)


def blocknet(n, h, out):
    seq = nn.Sequential(nn.Linear(n, h), nn.SiLU(), nn.Linear(h, out))
    nn.init.normal_(seq[-1].weight, std=0.015)
    nn.init.zeros_(seq[-1].bias)
    return seq


class Circuit(nn.Module):
    def __init__(
        self,
        variant="geopc",
        d=33,
        k=4,
        depth=3,
        reps=4,
        c=8,
        rank=4,
        h=64,
        seed=0,
        min_sigma=0.05,
    ):
        super().__init__()
        if variant not in VARIANTS or depth < 1:
            raise ValueError("Unknown variant or depth")
        self.variant = variant
        self.d, self.k, self.R, self.C, self.L, self.rank = (
            d,
            k,
            reps,
            c,
            2**depth,
            rank,
        )
        self.min_sigma = min_sigma
        self.n = d * (k + 1)
        self.P = math.ceil(self.n / self.L)
        R, C, L, P = reps, c, self.L, self.P
        self.nw = R * ((L - 2) * C**3 + C**2)
        # Put each target next to its same-variable anchors. Randomized channel
        # order and cyclic shifts change the group boundaries between repetitions.
        idx = []
        rng = torch.Generator().manual_seed(seed)
        for r in range(R):
            channels = torch.randperm(d, generator=rng) if r else torch.arange(d)
            stream = channels[:, None] + torch.arange(k + 1)[None, :] * d
            seq = stream.flatten()
            seq = F.pad(seq, (0, L * P - self.n), value=self.n)
            idx.append(seq.roll(shifts=r * 3))
        idx = torch.stack(idx).reshape(R, L, P)
        self.register_buffer("idx", idx)
        loc = (
            (idx.reshape(R, -1)[:, :, None] == torch.arange(d))
            .to(torch.int64)
            .argmax(1)
        )
        self.register_buffer("target_leaf", loc // P)
        self.register_buffer("target_in_leaf", loc % P)
        self.register_buffer("rep_idx", torch.arange(R)[:, None].expand(R, d).clone())
        shape = (R, L, C, P)
        self.mu = nn.Parameter(torch.randn(*shape) * 0.12)
        self.raw = nn.Parameter(torch.full(shape, 0.35))
        self.factor = nn.Parameter(torch.randn(*shape, rank) * 0.10)
        self.logits = nn.Parameter(torch.zeros(self.nw))
        # Start with modest positive within-variable correlations.
        with torch.no_grad():
            col = (idx % d) % rank
            self.factor.add_(0.35 * F.one_hot(col, rank).float().unsqueeze(2))
        self.gate = None
        self.shift = None
        if variant not in ("pc_value", "pc_value_matched"):
            self.gate = nn.Sequential(
                nn.Linear(k * 5, h),
                nn.SiLU(),
                nn.Linear(h, h),
                nn.SiLU(),
                nn.Linear(h, self.nw),
            )
            nn.init.normal_(self.gate[-1].weight, std=0.01)
            nn.init.zeros_(self.gate[-1].bias)
        if variant == "geopc_geoleaf":
            self.shift = blocknet(k * 5, h, R * L * rank)

    def counts(self):
        gate = sum(
            p.numel()
            for net in (self.gate, self.shift)
            if net is not None
            for p in net.parameters()
        )
        return dict(
            circuit_params=sum(p.numel() for p in self.parameters()) - gate,
            conditioning_params=gate,
            sum_and_leaf_nodes=self.R * (2 * self.L - 2) * self.C + 1,
        )

    def context(self, geom, mask):
        f = features(geom, mask)
        logits = self.logits[None].expand(len(f), -1)
        if self.gate is not None:
            logits = logits + self.gate(f)
        m = self.mu.unsqueeze(0)
        if self.shift is not None:
            coeff = self.shift(f).reshape(-1, self.R, self.L, self.rank)
            m = m + torch.einsum("brlk,rlcpk->brlcp", coeff, self.factor)
        return m, logits

    def tree(self, leaf, logits):
        # B x repetitions x leaves x channels, then pair disjoint subtrees.
        b, r, n, c = leaf.shape
        offset = 0
        while n > 2:
            pairs = leaf[:, :, ::2, :, None] + leaf[:, :, 1::2, None, :]
            n //= 2
            step = r * n * c**3
            w = (
                logits[:, offset : offset + step]
                .reshape(b, r, n, c, c * c)
                .log_softmax(-1)
            )
            leaf = torch.logsumexp(w + pairs.flatten(-2).unsqueeze(-2), -1)
            offset += step
        p = leaf[:, :, 0, :, None] + leaf[:, :, 1, None, :]
        return torch.logsumexp(p.flatten(1) + logits[:, offset:].log_softmax(-1), 1)

    def gaussian(self, obs, seen, m, posterior=False):
        # Batch by slot pattern. For diag(sigma^2)+FF', Woodbury reduces
        # every factorization to a rank-by-rank SPD matrix.
        b = len(obs)
        mask = seen[:, self.idx].unsqueeze(-2).to(obs)
        sigma = F.softplus(self.raw) + self.min_sigma
        inv = mask / sigma.square()
        V = self.factor
        A = inv.unsqueeze(-1) * V
        mat = V.transpose(-2, -1) @ A + torch.eye(
            self.rank, dtype=obs.dtype, device=obs.device
        )
        chol = torch.linalg.cholesky(mat)
        logdet = 2 * (
            (mask * sigma.log()).sum(-1) + chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        )
        dif = obs[:, self.idx].unsqueeze(-2) - m
        h = A.transpose(-2, -1) @ dif.unsqueeze(-1)
        beta = torch.cholesky_solve(h, chol.expand(b, *chol.shape[1:]))
        # Sum of squared residuals avoids cancellation for well-observed slots.
        upd = (V @ beta).squeeze(-1)
        q = ((dif - upd).square() * inv).sum(-1) + beta.squeeze(-1).square().sum(-1)
        lp = -0.5 * (logdet + q + mask.sum(-1) * LOG2PI)
        if not posterior:
            return lp
        v = sigma.square() + (
            V
            * torch.cholesky_solve(
                V.transpose(-2, -1).expand(len(chol), *V.transpose(-2, -1).shape), chol
            ).transpose(-2, -1)
        ).sum(-1)
        return lp, m + upd, v.expand(b, *v.shape[1:])

    def _partition(self, x, mask, g, y=None, posterior=False):
        # x = [batch,4,33]. y never enters the context network.
        if x.shape[1:] != (self.k, self.d) or mask.dtype != torch.bool:
            raise ValueError("Bad evidence")
        ev = torch.where(mask[:, :, None], x, 0.0)
        b = len(x)
        obs = torch.cat(
            [
                torch.zeros_like(ev[:, 0]) if y is None else y,
                ev.flatten(1),
                x.new_zeros(b, 1),
            ],
            1,
        )
        means, logits = self.context(g, mask)
        slot_code = (mask.long() * (2 ** torch.arange(self.k, device=x.device))).sum(-1)
        order = slot_code.argsort()
        sizes = torch.unique_consecutive(slot_code[order], return_counts=True)[
            1
        ].tolist()
        chunks = order.split(sizes)
        evidence = []
        joint = []
        cm = []
        cv = []
        for ids in chunks:
            # One covariance per unique missing-slot pattern, shared within batch.
            seen = torch.cat(
                [
                    mask.new_zeros(1, self.d),
                    mask[ids[:1]].repeat_interleave(self.d, dim=1),
                    mask.new_zeros(1, 1),
                ],
                1,
            )
            mean = means if self.shift is None else means[ids]
            data = obs[ids]
            part = self.gaussian(data, seen, mean, posterior)
            if posterior:
                lp, m, v = part
                cm.append(m)
                cv.append(v)
            else:
                lp = part
            evidence.append(lp)
            if y is not None:
                full = seen.clone()
                full[:, : self.d] = True
                joint.append(self.gaussian(data, full, mean))
        restore = order.argsort()
        z = torch.cat(evidence)[restore]
        ll = None if y is None else self.tree(torch.cat(joint)[restore], logits)
        if not posterior:
            return ll - self.tree(z, logits)
        # The derivative of log evidence w.r.t. a log leaf density is the
        # posterior probability of reaching that leaf. Detach model parameters.
        with torch.enable_grad():
            q = z.detach().requires_grad_(True)
            loge = self.tree(q, logits.detach())
            weights = torch.autograd.grad(loge.sum(), q)[0]
        rid, block, pos = self.rep_idx, self.target_leaf, self.target_in_leaf
        w = weights[:, rid, block, :].transpose(1, 2).flatten(2)

        def targets(parts):
            a = torch.cat(parts)[restore].transpose(-1, -2)
            return a[:, rid, block, pos, :].transpose(1, 2).flatten(2)

        return Prediction(
            w / w.sum(-1, keepdim=True),
            targets(cm),
            targets(cv),
            None if ll is None else ll - loge.detach(),
        )

    def forward(self, x, mask, g, y):
        return self._partition(x, mask, g, y, False)

    @torch.no_grad()
    def predict(self, x, mask, g, y=None):
        return self._partition(x, mask, g, y, True)


class Neural(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(152, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 66),
        )

    def predict(self, x, mask, g, y=None):
        val = torch.where(mask[..., None], x, 0.0).flatten(1)
        m, s = self.net(torch.cat([val, features(g, mask)], 1)).chunk(2, 1)
        var = (0.05 + F.softplus(s)).square()
        joint = (
            None
            if y is None
            else -0.5 * ((y - m).square() / var + var.log() + LOG2PI).sum(1)
        )
        return Prediction(
            torch.ones_like(m[..., None]), m[..., None], var[..., None], joint
        )

    def forward(self, x, mask, g, y):
        return self.predict(x, mask, g, y).joint


def create(name, seed=0):
    torch.manual_seed(seed)
    if name == "neural":
        return Neural()
    if name == "pc_value_matched":
        return Circuit(name, seed=seed, **MATCHED)
    return Circuit(name, seed=seed)
