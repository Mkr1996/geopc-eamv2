"""Independent small-case enumeration with dense Gaussian conditioning."""

import itertools

import numpy as np
import torch
from scipy.special import logsumexp, softmax

from circuit import VARIANTS, Circuit, create


def dense(m, cov, y):
    if not len(y):
        return 0.0
    e = y - m
    return -0.5 * (
        len(e) * np.log(2 * np.pi)
        + np.linalg.slogdet(cov)[1]
        + e @ np.linalg.solve(cov, e)
    )


def enumerate_small(net, x, mask, g, y):
    """L=4. Enumerate all 128 induced trees for R=C=2. No Woodbury or gradient calls."""
    with torch.no_grad():
        m, raw = net.context(g[None], mask[None])
        means = m[0].numpy()
        raw = raw[0].numpy()
        v = net.factor.numpy()
        s = np.logaddexp(net.raw.numpy(), 0.0) + net.min_sigma
    R, C = net.R, net.C
    inner = softmax(raw[: -R * C * C].reshape(R, 2, C, C * C), axis=-1).reshape(
        R, 2, C, C, C
    )
    top = softmax(raw[-R * C * C :]).reshape(R, C, C)
    joint = []
    evidence = []
    mus = []
    variances = []
    ids = np.r_[np.arange(net.d), net.d + np.flatnonzero(mask.numpy().repeat(net.d))]
    z = np.r_[y.numpy(), x.numpy().ravel()[ids[net.d :] - net.d]]
    d = net.d
    for r in range(R):
        perm = net.idx[r].numpy().flatten()
        order = [np.flatnonzero(perm == i)[0] for i in ids]
        for cs in itertools.product(range(C), repeat=4):
            mu = np.concatenate([means[r, l, c] for l, c in enumerate(cs)])[order]
            cov = np.zeros((4 * net.P, 4 * net.P))
            for l, c in enumerate(cs):
                sl = slice(l * net.P, (l + 1) * net.P)
                f = v[r, l, c]
                cov[sl, sl] = np.diag(s[r, l, c] ** 2) + f @ f.T
            cov = cov[np.ix_(order, order)]
            A = cov[:d, d:] @ np.linalg.inv(cov[d:, d:])
            post = mu[:d] + A @ (z[d:] - mu[d:])
            var = np.diag(cov[:d, :d] - A @ cov[d:, :d])
            for i, j in itertools.product(range(C), repeat=2):
                lp = np.log(
                    top[r, i, j]
                    * inner[r, 0, i, cs[0], cs[1]]
                    * inner[r, 1, j, cs[2], cs[3]]
                )
                evidence.append(lp + dense(mu[d:], cov[d:, d:], z[d:]))
                joint.append(lp + dense(mu, cov, z))
                mus.append(post)
                variances.append(var)
    w = softmax(evidence)
    mean = w @ np.array(mus)
    var = w @ (np.asarray(variances) + (np.asarray(mus) - mean) ** 2)
    return mean, var, logsumexp(joint) - logsumexp(evidence)


def validate(x, g, y, device="cpu"):
    """Use actual training input values in production, diagnostic vectors in tests."""
    torch.manual_seed(1701)
    ids = [0, 16]
    small = (
        Circuit("geopc_geoleaf", d=2, depth=2, reps=2, c=2, rank=2, h=5, seed=11)
        .double()
        .eval()
    )
    with torch.no_grad():
        small.logits.normal_()
        small.factor.normal_(0, 0.28)
    x = torch.as_tensor(x, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.float64)
    g = torch.as_tensor(g, dtype=torch.float64)
    masks = torch.tensor(
        list(itertools.product([False, True], repeat=4)), dtype=torch.bool
    )
    xi = x[0, :, ids].expand(16, -1, -1).clone()
    gi = g[0].expand(16, -1, -1).clone()
    yi = y[0, ids].expand(16, -1).clone()
    p = small.predict(xi, masks, gi, yi)
    a, b = p.moments()
    errs = []
    for i in range(16):
        u, v, ll = enumerate_small(small, xi[i], masks[i], gi[i], yi[i])
        want = np.r_[u, v, ll]
        got = np.r_[a[i].numpy(), b[i].numpy(), p.joint[i].item()]
        np.testing.assert_allclose(got, want, rtol=2e-8, atol=2e-8)
        errs.append(float(np.max(np.abs(got - want))))
    # Every absence pattern must ignore both the padded value and its geometry.
    report = {}
    for name in VARIANTS:
        net = create(name, 19).double().eval()
        n = len(masks)
        xv = x[0].expand(n, -1, -1).clone()
        gv = g[0].expand(n, -1, -1).clone()
        yv = y[0].expand(n, -1)
        p = net.predict(xv, masks, gv, yv)
        xv[~masks] = float("nan")
        gv[~masks] = float("nan")
        q = net.predict(xv, masks, gv)
        for v, w in zip(p[:3], q[:3]):
            torch.testing.assert_close(v, w, rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(p.weight.sum(-1), torch.ones_like(yv))
        assert (p.variance > 0).all() and torch.isfinite(p.joint).all()
        if device == "cuda":
            gpu = net.to(device)
            r = gpu.predict(xv.cuda(), masks.cuda(), gv.cuda(), yv.cuda())
            for v, w in zip((*p.moments(), p.joint), (*r.moments(), r.joint)):
                torch.testing.assert_close(v, w.cpu(), atol=2e-6, rtol=2e-6)
        report[name] = net.counts()
    return {
        "pass": True,
        "enumerated_paths_per_pattern": 128,
        "patterns": 16,
        "max_abs_error": max(errs),
        "counts": report,
        "device": device,
    }
