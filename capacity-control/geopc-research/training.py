"""Deterministic sampling, restartable fitting and shared prediction routines."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.special import logsumexp

import baselines
import geometry as geo
from circuit import Prediction, create
from utils import atomic, commit, key, require, save, select, valid

LEARNED = ("pc_value", "geopc", "geopc_geoleaf", "neural", "pc_value_matched")
METHODS = baselines.STAT + LEARNED
EXPERTS = ("regional_nearest", "regional_mixture")
DEFAULT = dict(
    train=6000,
    validation=1500,
    batch=256,
    epochs=8,
    patience=3,
    lr=0.01,
    wd=0.00001,
    dropout=0.15,
    seed=0,
    overlap_km=1000.0,
    tau=4.0,
)


def subset(a, n, seed):
    # A single time/target permutation per split, shared by all methods.
    i = np.random.default_rng(seed).permutation(len(a["y"]))[:n]
    return select(a, i), i


def tensors(a, scale, device="cpu"):
    return tuple(
        torch.as_tensor(v, device=device, dtype=torch.bool if j == 1 else torch.float32)
        for j, v in enumerate([a["x"] / scale, a["mask"], a["g"], a["y"] / scale])
    )


def snapshot(path, obj, token):
    atomic(path, lambda f: torch.save(obj, f), True)
    commit(path, token)


def restore(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def model(path):
    state = restore(path)
    net = create(state["variant"], state["seed"])
    net.load_state_dict(state["best"], strict=True)
    return net.eval()


def loss(net, x, mask, g, y):
    return -net(x, mask, g, y).double().mean() / y.shape[1]


def train(out, label, variant, train_data, val_data, scale, hp, token):
    """Each epoch has an independent checkpoint. Retain two for crash recovery."""
    path = out / "models" / f"{label}.pt"
    tok = key([label, token])
    summary = out / "history" / f"{label}.json"
    if valid(path, tok) and valid(summary, tok):
        print("Using completed fit", label, flush=True)
        return
    seed = hp["seed"]
    net = create(variant, seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    saved = out / "checkpoints" / label
    saved.mkdir(exist_ok=True, parents=True)
    state = dict(history=[], epoch=0, stale=0, best_val=float("inf"), best_epoch=0)
    for cp in sorted(saved.glob("epoch-*.pt"), reverse=True):
        if valid(cp, tok):
            state = restore(cp)
            net.load_state_dict(state["net"])
            optimizer.load_state_dict(state["optimizer"])
            print("Resume", label, state["epoch"], flush=True)
            break
    x, mask, g, y = tensors(train_data, scale)
    v = tensors(val_data, scale)
    batch = hp["batch"]
    require(len(y) > 0 and len(v[0]) > 0, "Empty fit or validation partition")
    while state["epoch"] < hp["epochs"] and state["stale"] < hp["patience"]:
        start = time.perf_counter()
        epoch = state["epoch"] + 1
        rng = torch.Generator().manual_seed(5000 + seed + epoch)
        perm = torch.randperm(len(y), generator=rng)
        observed = mask & (torch.rand(mask.shape, generator=rng) >= hp["dropout"])
        net.train()
        total = 0.0
        for i in perm.split(batch):
            optimizer.zero_grad(set_to_none=True)
            val = loss(net, x[i], observed[i], g[i], y[i])
            require(bool(torch.isfinite(val)), "Nonfinite fit loss")
            val.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 5.0, error_if_nonfinite=True
            )
            optimizer.step()
            total += val.item() * len(i)
        net.eval()
        with torch.no_grad():
            value = sum(
                loss(net, *(t[i] for t in v)).item() * len(i)
                for i in torch.arange(len(v[0])).split(batch)
            ) / len(v[0])
        require(np.isfinite(value), "Nonfinite validation score")
        row = dict(
            epoch=epoch,
            train_nll=total / len(y),
            validation_nll=value,
            seconds=time.perf_counter() - start,
        )
        state["history"].append(row)
        if value < state["best_val"]:
            state.update(
                best={k: t.detach().clone() for k, t in net.state_dict().items()},
                best_epoch=epoch,
                best_val=value,
                stale=0,
            )
        else:
            state["stale"] += 1
        state.update(
            epoch=epoch, net=net.state_dict(), optimizer=optimizer.state_dict()
        )
        cp = saved / f"epoch-{epoch:03d}.pt"
        snapshot(cp, state, tok)
        for prev in sorted(saved.glob("epoch-*.pt"))[:-2]:
            prev.unlink(missing_ok=True)
            Path(str(prev) + ".check").unlink(missing_ok=True)
        print(label, row, flush=True)
    snapshot(
        path,
        dict(variant=variant, seed=seed, best=state["best"], epoch=state["best_epoch"]),
        tok,
    )
    save(
        summary,
        dict(
            variant=variant,
            label=label,
            train=len(y),
            validation=len(v[0]),
            likelihood_space="scaled anomalies per target dimension",
            best_epoch=state["best_epoch"],
            history=state["history"],
        ),
    )
    commit(summary, tok)


@torch.no_grad()
def learned(net, a, scale, batch=128, device="cpu"):
    xt = tensors(a, scale, device)
    pieces = []
    for i in range(0, len(a["y"]), batch):
        p = net.predict(*(v[i : i + batch] for v in xt))
        pieces.append([v.detach().cpu().numpy() for v in p])
    return Prediction(*(np.concatenate(z) for z in zip(*pieces)))


def routes(archive):
    """Distance in km to closest actual grid site in each of the 12 core regions."""
    d = []
    for pool in archive.pools:
        require(len(pool) > 0, "Empty geographic core")
        r = cKDTree(archive.points[pool]).query(archive.points)[0]
        d.append(2 * geo.EARTH * np.arcsin(np.minimum(1.0, r / 2)))
    d = np.stack(d, 1)
    require(np.array_equal(d.argmin(1), archive.reg), "Regional ownership failure")
    return d


def dispatch(models, a, scale, route, hp, mix):
    # Compute each needed expert once. Blend whole distributions on the two
    # nearest supports in the halo. Outside it all mass goes to the core expert.
    dist = route[a["col"]]
    owner = np.argsort(dist, axis=1)[:, :2]
    gate = np.ones((len(owner), 1))
    if mix:
        d = np.take_along_axis(dist, owner, axis=1)
        gate = np.where(
            d <= hp["overlap_km"], np.exp(-hp["tau"] * d / hp["overlap_km"]), 0.0
        )
        gate /= gate.sum(1, keepdims=True)
    else:
        owner = owner[:, :1]
    result = None
    joint = np.full(gate.shape, -np.inf)
    for region in np.unique(owner[gate > 0]):
        ids, place = np.where((owner == region) & (gate > 0))
        p = learned(models[int(region)], select(a, ids), scale)
        if result is None:
            shape = (len(gate), gate.shape[1], *p.weight.shape[1:])
            result = [np.zeros(shape), np.zeros(shape), np.ones(shape)]
        result[0][ids, place] = p.weight * gate[ids, place, None, None]
        result[1][ids, place] = p.mean
        result[2][ids, place] = p.variance
        joint[ids, place] = p.joint + np.log(gate[ids, place])
    return Prediction(
        *(x.transpose(0, 2, 1, 3).reshape(len(gate), 33, -1) for x in result),
        logsumexp(joint, axis=1),
    )


def forecast(name, models, stat, a, route=None, hp=DEFAULT):
    if name in baselines.STAT:
        return baselines.predict(name, a, stat)
    if name in LEARNED:
        return learned(models[name], a, stat["scale"])
    if name in EXPERTS:
        return dispatch(models, a, stat["scale"], route, hp, name == EXPERTS[1])
    raise ValueError(name)
