"""All inputs to this suite are diagnostics or artificial archives."""

import csv
import zipfile

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import multivariate_normal

import baselines
import checks
import circuit
import scoring
import training
from balance import check
from data import Archive
from experiment import run, verify_freeze
from tests.fixture import fake
from utils import load, select, sha

torch.set_num_threads(1)


def data(n=20):
    rng = np.random.default_rng(920)
    theta = rng.uniform(0, 0.4, (n, 4))
    phi = rng.uniform(-np.pi, np.pi, (n, 4))
    g = np.stack(
        [
            6371.0088 * theta,
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta),
        ],
        -1,
    )
    mask = rng.random((n, 4)) > 0.3
    mask[0] = True
    mask[1] = False
    return dict(
        x=rng.normal(size=(n, 4, 33)),
        y=rng.normal(size=(n, 33)),
        g=g,
        mask=mask,
        center=rng.normal(size=(n, 33)),
    )


def test_enumeration():
    a = data()
    r = checks.validate(a["x"], a["g"], a["y"])
    assert r["patterns"] == 16 and r["max_abs_error"] < 1.0e-9
    assert [r["counts"][n]["conditioning_params"] for n in circuit.VARIANTS] == [
        0,
        820864,
        830528,
        0,
    ]
    assert r["counts"]["pc_value_matched"]["circuit_params"] == 860160
    assert all(
        s["circuit_params"] == 44800 and s["sum_and_leaf_nodes"] == 449
        for n, s in r["counts"].items()
        if n != "pc_value_matched"
    )


def test_value_only_and_leaves():
    a = data()
    x, mask, g, y = training.tensors(a, np.ones(33))
    for name in circuit.VARIANTS:
        net = circuit.create(name)
        a1 = net.predict(x, mask, g)
        a2 = net.predict(x, mask, torch.zeros_like(g), y)
        if name in ("pc_value", "pc_value_matched"):
            for p, q in zip(a1[:3], a2[:3]):
                torch.testing.assert_close(p, q, rtol=0.0, atol=0.0)
        else:
            assert not torch.equal(a1.weight, a2.weight)
        if name == "geopc_geoleaf":
            assert not torch.equal(a1.mean, a2.mean)
        else:
            torch.testing.assert_close(a1.mean, a2.mean)
        torch.testing.assert_close(net(x, mask, g, y), net.predict(x, mask, g, y).joint)


def test_oi_dense():
    a = data()
    st = baselines.fit(a, np.ones(33))
    for name in ("oi_joint", "oi_independent"):
        pred = baselines.predict(name, a, st)
        B = st["cov"] if name == "oi_joint" else np.diag(np.diag(st["cov"]))
        for j in range(5):
            mask = a["mask"][j]
            x = a["x"][j, mask].ravel()
            loc = a["g"][j, mask, 1:]
            dist = 6371.0088 * np.arccos(np.clip(loc @ loc.T, -1, 1))
            np.fill_diagonal(dist, 0.0)
            A = np.kron(np.exp(-dist / st["length"]), B) + np.eye(len(x)) * st["nugget"]
            C = np.kron(np.exp(-a["g"][j, mask, 0] / st["length"]), B)
            mu = C @ np.linalg.solve(A, x)
            cov = B - C @ np.linalg.solve(A, C.T)
            np.testing.assert_allclose(mu, pred.mean[j, :, 0], atol=1.0e-8)
            np.testing.assert_allclose(
                np.diag(cov), pred.variance[j, :, 0], atol=1.0e-8
            )
            ll = multivariate_normal.logpdf(a["y"][j], mean=mu, cov=cov)
            np.testing.assert_allclose(pred.joint[j], ll, atol=1.0e-7)


def test_crps_and_intervals():
    w = np.array([[[0.3, 0.7]]])
    m = np.array([[[-0.4, 0.6]]])
    s = np.array([[[0.2, 1.2]]])
    y = np.array([[0.1]])

    def cdf(v):
        return (w * ndtr((v - m) / s)).sum()

    val = (
        quad(lambda x: cdf(x) ** 2, -np.inf, 0.1)[0]
        + quad(lambda x: (1 - cdf(x)) ** 2, 0.1, np.inf)[0]
    )
    np.testing.assert_allclose(scoring.crps(w, m, s, y), val, rtol=1.0e-9)
    for q, x in zip(scoring.PROBS, scoring.intervals(w, m, s)[0, 0]):
        assert abs(cdf(x) - q) < 2.0e-7
    np.testing.assert_allclose(
        scoring.crps(w * 0 + np.array([[[1.0, 0.0]]]), m, s, y),
        scoring.crps(np.ones((1, 1, 1)), m[..., :1], s[..., :1], y),
    )


def test_transform_and_density():
    shape = (2, 33, 1)
    p = circuit.Prediction(np.ones(shape), np.zeros(shape), np.ones(shape), np.zeros(2))
    a = dict(center=np.zeros((2, 33)), y=np.zeros((2, 33)))
    mu = np.zeros(33)
    mu[24:32] = -10
    b = scoring.evaluate(p, a, np.full(33, 2.0), mu, np.full(33, 0.5))
    np.testing.assert_allclose(b["joint_nll_per_dim_z"], np.log(2))
    np.testing.assert_allclose(b["mean_physical"][:, 24:32], np.exp(-9.5) - 1.0e-6)
    assert (b["bounds_z"][..., 0] < b["bounds_z"][..., 1]).all()


def test_protected_splits_and_corruption(tmp_path):
    base = fake(tmp_path / "base")
    a = Archive(base, tmp_path / "output", fixture=True)
    with pytest.raises(ValueError, match="freeze"):
        a.table("test", 100)
    assert not a.out.exists()
    a.climatology()
    assert np.allclose(a.clim[11, :], a.clim[8, :])
    assert not (a.out / "heldout_masks").exists()
    b = base / a.masks["blocks"][0]["path"]
    with b.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="checksum"):
        a.table("train", 10)


def test_checkpoint_recovery(tmp_path):
    hp = training.DEFAULT | dict(batch=9, epochs=2)
    args = ("pc_value", "pc_value", data(), data(6), np.ones(33), hp, "t")
    training.train(tmp_path, *args)
    filename = tmp_path / "models/pc_value.pt"
    expected = training.model(filename).state_dict()
    filename.unlink()
    (tmp_path / "checkpoints/pc_value/epoch-002.pt").write_bytes(b"corrupt")
    training.train(tmp_path, *args)
    restored = training.model(filename).state_dict()
    for k, v in expected.items():
        torch.testing.assert_close(restored[k], v, rtol=0.0, atol=0.0)


def test_regional_mixture(tmp_path):
    a = Archive(fake(tmp_path / "b"), tmp_path / "o", world=True, fixture=True)
    v = a.table("validation", 11)
    r = training.routes(a)
    assert set(v["region"]) == set(range(12))
    assert not np.any(v["anchor"] == v["col"][:, None])
    a0 = select(v, slice(0, 60))
    experts = {i: circuit.create("geopc_geoleaf", seed=i) for i in range(12)}
    w = training.dispatch(experts, a0, np.ones(33), r, training.DEFAULT, True)
    p = training.dispatch(experts, a0, np.ones(33), r, training.DEFAULT, False)
    np.testing.assert_allclose(w.weight.sum(-1), 1.0, rtol=5e-6)
    assert np.any(w.weight[..., 32:] > 0)
    outside = np.sort(r[a0["col"]], axis=1)[:, 1] > 1000.0
    np.testing.assert_allclose(w.joint[outside], p.joint[outside], atol=2.0e-4)
    assert np.isfinite(w.joint).all()


def test_end_to_end(tmp_path):
    base = fake(tmp_path / "base")
    out = tmp_path / "results"
    kw = dict(
        fixture=True,
        hp=training.DEFAULT | dict(train=32, validation=24, batch=16, epochs=1),
        workers=1,
    )
    run(base, out, validation_only=True, **kw)
    assert not (out / "heldout_masks").exists() and not (out / "frozen.json").exists()
    path = run(base, out, **kw)
    from review import review

    assert review(path)["stage"] == "COMPLETE"
    assert load(out / "status.json")["total_test_rows_per_method"] == 180
    frozen = verify_freeze(out)
    assert len(frozen["seeds"]) == 5
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and "metrics/primary.csv" in z.namelist()
        assert not any(n.endswith((".pt", ".npz")) for n in z.namelist())
    with open(out / "metrics/primary.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10 * len(training.METHODS) and {r["method"] for r in rows} == set(training.METHODS)
    assert all(
        int(r["seeds"]) == 5 and np.isfinite(float(r["crps_z_mean"])) for r in rows
    )
    original = sha(out / "metrics/test_summary.csv")
    pp = next((out / "predictions/r08/geopc").glob("s100*.npz"))
    pp.write_bytes(b"corrupt")
    run(base, out, **kw)
    assert original == sha(out / "metrics/test_summary.csv") and pp.stat().st_size > 7
    (out / "models/neural.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="frozen model"):
        run(base, out, **kw)


def test_budget():
    text = "Project Charged(user) Allocated(user) Charged Allocated\np0000 12.3 176.8 89.7 176.8"
    check(text, "p0000", 180)
    with pytest.raises(ValueError):
        check(text, "p0000", 6000)
    with pytest.raises(ValueError):
        check(text, "p0000_g", 1)
