"""Checks for the per-view readout (scripts/perview_readout.py)."""

import os
import sys

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
pv = pytest.importorskip("perview_readout")
oracle = pytest.importorskip("oracle_ceiling")


def test_block_features_are_block_means_per_view():
    imgs = np.random.default_rng(0).random((2, 3, 32, 32, 3)).astype(np.float32)
    F = pv.block_features(imgs, g=16)
    assert F.shape == (2, 3, 16 * 16 * 3)
    expect = imgs[1, 2, 2:4, 6:8, :].mean(axis=(0, 1))
    assert np.allclose(F[1, 2].reshape(16, 16, 3)[1, 3], expect, atol=1e-6)


@pytest.mark.parametrize("p", [6, 300])
def test_dual_ridge_equals_the_primal_estimator(p):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, p)) * rng.uniform(0.1, 5.0, size=p) + 3.0
    Y = np.stack([X[:, 0] - X[:, 1], rng.normal(size=80)], 1)
    path = pv.RidgePath(X[:60], Y[:60])
    for alpha in (1e-1, 10.0, 1e3):
        assert np.allclose(path.predict(X[60:], alpha),
                           oracle.ridge_fit_predict(X[:60], Y[:60], X[60:], alpha=alpha),
                           atol=1e-6)


def test_nested_matches_the_single_target_readout():
    diag = pytest.importorskip("z_readout_alpha")
    rng = np.random.default_rng(2)
    X = rng.normal(size=(150, 8))
    y = X[:, 0] - 0.5 * X[:, 3] + rng.normal(size=150)
    grid = (1e-1, 1.0, 10.0, 1e2)
    out = pv.nested(X, y[:, None], grid=grid)
    r2, picks = diag.nested_grid(X, y, alphas=grid)
    assert out["r2"][0] == pytest.approx(r2, abs=1e-8)
    assert [p[0] for p in out["picks"]] == picks
    assert out["best_of_grid"][0] >= out["r2"][0] - 1e-12


def test_log_density_changes_only_the_density_axis():
    E = np.array([[50 / 8000, 0.4, 0.9], [1.0, 0.2, 0.1]])
    out = pv.log_density(E)
    assert out[:, 0] == pytest.approx([np.log(50 / 8000), 0.0])
    assert np.array_equal(out[:, 1:], E[:, 1:]) and E[0, 0] == 50 / 8000
    with pytest.raises(ValueError):
        pv.log_density(np.array([[0.0, 0.1, 0.1]]))


def test_readout_sets():
    F = np.zeros((4, 16, 5))
    sets = pv.readout_sets(F)
    assert len(sets) == 18
    assert sets["view 3"].shape == (4, 5) and sets["mean"].shape == (4, 5)
    assert sets["concat"].shape == (4, 80)


def test_summarize_keeps_per_seed_r2_and_folds_depend_only_on_n():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 5))
    E = np.stack([X[:, 0] + 0.3 * rng.normal(size=60), rng.normal(size=60)], 1)
    grid = (1e-1, 1.0, 10.0)
    out = pv.summarize(X, E, ("a", "b"), seeds=3, grid=grid)
    for s in range(3):
        assert out["r2_per_seed"]["a"][s] == pytest.approx(
            pv.nested(X, E, grid=grid, seed=s)["r2"][0], abs=1e-12)
    assert out["r2"]["a"] == pytest.approx(np.mean(out["r2_per_seed"]["a"]), abs=1e-12)
    assert out["r2_range"]["b"] == [min(out["r2_per_seed"]["b"]), max(out["r2_per_seed"]["b"])]
    assert len(out["picks"]) == 3 * 5
    # Paired comparison: a second world with the same rows gets the same folds, so
    # identical features give identical per-seed R^2 whatever the other world's data.
    twin = pv.summarize(X.copy(), E.copy(), ("a", "b"), seeds=3, grid=grid)
    assert twin["r2_per_seed"] == out["r2_per_seed"]
