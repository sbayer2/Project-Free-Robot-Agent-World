"""A7 (docs/UNITY_REFLIGHT.md): the fresh two-sided +-20 % rule and the probe-fix helpers."""
import math
import os
import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
V = pytest.importorskip("a7_verdicts")
U = pytest.importorskip("a7_unity")


def test_rule_is_two_sided_and_symmetric():
    d = V.DELTA
    assert math.isclose(d, math.log(1.2))
    assert V.classify(+0.3, +3.0, 0.2, 0.4) == "POSITIVE"
    assert V.classify(-0.3, -3.0, -0.4, -0.2) == "NEGATIVE"
    assert V.classify(+0.01, 0.2, -0.1, 0.12) == "NULL"
    assert V.classify(-0.15, -2.0, -0.28, -0.02) == "INCONCLUSIVE"
    assert V.classify(+0.3, +2.0, -0.05, 0.65) == "INCONCLUSIVE"  # bar met, t not


def test_arm_rule_on_ratio_scale():
    joint = [9.0 * (1 + 0.01 * k) for k in range(22)]
    behav = [7.0 * (1 + 0.01 * k) for k in range(22)]
    r = V.arm_rule(joint, behav)
    assert r["verdict"] == "POSITIVE" and r["rel_advantage"] > 0.2
    r = V.arm_rule(behav, joint)
    assert r["verdict"] == "NEGATIVE"
    r = V.arm_rule(joint, [x * 1.01 for x in joint])
    assert r["verdict"] == "NULL"


def test_clip_bounds_outliers_only():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(500, 4))
    z[0, 0] = 40.0
    c = U.clip(z)
    sd = z.std(0)
    assert c[0, 0] <= z[:, 0].mean() + U.CLIP_SD * sd[0] + 1e-9
    assert np.allclose(c[1:, 1:], z[1:, 1:])


def test_escape_filter():
    paths = ["r/U-loud_s20/model.safetensors", "r/U-loud_s21/model.safetensors"]
    assert U.escaped(paths, {"U-loud_s20": 5.0, "U-loud_s21": 1.2}) == paths[:1]
