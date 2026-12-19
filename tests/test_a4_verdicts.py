"""A4 grading rules (docs/HOLDOUT_KIND.md §5), on synthetic reports."""
import os
import sys

import pytest

pytest.importorskip("scipy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
A = pytest.importorskip("a4_verdicts")


def rep(gain, fr, n, pr=30.0):
    jit = [0.002 * ((i % 5) - 2) for i in range(n)]
    return {"runs": {f"s{i}": {"heldout_gain": gain + j, "friction_nested": fr,
                               "log_density_nested": fr, "latent_pr": pr, "nonfinite": False}
                     for i, j in enumerate(jit)}}


def reps(g_mj, g_cy, ctrl=-0.01, pr=30.0):
    return {"T-mj": rep(g_mj, 0.4, 20), "T-cy": rep(g_cy, 0.85, 20, pr),
            "C-mj": rep(1.03, ctrl, 5), "C-cy": rep(1.03, ctrl, 5)}


def test_classify():
    assert A.classify(0.03, 3.0) == "CY_HIGHER"
    assert A.classify(-0.03, -3.0) == "MJ_HIGHER"
    assert A.classify(0.005, 1.0) == "NULL"
    assert A.classify(0.015, 9.0) == "INCONCLUSIVE"


def test_gap_closes_or_not():
    r = A.grade(reps(1.04, 1.08))
    h = r["H1 held-out gain, Cycles minus MuJoCo"]
    assert h["verdict"] == "CY_HIGHER" and h["a3_gap_closes"] and r["gates"]["G3"]["pass"]
    h = A.grade(reps(1.04, 1.00))["H1 held-out gain, Cycles minus MuJoCo"]
    assert h["verdict"] == "MJ_HIGHER" and h["a3_gap_closes"] is False


def test_withheld():
    h = A.grade(reps(1.04, 1.08, pr=4.0))["H1 held-out gain, Cycles minus MuJoCo"]
    assert h["verdict"] == "WITHHELD" and h["would_be"] == "CY_HIGHER"
    h = A.grade(reps(1.04, 1.08, ctrl=0.3))["H1 held-out gain, Cycles minus MuJoCo"]
    assert h["verdict"] == "WITHHELD"
