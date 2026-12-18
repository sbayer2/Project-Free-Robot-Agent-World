"""A3 grading rules (docs/CYCLES_TRAINED.md §5), on synthetic reports."""
import os
import sys

import pytest

pytest.importorskip("scipy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
A = pytest.importorskip("a3_verdicts")


def rep(vals, ld=None, pr=30.0, gain=1.0):
    ld = vals if ld is None else ld
    return {"runs": {f"s{i}": {"friction_nested": f, "log_density_nested": d,
                               "latent_pr": pr, "nonfinite": False, "heldout_gain": gain}
                     for i, (f, d) in enumerate(zip(vals, ld, strict=True))}}


def reps(mj, cy, ctrl=-0.01, pr_cy=30.0):
    jit = [0.01 * ((i % 5) - 2) for i in range(20)]
    return {"T-mj": rep([mj + j for j in jit]), "T-cy": rep([cy + j for j in jit], pr=pr_cy),
            "C-mj": rep([ctrl] * 5), "C-cy": rep([ctrl] * 5)}


def test_classify_rules():
    assert A.classify(0.12, 3.0) == "RISES"
    assert A.classify(0.12, 2.0) == "INCONCLUSIVE"
    assert A.classify(-0.12, -3.0) == "FALLS"
    assert A.classify(0.04, 0.5) == "NULL"
    assert A.classify(0.07, 5.0) == "INCONCLUSIVE"


def test_rises_and_g3():
    r = A.grade(reps(0.42, 0.70))
    assert r["hypotheses"]["H1 friction"]["verdict"] == "RISES"
    assert r["gates"]["G3"]["pass"]


def test_null_and_g3_fail():
    r = A.grade(reps(0.60, 0.61))
    assert r["hypotheses"]["H2 log density"]["verdict"] == "NULL"
    assert not r["gates"]["G3"]["pass"]  # 0.60 is outside 0.421 +- 0.10


def test_g1_failure_withholds():
    r = A.grade(reps(0.42, 0.70, pr_cy=5.0))
    h = r["hypotheses"]["H1 friction"]
    assert h["verdict"] == "WITHHELD" and h["would_be"] == "RISES"


def test_g2_ctrl_leak_withholds():
    r = A.grade(reps(0.42, 0.70, ctrl=0.2))
    assert r["hypotheses"]["H1 friction"]["verdict"] == "WITHHELD"
