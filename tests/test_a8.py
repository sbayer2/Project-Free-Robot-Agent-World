"""A8 grading (docs/UNITY_INTERIOR.md): A7's rule plus the stuck-fraction gate."""
import os
import sys

import pytest

pytest.importorskip("scipy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
V = pytest.importorskip("a8_verdicts")


def rep(gains, pr=30.0):
    return {"runs": {f"r/X_s{i}": {"heldout_gain": g, "friction_nested": 0.9,
                                   "log_density_nested": 0.9, "latent_pr": pr,
                                   "nonfinite": False} for i, g in enumerate(gains)}}


def test_null_when_equal():
    g = [8.5 + 0.05 * (i % 5) for i in range(10)]
    assert V.grade({"U": rep(g), "B": rep(g)})["primary"]["verdict"] == "NULL"


def test_two_stuck_allowed_three_withheld():
    g = [8.5 + 0.05 * (i % 5) for i in range(10)]
    two = [0.9, 1.1] + g[2:]
    assert V.grade({"U": rep(two), "B": rep(g)})["primary"]["verdict"] != "WITHHELD"
    three = [0.9, 1.1, 1.2] + g[3:]
    r = V.grade({"U": rep(three), "B": rep(g)})["primary"]
    assert r["verdict"] == "WITHHELD" and "STUCK U: 3 > 2" in r["withheld_by"]
