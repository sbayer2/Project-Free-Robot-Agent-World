"""A6 grading (docs/BUDGET_UNITY.md): the budget x data rules and the escape filter."""
import os
import sys

import pytest

pytest.importorskip("scipy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
V = pytest.importorskip("a6_verdicts")
U = pytest.importorskip("a6_unity")


def rep(gain, n=10, fr=0.85, pr=30.0):
    return {"runs": {f"runs/a6/X_s{10 + i}": {
        "heldout_gain": gain + 0.01 * ((i % 5) - 2), "friction_nested": fr,
        "log_density_nested": fr, "latent_pr": pr, "nonfinite": False} for i in range(n)}}


def reps(**over):
    base = {"P471e50": rep(0.5), "P471e200": rep(5.7), "P1876e50": rep(6.6),
            "P1876e200": rep(7.0), "M471e200": rep(0.77, fr=0.3),
            "M1876e200": rep(0.78, fr=0.3),
            "C471e200": rep(1.0, n=5, fr=-0.01)}
    base.update(over)
    return base


def test_hypotheses_and_escape_counts():
    r = V.grade(reps())
    h = r["hypotheses"]
    assert h["H1 budget at 471 scenes"]["verdict"] == "RISES"
    assert h["H3 equal steps (471x200 minus 1876x50)"]["verdict"] == "FALLS"
    assert h["H5 renderer at 471x200 (Cycles minus MuJoCo)"]["verdict"] == "RISES"
    assert r["cells"]["P471e50"]["escaped"] == 0 and r["cells"]["P471e200"]["escaped"] == 10


def test_ctrl_leak_withholds_everything():
    r = V.grade(reps(C471e200=rep(1.0, n=5, fr=0.3)))
    assert all(w["verdict"] == "WITHHELD" for w in r["hypotheses"].values())


def test_escape_filter_uses_own_split_gain():
    paths = ["runs/a6/U-loud_s10/model.safetensors", "runs/a6/U-loud_s11/model.safetensors"]
    gains = {"U-loud_s10": 6.0, "U-loud_s11": 0.6}
    assert U.escaped(paths, gains) == paths[:1]
    assert U.ESCAPE == V.ESCAPE == 1.5
