"""A5: subset-world labelling and grading rules (docs/DATA_SCALING.md)."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
S = pytest.importorskip("a5_subset_world")

INSIDE = {"density": 0.5, "friction": 0.6, "restitution": 0.7}
OUTSIDE = {"density": 0.5, "friction": 0.2, "restitution": 0.7}


def test_label_test_pool_only_original_512():
    assert S.label(10, INSIDE, "box") == "test"
    assert S.label(600, INSIDE, "box") is None
    assert S.label(600, OUTSIDE, "box") == "train"


def test_build_levels(tmp_path):
    src = tmp_path / "src"
    scenes = []
    for i, n in [(0, INSIDE), (1, OUTSIDE), (512, INSIDE), (513, OUTSIDE)]:
        sid = f"train_{i:06d}"
        os.makedirs(src / sid / "renders")
        (src / sid / "renders" / "v.png").write_bytes(b"x")
        json.dump({"split": "train", "physics": {"normalized": n}},
                  open(src / sid / "sample.json", "w"))
        scenes.append({"scene_id": sid, "split": "train", "shape": "box"})
    json.dump({"scenes": scenes}, open(src / "manifest.json", "w"))
    s1 = S.build(str(src), str(tmp_path / "L1"), 512)
    assert (s1["n_train"], s1["n_test"], s1["n_dropped_interior"]) == (1, 1, 0)
    s2 = S.build(str(src), str(tmp_path / "L2"), 1024)
    assert (s2["n_train"], s2["n_test"], s2["n_dropped_interior"]) == (2, 1, 1)
    assert not (tmp_path / "L2" / "train_000512").exists()
    assert (tmp_path / "L2" / "train_000513" / "renders").is_symlink()


def _rep(gain, fr, n, pr=30.0):
    return {"runs": {f"s{i}": {"heldout_gain": gain + 0.002 * ((i % 5) - 2),
                               "friction_nested": fr, "log_density_nested": fr,
                               "latent_pr": pr, "nonfinite": False} for i in range(n)}}


def _reps(cy_l3, pr=30.0):
    r = {f"mj_{lv}": _rep(0.63, 0.4, 10) for lv in ("L1", "L2", "L3")}
    r.update({"cy_L1": _rep(0.50, 0.85, 10), "cy_L2": _rep(0.55, 0.85, 10),
              "cy_L3": _rep(cy_l3, 0.85, 10, pr), "ctrl_L3": _rep(1.0, -0.01, 5)})
    return r


def test_grade_rules():
    pytest.importorskip("scipy")
    V = pytest.importorskip("a5_verdicts")
    r = V.grade(_reps(0.70), True)
    assert r["hypotheses"]["H1 Cycles, L3 minus L1"]["verdict"] == "RISES"
    assert r["hypotheses"]["H2 MuJoCo, L3 minus L1"]["verdict"] == "NULL"
    assert r["gates"]["G3"]["pass"]
    assert V.grade(_reps(0.70), False)["hypotheses"]["H1 Cycles, L3 minus L1"]["verdict"] \
        == "WITHHELD"
    assert V.grade(_reps(0.70, pr=3.0), True)["hypotheses"]["H1 Cycles, L3 minus L1"][
        "verdict"] == "WITHHELD"
    assert V.classify(0.03, 9.0) == "INCONCLUSIVE"
