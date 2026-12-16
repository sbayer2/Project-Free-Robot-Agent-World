"""Rule tests for the A2 verdicts (docs/RENDERER_ROBUSTNESS.md §5)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import a2_verdicts as av  # noqa: E402

GATES_OK = {"G-repro": True, "G-complete": True, "G-rig": True}


def _world(friction, density, ctrl=False):
    per = {"friction": friction, "density": density, "restitution": [0.9, 0.9, 0.9]}
    mean = {k: sum(v) / len(v) for k, v in per.items()}
    if ctrl:
        mean = {k: -0.01 for k in per}
    return {"concat": {"r2": mean, "r2_per_seed": per}, "mean": {"r2": mean}}


def _report(block, loud_cy_shift=(0.0, 0.0), ctrl_cy=None, scale="log"):
    mj = ([0.62, 0.63, 0.61], [0.52, 0.53, 0.51])
    cy = tuple([x + s for x in v] for v, s in zip(mj, loud_cy_shift, strict=True))
    ctrl = _world([0.0] * 3, [0.0] * 3, ctrl=True)
    worlds = {"data/pm_f31fix_loud_cam": _world(*mj),
              "data/pm_f31fix_loud_cam_cyR1": _world(*cy),
              "/abs/data/pm_f31fix_ctrl_cam/": ctrl,
              "data/pm_f31fix_ctrl_cam_cyR1": ctrl_cy or ctrl}
    return {"block": block, "density_scale": scale, "worlds": worlds}


@pytest.mark.parametrize("diffs,want", [
    ([0.0, 0.05, -0.10], "ROBUST"),          # the bar itself is inside
    ([0.11, 0.2, 0.15], "DEPENDENT up"),
    ([-0.11, -0.3, -0.12], "DEPENDENT down"),
    ([0.09, 0.12, 0.15], "BORDERLINE"),      # straddles the bar
    ([0.2, -0.2, 0.2], "BORDERLINE"),        # all outside, mixed signs
])
def test_classify(diffs, want):
    assert av.classify(diffs) == want


def test_overall_combinations():
    assert av.overall({"a": "ROBUST", "b": "ROBUST"}) == "ROBUST"
    assert av.overall({"a": "ROBUST", "b": "BORDERLINE"}) == "BORDERLINE"
    assert av.overall({"a": "BORDERLINE", "b": "DEPENDENT down"}) == "DEPENDENT"


def test_grade_robust_and_paired_differences():
    res = av.grade([_report(8), _report(16, (0.02, -0.03))], GATES_OK)
    assert res["overall"] == "ROBUST" and res["failed_gates"] == []
    assert res["readouts"]["D16"]["d"] == pytest.approx([-0.03] * 3)
    assert res["readouts"]["F8"]["d"] == pytest.approx([0.0] * 3)


def test_grade_one_dependent_readout_makes_overall_dependent():
    res = av.grade([_report(8), _report(16, (0.0, 0.25))], GATES_OK)
    assert res["readouts"]["D16"]["verdict"] == "DEPENDENT up"
    assert res["readouts"]["F16"]["verdict"] == "ROBUST"
    assert res["overall"] == "DEPENDENT"


def test_ctrl_leak_withholds():
    leak = _world([0.0] * 3, [0.0] * 3)
    leak["concat"]["r2"]["friction"] = 0.12
    res = av.grade([_report(8, ctrl_cy=leak), _report(16)], GATES_OK)
    assert res["gates"]["G-ctrl"] is False
    assert res["overall"] == "WITHHELD" and res["graded_overall"] == "ROBUST"


@pytest.mark.parametrize("gates", [{}, {**GATES_OK, "G-repro": False},
                                   {"G-repro": True, "G-complete": True}])
def test_missing_or_failed_apparatus_gate_withholds(gates):
    res = av.grade([_report(8), _report(16)], gates)
    assert res["overall"] == "WITHHELD" and res["failed_gates"]


def test_requires_log_density_and_one_json_per_block():
    with pytest.raises(ValueError, match="log"):
        av.grade([_report(8, scale="linear"), _report(16)], GATES_OK)
    with pytest.raises(ValueError, match="two readout"):
        av.grade([_report(8), _report(8)], GATES_OK)


def test_ambiguous_or_missing_world_is_an_error():
    rep = _report(16)
    rep["worlds"]["other/pm_f31fix_loud_cam"] = rep["worlds"]["data/pm_f31fix_loud_cam"]
    with pytest.raises(KeyError):
        av.grade([_report(8), rep], GATES_OK)
    rep = _report(16)
    del rep["worlds"]["data/pm_f31fix_loud_cam_cyR1"]
    with pytest.raises(KeyError):
        av.grade([_report(8), rep], GATES_OK)
