"""A2 verdicts: apply the gates and §5 rules of docs/RENDERER_ROBUSTNESS.md.

Reads the perview_readout JSONs (log density, one per block grid) that hold the
stored MuJoCo worlds and the Blender R1 worlds, plus the apparatus gates recorded
on the Mac, and grades:

- per primary readout r (F8, F16, D8, D16; 16 views concatenated) and fold seed s,
  d(r, s) = R2(Blender R1) - R2(MuJoCo) on identical folds;
  ROBUST if |d| <= 0.10 for every seed, DEPENDENT (up/down) if |d| > 0.10 for every
  seed with one sign, otherwise BORDERLINE;
- overall: ROBUST if all four are ROBUST, DEPENDENT if any is DEPENDENT, otherwise
  BORDERLINE; WITHHELD if any gate fails or is not recorded.

    python scripts/a2_verdicts.py --readouts runs/a2/perview_b8_log.json \
        runs/a2/perview_b16_log.json --gates runs/a2/gates.json --out runs/a2/verdicts.json

gates.json records the Mac-side gates as booleans: {"G-repro": true,
"G-complete": true, "G-rig": true}. G-ctrl is computed here from the readouts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

BAR = 0.10
SET = "concat"
PRIMARY = {"F8": (8, "friction"), "F16": (16, "friction"),
           "D8": (8, "density"), "D16": (16, "density")}
APPARATUS_GATES = ("G-repro", "G-complete", "G-rig")
WORLDS = {"loud_mj": "pm_f31fix_loud_cam", "loud_cy": "pm_f31fix_loud_cam_cyR1",
          "ctrl_mj": "pm_f31fix_ctrl_cam", "ctrl_cy": "pm_f31fix_ctrl_cam_cyR1"}


def classify(diffs: list[float], bar: float = BAR) -> str:
    """Per-readout rule over the per-seed differences."""
    if not diffs:
        raise ValueError("no per-seed differences")
    if all(abs(d) <= bar for d in diffs):
        return "ROBUST"
    if all(d > bar for d in diffs):
        return "DEPENDENT up"
    if all(d < -bar for d in diffs):
        return "DEPENDENT down"
    return "BORDERLINE"


def overall(per_readout: dict[str, str]) -> str:
    verdicts = list(per_readout.values())
    if all(v == "ROBUST" for v in verdicts):
        return "ROBUST"
    if any(v.startswith("DEPENDENT") for v in verdicts):
        return "DEPENDENT"
    return "BORDERLINE"


def _world(report: dict, base: str) -> dict:
    hits = [k for k in report["worlds"] if os.path.basename(os.path.normpath(k)) == base]
    if len(hits) != 1:
        raise KeyError(f"world {base!r} found {len(hits)} times in the readout JSON")
    return report["worlds"][hits[0]]


def by_block(reports: list[dict]) -> dict[int, dict]:
    out = {}
    for rep in reports:
        if rep.get("density_scale") != "log":
            raise ValueError("A2 grades log density: run perview_readout with --log-density")
        if rep["block"] in out:
            raise ValueError(f"two readout JSONs for block {rep['block']}")
        out[rep["block"]] = rep
    return out


def grade(reports: list[dict], gates: dict[str, bool], bar: float = BAR) -> dict:
    blocks = by_block(reports)
    readouts, ctrl = {}, {}
    for rid, (block, axis) in PRIMARY.items():
        rep = blocks[block]
        mj = _world(rep, WORLDS["loud_mj"])[SET]["r2_per_seed"][axis]
        cy = _world(rep, WORLDS["loud_cy"])[SET]["r2_per_seed"][axis]
        if len(mj) != len(cy):
            raise ValueError(f"{rid}: seed counts differ ({len(mj)} vs {len(cy)})")
        diffs = [c - m for c, m in zip(cy, mj, strict=True)]
        readouts[rid] = {"mujoco": mj, "blender_r1": cy, "d": diffs,
                         "verdict": classify(diffs, bar)}
        ctrl[rid] = {k: _world(rep, WORLDS[k])[SET]["r2"][axis] for k in ("ctrl_mj", "ctrl_cy")}
    g_ctrl = all(v < bar for c in ctrl.values() for v in c.values())
    gate_state = {g: bool(gates.get(g, False)) for g in APPARATUS_GATES}
    gate_state["G-ctrl"] = g_ctrl
    failed = sorted(g for g, ok in gate_state.items() if not ok)
    per = {rid: r["verdict"] for rid, r in readouts.items()}
    return {"bar": bar, "set": SET, "gates": gate_state, "ctrl_r2": ctrl,
            "readouts": readouts, "graded_overall": overall(per),
            "overall": "WITHHELD" if failed else overall(per), "failed_gates": failed}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--readouts", nargs="+", required=True)
    ap.add_argument("--gates", required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    reports = [json.load(open(p)) for p in a.readouts]
    gates = json.load(open(a.gates))
    res = grade(reports, gates)
    for rid, r in res["readouts"].items():
        print(f"{rid:4s} {r['verdict']:15s} d per seed " + " ".join(f"{d:+.3f}" for d in r["d"]))
    print(f"gates {res['gates']}")
    print(f"overall {res['overall']}" + (f" (failed: {res['failed_gates']}; graded "
                                         f"{res['graded_overall']} not claimable)"
                                         if res["failed_gates"] else ""))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
