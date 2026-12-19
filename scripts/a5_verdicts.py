"""Grade A5 (docs/DATA_SCALING.md §5) from crossview_measure reports.

Cells: {mj, cy} x {L1, L2, L3} (seeds 0-9) and ctrl_L3 (MuJoCo ctrl, seeds 0-4), as
runs/a5/<cell>.json. L1 is A4's T-mj / T-cy restricted to seeds 0-9. Apparatus checks
written by the autopilot: runs/a5/render_check.json and runs/a5/reuse_check.json.

    python scripts/a5_verdicts.py --root runs/a5 --out runs/a5/verdicts.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(__file__))
from a3_verdicts import col, ctrl_clean, healthy  # noqa: E402
from crossview_verdicts import welch  # noqa: E402

BAR, NULL, TBAR = 0.05, 0.02, 2.5
ARMS, LEVELS = ("mj", "cy"), ("L1", "L2", "L3")
A4_CTRL_GAIN = 0.981  # A4 C-mj, the shape-only reference at L1 (descriptive)


def classify(delta: float, t: float) -> str:
    """§5, on held-out behaviour gain, L3 minus L1."""
    if delta >= BAR and t >= TBAR:
        return "RISES"
    if delta <= -BAR and t <= -TBAR:
        return "FALLS"
    if abs(delta) < NULL:
        return "NULL"
    return "INCONCLUSIVE"


def check(root: str, name: str) -> bool:
    path = os.path.join(root, name)
    return bool(json.load(open(path)).get("pass")) if os.path.exists(path) else False


def grade(reps: dict, render_ok: bool) -> dict:
    g1 = {cell: healthy(rep) for cell, rep in reps.items()}
    g2 = ctrl_clean(reps["ctrl_L3"])
    gain = {c: {"mean": st.mean(col(r, "heldout_gain")), "sd": st.stdev(col(r, "heldout_gain")),
                "n": len(r["runs"])} for c, r in reps.items()}
    med = {c: {"friction": st.median(col(reps[c], "friction_nested")),
               "log_density": st.median(col(reps[c], "log_density_nested"))}
           for c in reps if c != "ctrl_L3"}
    out = {"gates": {"G1": g1, "G2": g2, "G-render": render_ok,
                     "G3": {"medians": med,
                            "pass": all(med[f"cy_{lv}"][k] - med[f"mj_{lv}"][k] >= 0.10
                                        for lv in LEVELS for k in ("friction", "log_density"))}},
           "gain": gain, "hypotheses": {}}
    for name, arm in (("H1 Cycles, L3 minus L1", "cy"), ("H2 MuJoCo, L3 minus L1", "mj")):
        cells = [f"{arm}_L1", f"{arm}_L3"]
        w = welch(col(reps[cells[1]], "heldout_gain"), col(reps[cells[0]], "heldout_gain"))
        v = classify(w["delta"], w["t"])
        ok = render_ok if arm == "cy" else True
        ok = ok and all(g1[c] for c in cells) and g2
        w["verdict"] = v if ok else "WITHHELD"
        if not ok:
            w["would_be"] = v
        out["hypotheses"][name] = w
    out["H3 gap cy minus mj per level (descriptive)"] = {
        lv: welch(col(reps[f"cy_{lv}"], "heldout_gain"), col(reps[f"mj_{lv}"], "heldout_gain"))
        for lv in LEVELS}
    out["H4 ctrl shape-only reference (descriptive)"] = {
        "ctrl_L3": gain["ctrl_L3"]["mean"], "ctrl_L1_A4": A4_CTRL_GAIN}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/a5")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cells = [f"{arm}_{lv}" for arm in ARMS for lv in LEVELS] + ["ctrl_L3"]
    reps = {c: json.load(open(os.path.join(a.root, c + ".json"))) for c in cells}
    res = grade(reps, check(a.root, "render_check.json"))
    res["reuse_check"] = check(a.root, "reuse_check.json")
    print(json.dumps(res["gates"], indent=1))
    for c, g in res["gain"].items():
        print(f"  {c:8s} gain {g['mean']:.4f} +- {g['sd']:.4f} (n {g['n']})")
    for name, w in res["hypotheses"].items():
        print(f"{name}: {w['verdict']}  delta {w['delta']:+.4f}  t {w['t']:+.2f}")
    for lv, w in res["H3 gap cy minus mj per level (descriptive)"].items():
        print(f"  gap {lv}: {w['delta']:+.4f} (t {w['t']:+.2f})")
    print(f"  reuse_check (L1 = A4, bit-identical seed 0): {res['reuse_check']}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
