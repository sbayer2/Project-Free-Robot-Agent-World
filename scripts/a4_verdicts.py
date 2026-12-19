"""Grade A4 (docs/HOLDOUT_KIND.md §5) from crossview_measure reports on the
interior-holdout worlds. Reuses A3's gates and F36's welch unchanged.

    python scripts/a4_verdicts.py --root runs/a4 --out runs/a4/verdicts.json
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

BAR, NULL, TBAR = 0.02, 0.01, 2.5
FILES = {"T-mj": "loud_cam_int", "T-cy": "loud_cam_cyR1_int",
         "C-mj": "ctrl_cam_int", "C-cy": "ctrl_cam_cyR1_int"}
GUARD = {"T-mj": "C-mj", "T-cy": "C-cy"}


def classify(delta: float, t: float) -> str:
    """§5, on held-out behaviour gain: Cycles minus MuJoCo."""
    if delta >= BAR and t >= TBAR:
        return "CY_HIGHER"
    if delta <= -BAR and t <= -TBAR:
        return "MJ_HIGHER"
    if abs(delta) < NULL:
        return "NULL"
    return "INCONCLUSIVE"


def grade(reps: dict) -> dict:
    g1 = {arm: healthy(rep) for arm, rep in reps.items()}
    g2 = {arm: ctrl_clean(reps[c]) for arm, c in GUARD.items()}
    ok = all(g1[a] and g1[GUARD[a]] and g2[a] for a in GUARD)
    w = welch(col(reps["T-cy"], "heldout_gain"), col(reps["T-mj"], "heldout_gain"))
    v = classify(w["delta"], w["t"])
    w["verdict"] = v if ok else "WITHHELD"
    if not ok:
        w["would_be"] = v
    w["a3_gap_closes"] = v != "MJ_HIGHER" if ok else None
    gains = {a: {"mean": st.mean(col(r, "heldout_gain")), "sd": st.stdev(col(r, "heldout_gain"))}
             for a, r in reps.items()}
    material = {a: welch(col(reps[a], "heldout_gain"), col(reps[GUARD[a]], "heldout_gain"))
                for a in GUARD}
    fr = {a: st.mean(col(reps[a], "friction_nested")) for a in GUARD}
    ld = {a: st.mean(col(reps[a], "log_density_nested")) for a in GUARD}
    return {"gates": {"G1": g1, "G2": g2,
                      "G3": {"friction": fr, "log_density": ld,
                             "pass": fr["T-cy"] - fr["T-mj"] >= 0.10
                             and ld["T-cy"] - ld["T-mj"] >= 0.10}},
            "H1 held-out gain, Cycles minus MuJoCo": w, "gains": gains,
            "H2 material benefit over ctrl (descriptive)": material}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/a4")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    reps = {arm: json.load(open(os.path.join(a.root, f + ".json"))) for arm, f in FILES.items()}
    res = grade(reps)
    print(json.dumps(res["gates"], indent=1))
    h = res["H1 held-out gain, Cycles minus MuJoCo"]
    print(f"H1: {h['verdict']}  delta {h['delta']:+.4f}  t {h['t']:+.2f}"
          f"  sd {h['sd_a']:.4f}/{h['sd_b']:.4f}  A3 gap closes: {h['a3_gap_closes']}")
    for arm, g in res["gains"].items():
        print(f"  {arm}: gain {g['mean']:.4f} +- {g['sd']:.4f}")
    for arm, m in res["H2 material benefit over ctrl (descriptive)"].items():
        print(f"  H2 {arm} minus its ctrl: {m['delta']:+.4f} (t {m['t']:+.2f})")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
