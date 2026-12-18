"""Grade A3 (docs/CYCLES_TRAINED.md §5, frozen at ba51f4e) from crossview_measure reports.

Arms: T-mj / T-cy (loud, MuJoCo / Cycles R1), C-mj / C-cy (ctrl). The ctrl arm on the
same renderer guards its loud arm (G2). Written after the freeze and before any A3
readout exists; F36's welch and t95 are reused unchanged.

    python scripts/a3_verdicts.py --root runs/a3 --out runs/a3/verdicts.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(__file__))
from crossview_verdicts import t95, welch  # noqa: E402

RISE, NULL, TBAR = 0.10, 0.05, 2.5
MIN_PR = 8.0
CTRL_MAX = 0.10
G3_ANCHOR, G3_TOL = 0.421, 0.10  # F36's P0 loud friction, nested, CPU-encoded
FILES = {"T-mj": "loud_cam", "T-cy": "loud_cam_cyR1", "C-mj": "ctrl_cam", "C-cy": "ctrl_cam_cyR1"}
GUARD = {"T-mj": "C-mj", "T-cy": "C-cy"}
HYP = (("H1 friction", "friction_nested"), ("H2 log density", "log_density_nested"))


def col(rep: dict, key: str) -> list[float]:
    return [r[key] for r in rep["runs"].values()]


def classify(delta: float, t: float) -> str:
    """§5: RISES / FALLS need both the bar and |t| >= 2.5; NULL is on the point estimate."""
    if delta >= RISE and t >= TBAR:
        return "RISES"
    if delta <= -RISE and t <= -TBAR:
        return "FALLS"
    if abs(delta) < NULL:
        return "NULL"
    return "INCONCLUSIVE"


def healthy(rep: dict) -> bool:
    """G1: every run's final PR >= 8 and nothing non-finite."""
    for r in rep["runs"].values():
        pr = r.get("latent_pr")
        if r.get("nonfinite") or pr is None or not math.isfinite(pr) or pr < MIN_PR:
            return False
    return True


def ctrl_clean(rep: dict) -> bool:
    """G2: every ctrl run reads friction and log density below 0.10 (nested)."""
    return all(r["friction_nested"] < CTRL_MAX and r["log_density_nested"] < CTRL_MAX
               for r in rep["runs"].values())


def grade(reps: dict) -> dict:
    g1 = {arm: healthy(rep) for arm, rep in reps.items()}
    g2 = {arm: ctrl_clean(reps[c]) for arm, c in GUARD.items()}
    ok = {arm: g1[arm] and g1[GUARD[arm]] and g2[arm] for arm in GUARD}
    mj = st.mean(col(reps["T-mj"], "friction_nested"))
    out = {"gates": {"G1": g1, "G2": g2,
                     "G3": {"t_mj_friction": mj, "anchor": G3_ANCHOR,
                            "pass": abs(mj - G3_ANCHOR) <= G3_TOL}},
           "n": {arm: len(rep["runs"]) for arm, rep in reps.items()}, "hypotheses": {}}
    for name, key in HYP:
        w = welch(col(reps["T-cy"], key), col(reps["T-mj"], key))
        w["bound"] = abs(w["delta"]) + t95(w["df"]) * w["se"]
        w["mean_cy"] = st.mean(col(reps["T-cy"], key))
        w["mean_mj"] = st.mean(col(reps["T-mj"], key))
        v = classify(w["delta"], w["t"])
        if v == "NULL" and w["bound"] >= RISE:
            v = "NULL, bound above bar"
        w["verdict"] = v if ok["T-mj"] and ok["T-cy"] else "WITHHELD"
        if w["verdict"] == "WITHHELD":
            w["would_be"] = v
        out["hypotheses"][name] = w
    h3 = welch(col(reps["T-cy"], "heldout_gain"), col(reps["T-mj"], "heldout_gain"))
    out["H3 held-out behaviour gain (descriptive)"] = h3
    out["ctrl"] = {arm: {k: max(col(reps[arm], k)) for _, k in HYP} for arm in ("C-mj", "C-cy")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/a3")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    reps = {arm: json.load(open(os.path.join(a.root, f + ".json"))) for arm, f in FILES.items()}
    res = grade(reps)
    print(json.dumps(res["gates"], indent=1))
    for name, w in res["hypotheses"].items():
        print(f"{name}: {w['verdict']}  Cycles {w['mean_cy']:.3f} vs MuJoCo {w['mean_mj']:.3f}"
              f"  delta {w['delta']:+.3f}  t {w['t']:+.2f}  bound {w['bound']:.3f}"
              f"  sd {w['sd_a']:.3f}/{w['sd_b']:.3f}")
    h3 = res["H3 held-out behaviour gain (descriptive)"]
    print(f"H3 (descriptive): delta {h3['delta']:+.3f}  t {h3['t']:+.2f}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
