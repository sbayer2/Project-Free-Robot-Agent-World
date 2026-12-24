"""A7 grading (docs/UNITY_REFLIGHT.md §5).

Primary: F29's design with a fresh rule. advantage = mean log gain(joint) - mean log
gain(behaviour-only) on F29's out-of-hull holdout, Welch t, two-sided, margin
DELTA = log(1.2):
  POSITIVE      adv >= +DELTA and t >= 2.5
  NEGATIVE      adv <= -DELTA and t <= -2.5
  NULL          the 90 % CI lies inside (-DELTA, +DELTA)
  INCONCLUSIVE  otherwise
loud is primary; g2, ctrl and base are co-reported. Validity gates (withhold an arm):
F29's apparatus gates (r match, 100 % outside the hull, PR floor) and its retraining
gate against A7's own joint gains; the H0 kill switch on loud (min gain >= 1.5 for both
students); G1 (every run's PR >= 8, finite); G2 (ctrl joint z < 0.10). F28 is graded
separately by the frozen scripts/f28_verdicts.py.

    python scripts/a7_verdicts.py --root runs/a7 --out runs/a7/verdicts.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(__file__))
from a3_verdicts import ctrl_clean, healthy  # noqa: E402
from crossview_verdicts import t95, welch  # noqa: E402

DELTA = math.log(1.2)
TBAR = 2.5
KILL = 1.5
ARMS = ("ctrl", "base", "g2", "loud")


def classify(adv: float, t: float, lo: float, hi: float) -> str:
    if adv >= DELTA and t >= TBAR:
        return "POSITIVE"
    if adv <= -DELTA and t <= -TBAR:
        return "NEGATIVE"
    if -DELTA < lo and hi < DELTA:
        return "NULL"
    return "INCONCLUSIVE"


def arm_rule(joint: list[float], behav: list[float]) -> dict:
    lj, lb = [math.log(x) for x in joint], [math.log(x) for x in behav]
    w = welch(lj, lb)
    half = t95(w["df"]) * w["se"]
    adv = w["delta"]
    out = {"adv_log": adv, "rel_advantage": math.exp(adv) - 1, "t": w["t"], "df": w["df"],
           "ci90_log": [adv - half, adv + half],
           "ci90_rel": [math.exp(adv - half) - 1, math.exp(adv + half) - 1],
           "mean_joint": st.mean(joint), "mean_behav": st.mean(behav),
           "n_joint": len(joint), "n_behav": len(behav)}
    out["verdict"] = classify(adv, w["t"], adv - half, adv + half)
    return out


def validity(arm: str, rec: dict, bench: float) -> list[str]:
    import f29_verdicts as F
    g, bad = rec["gates"], []
    if abs(g["r_held_out"] - g["r_train"]) >= F.r_tolerance(g["r_train"]):
        bad.append("r mismatch")
    if g["extrapolation_frac_outside"] < F.EXTRAPOLATION_FRAC:
        bad.append("not fully outside hull")
    if g["disjoint_train_gain_min"] < F.RETRAIN_REL * bench:
        bad.append(f"retraining {g['disjoint_train_gain_min']:.2f} < {F.RETRAIN_REL} x {bench:.2f}")
    if g["joint_pr_min"] < F.PR_FLOOR or g["disjoint_pr_min"] < F.PR_FLOOR:
        bad.append("PR floor")
    if arm == "loud" and (min(rec["joint"]["per_seed_gain"]) < KILL
                          or min(rec["disjoint"]["per_pair_gain"]) < KILL):
        bad.append("H0 kill switch")
    return bad


def grade(root: str, unity: str | None = None) -> dict:
    unity = unity or f"{root}/unity"
    f29 = json.load(open(f"{unity}/f29.json"))
    bench = f29["meta"]["a7_train_gain_joint"]
    cells = {f"{k}-{a}": json.load(open(f"{root}/{k}-{a}.json")) for k in "UBR" for a in ARMS
             if os.path.exists(f"{root}/{k}-{a}.json")}
    g1 = {c: healthy(r) for c, r in cells.items()}
    g2 = ctrl_clean(cells["U-ctrl"]) if "U-ctrl" in cells else False
    out = {"gates": {"G1": g1, "G2": g2}, "benchmark": bench, "arms": {}}
    for arm in ARMS:
        rec = f29["arms"][arm]
        res = arm_rule(rec["joint"]["per_seed_gain"], rec["disjoint"]["per_pair_gain"])
        bad = validity(arm, rec, bench[arm])
        cells_ok = all(v for c, v in g1.items() if c.endswith(arm)) and g2
        if bad or not cells_ok:
            res["would_be"], res["verdict"] = res["verdict"], "WITHHELD"
            res["withheld_by"] = bad + ([] if cells_ok else ["G1/G2"])
        out["arms"][arm] = res
    sec_path = f"{unity}/f29_escaped.json"
    if os.path.exists(sec_path):
        sec = json.load(open(sec_path))["arms"]
        out["secondary_escaped"] = {a: arm_rule(v["joint"]["per_seed_gain"],
                                                v["disjoint"]["per_pair_gain"])
                                    for a, v in sec.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/a7")
    ap.add_argument("--unity-dir", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = grade(a.root, a.unity_dir)
    print("gates:", json.dumps(res["gates"]))
    bench = {k: round(v, 3) for k, v in res["benchmark"].items()}
    print("benchmark (A7 joint own-split gains):", bench)
    for arm, r in res["arms"].items():
        tag = "PRIMARY" if arm == "loud" else "co-report"
        ci = r["ci90_rel"]
        print(f"{arm:5s} [{tag}] {r['verdict']}  rel adv {r['rel_advantage']:+.1%}  t {r['t']:+.2f}"
              f"  90% CI [{ci[0]:+.1%}, {ci[1]:+.1%}]  joint {r['mean_joint']:.2f}"
              f" (n {r['n_joint']}) behav {r['mean_behav']:.2f} (n {r['n_behav']})"
              + (f"  withheld by {r['withheld_by']}" if "withheld_by" in r else ""))
    for arm, r in res.get("secondary_escaped", {}).items():
        print(f"  secondary escaped-only {arm}: {r['verdict']}  rel adv {r['rel_advantage']:+.1%}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
