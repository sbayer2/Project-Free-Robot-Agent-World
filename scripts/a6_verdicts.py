"""Grade A6's budget x data part (docs/BUDGET_UNITY.md §5.1) from crossview_measure
reports in runs/a6/<cell>.json. Rules are A5's, imported unchanged (a5_verdicts.classify:
RISES / FALLS need |delta| >= 0.05 and |t| >= 2.5; NULL |delta| < 0.02). The unity part is
graded by the frozen scripts/f28_verdicts.py and scripts/f29_verdicts.py on a6_unity's
reports.

    python scripts/a6_verdicts.py --root runs/a6 --out runs/a6/verdicts.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(__file__))
from a3_verdicts import col, ctrl_clean, healthy  # noqa: E402
from a5_verdicts import classify  # noqa: E402
from crossview_verdicts import welch  # noqa: E402

ESCAPE = 1.5
PRIMARY = ("P471e50", "P471e200", "P1876e50", "P1876e200", "M471e200", "M1876e200",
           "C471e200")
UNITY = tuple(f"{k}-{a}" for k in ("U", "B", "R") for a in ("ctrl", "base", "g2", "loud"))
SECONDARY = ("Mext",)
HYP = (("H1 budget at 471 scenes", "P471e200", "P471e50"),
       ("H2 data at 200 epochs", "P1876e200", "P471e200"),
       ("H3 equal steps (471x200 minus 1876x50)", "P471e200", "P1876e50"),
       ("H4 data at 50 epochs (F40 H1, fresh seeds)", "P1876e50", "P471e50"),
       ("H5 renderer at 471x200 (Cycles minus MuJoCo)", "P471e200", "M471e200"),
       ("H6 MuJoCo data at 200 epochs (Amendment 1)", "M1876e200", "M471e200"),
       ("H7 renderer at 1876x200 (Amendment 1)", "P1876e200", "M1876e200"))
CTRL = ("C471e200", "U-ctrl")


def describe(rep: dict) -> dict:
    g = col(rep, "heldout_gain")
    return {"mean": st.mean(g), "sd": st.stdev(g) if len(g) > 1 else 0.0, "median": st.median(g),
            "n": len(g), "escaped": sum(x >= ESCAPE for x in g), "per_seed": sorted(g),
            "friction_median": st.median(col(rep, "friction_nested")),
            "log_density_median": st.median(col(rep, "log_density_nested"))}


def grade(reps: dict) -> dict:
    g1 = {c: healthy(r) for c, r in reps.items()}
    g2 = {c: ctrl_clean(reps[c]) for c in CTRL if c in reps}
    out = {"gates": {"G1": g1, "G2": g2}, "cells": {c: describe(r) for c, r in reps.items()},
           "hypotheses": {}}
    for name, a, b in HYP:
        w = welch(col(reps[a], "heldout_gain"), col(reps[b], "heldout_gain"))
        v = classify(w["delta"], w["t"])
        ok = g1[a] and g1[b] and all(g2.values())
        w["verdict"] = v if ok else "WITHHELD"
        if not ok:
            w["would_be"] = v
        out["hypotheses"][name] = w
    if "U-loud" in reps and "Mext" in reps:
        w = welch(col(reps["U-loud"], "heldout_gain"), col(reps["Mext"], "heldout_gain"))
        w["verdict"] = classify(w["delta"], w["t"])
        out["secondary: extrapolation corner, Cycles minus MuJoCo"] = w
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/a6")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    path = lambda c: os.path.join(a.root, c + ".json")  # noqa: E731
    reps = {c: json.load(open(path(c))) for c in PRIMARY + UNITY + SECONDARY
            if os.path.exists(path(c))}
    missing = [c for c in PRIMARY if c not in reps]
    if missing:
        raise SystemExit(f"missing primary reports: {missing}")
    res = grade(reps)
    print(json.dumps(res["gates"], indent=1))
    for c, d in res["cells"].items():
        print(f"  {c:10s} gain mean {d['mean']:.3f} sd {d['sd']:.3f} median {d['median']:.3f}"
              f"  escaped {d['escaped']}/{d['n']}  z fric {d['friction_median']:+.3f}"
              f" logd {d['log_density_median']:+.3f}")
    for name, w in res["hypotheses"].items():
        print(f"{name}: {w['verdict']}  delta {w['delta']:+.3f}  t {w['t']:+.2f}")
    s = res.get("secondary: extrapolation corner, Cycles minus MuJoCo")
    if s:
        print(f"secondary corner: {s['verdict']}  delta {s['delta']:+.3f}  t {s['t']:+.2f}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
