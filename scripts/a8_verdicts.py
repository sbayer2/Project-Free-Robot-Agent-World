"""Grade A8 (docs/UNITY_INTERIOR.md §5): joint vs behaviour-only students on the
1876-scene Cycles interior-split loud world, 200 epochs, scored on the 41 interior test
scenes (crossview_measure heldout_gain). Rule: A7's (a7_verdicts.arm_rule, unchanged):
two-sided +-20 % on log gains, NULL by the 90 % CI. Every student enters (all-seeds).

Gates (computed, not guessed; §7): G1 every run PR >= 8 and finite; STUCK at most 2
students per side below gain 1.5 (else WITHHELD). There is no retraining gate: here the
behaviour-only students' own-split gain is the outcome itself.

    python scripts/a8_verdicts.py --root runs/a8 --out runs/a8/verdicts.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(__file__))
from a3_verdicts import col, healthy  # noqa: E402
from a7_verdicts import arm_rule  # noqa: E402

ESCAPE, MAX_STUCK = 1.5, 2


def grade(reps: dict) -> dict:
    u, b = col(reps["U"], "heldout_gain"), col(reps["B"], "heldout_gain")
    stuck = {k: sum(x < ESCAPE for x in v) for k, v in (("U", u), ("B", b))}
    g1 = {k: healthy(r) for k, r in reps.items()}
    res = arm_rule(u, b)
    bad = [f"G1 {k}" for k, ok in g1.items() if not ok]
    bad += [f"STUCK {k}: {n} > {MAX_STUCK}" for k, n in stuck.items() if n > MAX_STUCK]
    if bad:
        res["would_be"], res["verdict"], res["withheld_by"] = res["verdict"], "WITHHELD", bad
    desc = {k: {"median_gain": st.median(col(r, "heldout_gain")),
                "friction_median": st.median(col(r, "friction_nested")),
                "log_density_median": st.median(col(r, "log_density_nested")),
                "per_seed": sorted(col(r, "heldout_gain"))} for k, r in reps.items()}
    return {"gates": {"G1": g1, "stuck": stuck}, "primary": res, "descriptive": desc}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/a8")
    ap.add_argument("--u", default="U.json")
    ap.add_argument("--b", default="B.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    reps = {"U": json.load(open(os.path.join(a.root, a.u))),
            "B": json.load(open(os.path.join(a.root, a.b)))}
    res = grade(reps)
    r = res["primary"]
    print("gates:", json.dumps(res["gates"]))
    ci = r["ci90_rel"]
    print(f"PRIMARY: {r['verdict']}  rel adv (joint vs specialist) {r['rel_advantage']:+.1%}"
          f"  t {r['t']:+.2f}  90% CI [{ci[0]:+.1%}, {ci[1]:+.1%}]"
          f"  joint {r['mean_joint']:.2f} (n {r['n_joint']})  specialist {r['mean_behav']:.2f}"
          f" (n {r['n_behav']})"
          + (f"  withheld by {r['withheld_by']}" if "withheld_by" in r else ""))
    for k, d in res["descriptive"].items():
        print(f"  {k}: median gain {d['median_gain']:.2f}  z friction {d['friction_median']:+.3f}"
              f"  log density {d['log_density_median']:+.3f}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
