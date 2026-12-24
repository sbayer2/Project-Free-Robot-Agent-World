"""A7 unity re-flight (docs/UNITY_REFLIGHT.md): A6's unity instruments with the fixes
registered in advance.

* F28's probes (trained / untrained / renderonly gate R^2 and the probe directions) are
  fit on z clipped at +-5 sd (train-split stats) with alpha picked by inner 4-fold CV on
  the frozen grid. Everything else in F28 is unchanged (f28_measure + f28_verdicts.py).
* F29's design is kept: joint vs behaviour-only students, same data, seeds and holdout.
  The primary rule is fresh: relative advantage on log gains, two-sided, +-20 %
  (scripts/a7_verdicts.py). F29's own verdict is run as a continuity footnote, with
  its retraining benchmark set to A7's own joint gains.
* All seeds and pairs are found by glob, so any count works (A6's dev set or A7's run).

    python scripts/a7_unity.py --root runs/a7 --out-dir runs/a7/unity
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

ARMS = ("ctrl", "base", "g2", "loud")
ESCAPE_ARMS = ("g2", "loud")   # arms where escape is possible (secondary)
CLIP_SD = 5.0
INNER_K = 4


def clip(Z: np.ndarray) -> np.ndarray:
    mu, sd = Z.mean(0), Z.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return mu + np.clip((Z - mu) / sd, -CLIP_SD, CLIP_SD) * sd


def pick_alpha(Z: np.ndarray, y: np.ndarray, grid, seed: int = 0) -> float:
    """Inner 4-fold CV on the frozen grid with F28's own ridge (f28_measure.ridge_weights)."""
    from f28_measure import ridge_weights
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(Z)), INNER_K)

    def loss(a: float) -> float:
        s = 0.0
        for i, te in enumerate(folds):
            tr = np.concatenate([f for j, f in enumerate(folds) if j != i])
            W, mu, sd = ridge_weights(Z[tr], y[tr][:, None], alpha=a)
            pred = np.concatenate([(Z[te] - mu) / sd, np.ones((len(te), 1))], 1) @ W
            s += float(((y[te] - pred[:, 0]) ** 2).sum())
        return s
    return min(grid, key=loss)


def patch_f28() -> None:
    """Install the registered probe fix into F28's measurement code."""
    import f28_measure
    import probe_appearance
    from crossview_measure import FROZEN_GRID
    from z_readout_alpha import nested_grid

    def kfold_r2_fixed(X, Y, k: int = 5, seed: int = 0):
        Xc = clip(X)
        return np.array([nested_grid(Xc, Y[:, c], FROZEN_GRID)[0] for c in range(Y.shape[1])])

    def probe_directions_fixed(Ztr, Ytr):
        Zc = clip(Ztr)
        cols, mu, sd = [], None, None
        for c in range(Ytr.shape[1]):
            a = pick_alpha(Zc, Ytr[:, c], FROZEN_GRID)
            W, mu, sd = f28_measure.ridge_weights(Zc, Ytr[:, c][:, None], alpha=a)
            cols.append(W[:-1, 0])
        return f28_measure.unit_rows(np.stack(cols)), mu, sd

    f28_measure.kfold_r2 = kfold_r2_fixed
    probe_appearance.kfold_r2 = kfold_r2_fixed
    f28_measure.probe_directions = probe_directions_fixed


def own_gains(root: str, kind: str, arm: str) -> dict:
    rep = json.load(open(f"{root}/{kind}-{arm}.json"))["runs"]
    return {os.path.basename(k): v["heldout_gain"] for k, v in rep.items()}


def runs(root: str, kind: str, arm: str) -> list[str]:
    pat = "_s*" if kind == "U" else "_p*"
    return sorted(glob.glob(f"{root}/{kind}-{arm}{pat}/model.safetensors"))


def escaped(paths: list[str], gains: dict, cut: float = 1.5) -> list[str]:
    return [p for p in paths if gains.get(os.path.basename(os.path.dirname(p)), 0.0) >= cut]


def measure(root: str, out_dir: str) -> None:
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    patch_f28()
    import a6_unity as U
    import f29_generate_pilot as G
    from f29_pilot import r_from_records

    from pseudomarble.data.dataset import PseudoMarbleDataset

    G.TRAIN_DATA = U.TRAIN_MJ
    hull = G.build_hull(G.load_train_physics("ctrl"))
    r = {a: r_from_records([s.record for s in PseudoMarbleDataset(U.TRAIN_CY.format(arm=a)).scenes
                            if s.split == "train"]) for a in ARMS}
    bench = {a: float(np.mean(list(own_gains(root, "U", a).values()))) for a in ARMS}
    pilot = json.load(open(U.F29_PILOT_REPORT))["summary"]
    os.makedirs(out_dir, exist_ok=True)
    f28 = {"apparatus": {"r": r, "source": "a7_unity: r_from_records on train split"},
           "arms": {}, "a7_probe_fix": f"clip +-{CLIP_SD} sd + nested alpha"}
    f29 = {"meta": {"amendment_1": pilot, "main_alpha": 0.40, "main_seed": U.HOLDOUT_SEED,
                    "data_template": U.HOLD_CY, "a7_train_gain_joint": bench}, "arms": {}}
    sec = {"meta": {"subset": "escaped (own-split gain >= 1.5)", "arms": list(ESCAPE_ARMS)},
           "arms": {}}
    for arm in ARMS:
        joint, behav = runs(root, "U", arm), runs(root, "B", arm)
        f28["arms"][arm] = U.f28_arm(arm, joint, U.pair_run(root, "R", arm, 0),
                                     U.pair_run(root, "B", arm, 0), r[arm])
        g = own_gains(root, "U", arm)
        f28["arms"][arm]["gain_over_mean_per_seed"] = [
            g[os.path.basename(os.path.dirname(c))] for c in joint]
        f29["arms"][arm] = U.f29_arm(arm, joint, behav, hull, r[arm])
        if arm in ESCAPE_ARMS:
            je, be = escaped(joint, g), escaped(behav, own_gains(root, "B", arm))
            if len(je) >= 2 and len(be) >= 2:
                sec["arms"][arm] = U.f29_arm(arm, je, be, hull, r[arm])
        print(f"[{arm}] measured: {len(joint)} joint, {len(behav)} behaviour-only")
    json.dump(f28, open(f"{out_dir}/f28.json", "w"), indent=1)
    json.dump(f29, open(f"{out_dir}/f29.json", "w"), indent=1)
    json.dump(sec, open(f"{out_dir}/f29_escaped.json", "w"), indent=1)
    print(f"wrote {out_dir}/f28.json, f29.json, f29_escaped.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/a7")
    ap.add_argument("--out-dir", default="runs/a7/unity")
    a = ap.parse_args()
    measure(a.root, a.out_dir)


if __name__ == "__main__":
    main()
