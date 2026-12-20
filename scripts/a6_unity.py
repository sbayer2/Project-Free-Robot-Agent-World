"""A6 unity instruments (docs/BUDGET_UNITY.md §4–5): F28 directional coherence and F29
held-out transfer, re-run on Cycles ladder worlds at 200 epochs.

The measurement code is F28's and F29's own (imported unchanged from f28_measure,
f29_pilot, f29_generate_pilot); this driver changes only:
  * paths and the arm -> world map (Cycles, default split);
  * encoding on MLX's CPU stream (frozen since F36; F28/F29 were GPU-encoded);
  * every joint seed enters (the all-seeds rule), not a fixed three;
  * an escaped-only report is also written (pre-registered secondary): joint seeds whose
    held-out gain on their own world's test split is >= 1.5 (F29's kill-switch value).
The reports use the exact schemas the FROZEN scripts/f28_verdicts.py and
scripts/f29_verdicts.py read; those scripts are run unchanged on them.

    python scripts/a6_unity.py generate-holdout     # MuJoCo holdouts (then Cycles via autopilot)
    python scripts/a6_unity.py measure --root runs/a6 --out-dir runs/a6/unity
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

ARMS = ("ctrl", "base", "g2", "loud")
TRAIN_MJ = "data/pm_a6u_{arm}"                 # MuJoCo ladder worlds (default split)
TRAIN_CY = "data/pm_a6u_{arm}_cyR1"            # their Cycles R1 renders (trained on)
HOLD_MJ = "data/pm_a6u_holdout_{arm}"          # F29 holdout, MuJoCo
HOLD_CY = "data/pm_a6u_holdout_{arm}_cyR1"     # F29 holdout, Cycles (measured on)
HOLDOUT_SEED = 2943   # fresh: 2940-2942 are F29's pilot / main / confirm seeds
ESCAPE = 1.5
F29_PILOT_REPORT = "runs/f29/pilot_report.json"  # carries Amendment 1 (alpha* = 0.40)


def joint_runs(root: str, arm: str) -> list[str]:
    return sorted(glob.glob(f"{root}/U-{arm}_s*/model.safetensors"))


def pair_run(root: str, kind: str, arm: str, k: int) -> str:
    return f"{root}/{kind}-{arm}_p{k}/model.safetensors"


def seed_gains(root: str, arm: str, kind: str = "U") -> dict:
    """Held-out gain on the training world's own test split, per run, from the
    crossview_measure report the autopilot wrote (runs/a6/<kind>-<arm>.json)."""
    rep = json.load(open(f"{root}/{kind}-{arm}.json"))["runs"]
    return {os.path.basename(k): v["heldout_gain"] for k, v in rep.items()}


def escaped(paths: list[str], gains: dict) -> list[str]:
    return [p for p in paths if gains.get(os.path.basename(os.path.dirname(p)), 0.0) >= ESCAPE]


# ---- F29 holdout generation (generate_main's block, camera layout 'above') -------------- #

def generate_holdout() -> None:
    import f29_generate_pilot as G
    from f29_run import MAIN_ALPHA

    from pseudomarble.data import samples
    from pseudomarble.data.generate_mujoco import (
        PhysicsConfig,
        RenderConfig,
        _render_task,
        _sim_task,
        assemble_scene,
    )
    from pseudomarble.data.parallel import (
        default_cpu_workers,
        default_render_workers,
        ordered_parallel_map,
        resolve_workers,
    )
    G.TRAIN_DATA = TRAIN_MJ
    train_phys = G.load_train_physics("ctrl")
    for other in ("base", "g2", "loud"):
        if G.load_train_physics(other) != train_phys:
            raise SystemExit(f"ctrl/{other} training physics differ -- apparatus broken")
    per_arm, stats = {}, {}
    for arm in G.ARM_DIALS:
        per_arm[arm], stats[arm] = G.pilot_assignments(arm, MAIN_ALPHA, train_phys,
                                                       seed=HOLDOUT_SEED)
        print(f"  {arm}: accepted {len(per_arm[arm])} of {stats[arm]['n_drawn']}")
    ref = G.physics_rows(per_arm["ctrl"])
    if any(G.physics_rows(per_arm[a]) != ref for a in ("base", "g2", "loud")):
        raise SystemExit("matched-arms violated")
    render_cfg = RenderConfig(resolution=128, num_views=16, lighting="flat",
                              camera_layout="above")
    physics_cfg = PhysicsConfig()
    for arm, recs in per_arm.items():
        out = HOLD_MJ.format(arm=arm)
        if os.path.exists(out):
            raise FileExistsError(out)
        os.makedirs(out)
        n = len(recs)
        frames = ordered_parallel_map(_render_task, [(r, out, render_cfg) for r in recs],
                                      resolve_workers(0, n, default=default_render_workers()))
        behav = ordered_parallel_map(_sim_task, [(r, physics_cfg, False) for r in recs],
                                     resolve_workers(0, n, default=default_cpu_workers()))
        scenes = [assemble_scene(r["scene_id"], r["shape"], r["sample"], r["split"], out,
                                 render_cfg, physics_cfg, frames[i], behav[i])
                  for i, r in enumerate(recs)]
        man = samples.build_manifest("mujoco", {"n_train": 0, "n_test": n, "n_scenes": n},
                                     [], scenes)
        man["a6_holdout"] = {**stats[arm], "alpha": MAIN_ALPHA, "seed": HOLDOUT_SEED,
                             "threshold": G.product_threshold(train_phys, MAIN_ALPHA)}
        json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
        print(f"  {arm}: wrote {out} ({n} scenes)")


# ---- measurement --------------------------------------------------------------------- #

def f28_arm(arm: str, joint: list[str], ro: str, bo: str, r: float) -> dict:
    import mlx.core as mx
    import numpy as np
    from f28_measure import (
        BEHAVIOR_FIELDS,
        ESSENCE_AXES,
        MATCHED_ESSENCE,
        N_UNTRAINED,
        PROBE_R2_TRAINED,
        SIGNS_ESSENCE,
        UNTRAINED_SEED_BASE,
        alignment_matrix,
        arm_record,
        channel_targets,
        directional_D,
        head_jacobian_rows,
        load_model,
        measure_model,
        probe_directions,
        ridge_weights,
        stitch_predict,
        transfer_directions,
        variance_weighted_r2,
    )
    from probe_appearance import encode_z, kfold_r2
    from render_fidelity_eval import load_arrays

    from pseudomarble.config import ModelConfig
    from pseudomarble.models.alignment import participation_ratio
    from pseudomarble.models.mlx_net import build_model
    from pseudomarble.probes import behavior_field_names

    names = behavior_field_names()
    field_idx = tuple(names.index(f) for f in BEHAVIOR_FIELDS)
    imgs, _Yb, Ya, tr, te, _ds = load_arrays(TRAIN_CY.format(arm=arm))
    Ych = channel_targets(Ya)
    shared = []
    for ck in joint:
        m = load_model(ck)
        shared.append(measure_model(m, imgs, Ych, tr, te, field_idx, len(names)))
        del m
    untrained = []
    for i in range(N_UNTRAINED):
        mx.random.seed(UNTRAINED_SEED_BASE + i)
        m = build_model(ModelConfig(image_size=128))
        untrained.append(measure_model(m, imgs, Ych, tr, te, field_idx, len(names)))
        del m
    D_un = float(np.mean([u["D"] for u in untrained]))
    Db_un = float(np.mean([u["Db"] for u in untrained]))
    disjoint, prs_extra, jac_extra = None, [], []
    m_ro, m_bo = load_model(ro), load_model(bo)
    z_ro, z_bo = encode_z(m_ro, imgs), encode_z(m_bo, imgs)
    prs_extra = [participation_ratio(z_ro), participation_ratio(z_bo)]
    ro_r2 = kfold_r2(z_ro[tr], Ych[tr])
    if float(ro_r2.min()) >= PROBE_R2_TRAINED:
        dirs_ro, _mu, sd_ro = probe_directions(z_ro[tr], Ych[tr])
        W, mu_bo, sd_bo = ridge_weights(z_bo[tr], z_ro[tr])
        st_r2 = variance_weighted_r2(z_ro[te], stitch_predict(W, mu_bo, sd_bo, z_bo[te]))
        jac_bo = head_jacobian_rows(m_bo.essence_from_z, z_bo[te], (0, 1, 2), len(ESSENCE_AXES))
        D_dj, _ = directional_D(alignment_matrix(transfer_directions(dirs_ro, sd_ro, W),
                                                 jac_bo, sd_bo), MATCHED_ESSENCE, SIGNS_ESSENCE)
        jac_extra = [min(float(np.median(np.linalg.norm(jac_bo[p] * sd_bo[None, :], axis=1)))
                         for p in range(len(ESSENCE_AXES)))]
        disjoint = {"D": D_dj, "stitch_r2": st_r2, "probe_r2_min": float(ro_r2.min())}
    del m_ro, m_bo, imgs
    mx.clear_cache()
    gates = {"latent_pr_min": float(min([s["pr"] for s in shared] + prs_extra)),
             "probe_r2_min_trained": float(min(float(s["probe_r2"].min()) for s in shared)),
             "probe_r2_min_untrained": float(min(float(u["probe_r2"].min()) for u in untrained)),
             "jac_norm_median_min": float(min([s["jac_min"] for s in shared]
                                              + [u["jac_min"] for u in untrained] + jac_extra))}
    return arm_record(r, gates, [s["D"] - D_un for s in shared],
                      [s["Db"] - Db_un for s in shared],
                      float(np.mean([s["mism"] for s in shared])), disjoint,
                      extra={"n_seeds": len(shared), "seeds": [os.path.basename(os.path.dirname(c))
                                                               for c in joint],
                             "D_untrained_mean": D_un})


def f29_arm(arm: str, joint: list[str], behav: list[str], hull, r_train: float) -> dict:
    import mlx.core as mx
    import numpy as np
    from f29_generate_pilot import normalize_phys
    from f29_pilot import _measure_models_on, r_from_records
    from f29_run import arm_record
    from render_fidelity_eval import load_arrays

    dis = {f"pair{k}": p for k, p in enumerate(behav)}
    imgs, Yb, _Ya, tr, te, _ds = load_arrays(TRAIN_CY.format(arm=arm))
    dis_train = _measure_models_on(imgs, Yb[tr], Yb[te], dis, eval_idx=te)
    Yb_train = Yb[tr]
    del imgs
    mx.clear_cache()
    imgs_H, Yb_H, _a, _b, _c, ds_H = load_arrays(HOLD_CY.format(arm=arm))
    recs = [s.record for s in ds_H.scenes]
    jh = _measure_models_on(imgs_H, Yb_train, Yb_H, {os.path.basename(os.path.dirname(c)): c
                                                     for c in joint})
    dh = _measure_models_on(imgs_H, Yb_train, Yb_H, dis)
    del imgs_H
    mx.clear_cache()
    phys = [(s["physics"]["raw"]["density"], s["physics"]["raw"]["friction"],
             s["physics"]["raw"]["restitution"]) for s in recs]
    ext = float(np.mean([hull.find_simplex([normalize_phys(p)])[0] < 0 for p in phys]))
    gates = {"r_held_out": r_from_records(recs), "r_train": r_train,
             "extrapolation_frac_outside": ext,
             "disjoint_train_gain_min": min(v["gain"] for v in dis_train.values()),
             "joint_pr_min": min(v["pr"] for v in jh.values()),
             "disjoint_pr_min": min(v["pr"] for v in dh.values())}
    rec = arm_record(r_train, gates, [v["gain"] for v in jh.values()],
                     [dh[f"pair{k}"]["gain"] for k in range(len(behav))])
    rec["joint"]["seeds"] = list(jh)
    return rec


def measure(root: str, out_dir: str) -> None:
    import mlx.core as mx
    mx.set_default_device(mx.cpu)   # frozen CPU encoding (F31a third reading; F36 section 4)
    import f29_generate_pilot as G
    from f29_pilot import r_from_records

    from pseudomarble.data.dataset import PseudoMarbleDataset

    G.TRAIN_DATA = TRAIN_MJ
    hull = G.build_hull(G.load_train_physics("ctrl"))
    r = {a: r_from_records([s.record for s in PseudoMarbleDataset(TRAIN_CY.format(arm=a)).scenes
                            if s.split == "train"]) for a in ARMS}
    pilot = json.load(open(F29_PILOT_REPORT))["summary"]
    os.makedirs(out_dir, exist_ok=True)
    for label, select in (("all", lambda ps, g: ps), ("escaped", escaped)):
        f28 = {"apparatus": {"r": r, "source": "a6_unity: r_from_records on train split"},
               "arms": {}, "a6_subset": label}
        f29 = {"meta": {"amendment_1": pilot, "main_alpha": 0.40, "main_seed": HOLDOUT_SEED,
                        "data_template": HOLD_CY, "a6_subset": label}, "arms": {}}
        for arm in ARMS:
            joint = select(joint_runs(root, arm), seed_gains(root, arm))
            if len(joint) < 2:
                print(f"[{label}] {arm}: {len(joint)} joint seeds -> skipped")
                continue
            f28["arms"][arm] = f28_arm(arm, joint, pair_run(root, "R", arm, 0),
                                       pair_run(root, "B", arm, 0), r[arm])
            behav = select([pair_run(root, "B", arm, k) for k in range(3)],
                           seed_gains(root, arm, "B"))
            if len(behav) < 2:
                print(f"[{label}] {arm}: {len(behav)} behaviour-only pairs -> F29 arm skipped")
            else:
                f29["arms"][arm] = f29_arm(arm, joint, behav, hull, r[arm])
            # F10: every coherence number travels with its seed's own gain-over-mean
            g = seed_gains(root, arm)
            f28["arms"][arm]["gain_over_mean_per_seed"] = [
                g[os.path.basename(os.path.dirname(c))] for c in joint]
        json.dump(f28, open(f"{out_dir}/f28_{label}.json", "w"), indent=1)
        json.dump(f29, open(f"{out_dir}/f29_{label}.json", "w"), indent=1)
        print(f"[{label}] wrote f28_{label}.json and f29_{label}.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate-holdout", "measure"])
    ap.add_argument("--root", default="runs/a6")
    ap.add_argument("--out-dir", default="runs/a6/unity")
    a = ap.parse_args()
    generate_holdout() if a.cmd == "generate-holdout" else measure(a.root, a.out_dir)


if __name__ == "__main__":
    main()
