"""A2 pilot summary: Blender re-renders against the stored MuJoCo renders.

Reads the pilot directories written by scripts/a2_blender_render.py under
--root (runs/a2_pilot) and prints, as JSON (also saved to <root>/summary.json):

- R0 repeat determinism: the same scene rendered twice with the same seed,
  pixel for pixel (max |diff| and the share of identical pixels), with
  denoising off and on;
- seed noise: pixel sd from seed 0 against seed 1, against the per-pixel
  sd ACROSS MATERIALS in the stored MuJoCo world (the signal scale: every
  scene of that world, same view index);
- MuJoCo against Blender R1 and R2: mean |diff| per scene, whole image and the
  centre 32 x 32 patch where the box sits;
- time per render, from each run's timings.json.

It also writes <root>/sheet_<scene>.png: rows MuJoCo, R1, R2; columns the 16
views. Descriptive only: this grades nothing.

    python scripts/a2_pilot_compare.py --root runs/a2_pilot \
        --data data/pm_f31fix_loud_cam
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image


def load(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float64)


def views(d: str, sid: str) -> list[np.ndarray]:
    rd = os.path.join(d, sid, "renders")
    return [load(os.path.join(rd, f)) for f in sorted(os.listdir(rd)) if f.endswith(".png")]


def repeat(a: list[np.ndarray], b: list[np.ndarray]) -> dict:
    diff = np.stack([np.abs(x - y) for x, y in zip(a, b)])
    return {"max_abs_diff": float(diff.max()), "share_identical": float((diff == 0).mean())}


def centre(x: np.ndarray, half: int = 16) -> np.ndarray:
    c = x.shape[0] // 2
    return x[c - half:c + half, c - half:c + half]


def material_sd(data: str, n_views: int) -> list[float]:
    """Per view: per-pixel sd across every stored scene, averaged over pixels."""
    sids = [s["scene_id"] for s in json.load(open(os.path.join(data, "manifest.json")))["scenes"]]
    out = []
    for v in range(n_views):
        stack = np.stack([load(os.path.join(data, s, "renders", f"view_{v:03d}.png")) for s in sids])
        out.append(float(stack.std(axis=0).mean()))
    return out


def timing(d: str) -> dict:
    t = json.load(open(os.path.join(d, "timings.json")))
    per = [s for sc in t["scenes"].values() for s in sc["seconds_per_view"]]
    return {"n": len(per), "mean_s": float(np.mean(per)), "max_s": float(np.max(per)),
            "args": t["args"], "script_sha256": t["script_sha256"],
            "view_transform": t.get("view_transform")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/a2_pilot")
    ap.add_argument("--data", default="data/pm_f31fix_loud_cam")
    ap.add_argument("--scenes", nargs="+", default=["test_000078", "train_000228"])
    ap.add_argument("--r0-scene", default="test_000078")
    a = ap.parse_args()
    R = lambda name: os.path.join(a.root, name)  # noqa: E731
    out: dict = {"timing": {n: timing(R(n)) for n in sorted(os.listdir(a.root))
                            if os.path.isfile(os.path.join(R(n), "timings.json"))}}
    s = a.r0_scene
    base = views(R("R1_s0_d0"), s)
    out["R0_denoise_off"] = repeat(base, views(R("R1_s0_d0_rep"), s))
    out["R0_denoise_on"] = repeat(views(R("R1_s0_d1"), s), views(R("R1_s0_d1_rep"), s))
    seed1 = views(R("R1_s1_d0"), s)
    seed_sd = [float(np.sqrt(((x - y) ** 2).mean() / 2.0)) for x, y in zip(base, seed1)]
    mat_sd = material_sd(a.data, len(base))
    out["noise"] = {"seed_sd_per_view_mean": float(np.mean(seed_sd)),
                    "material_sd_per_view_mean": float(np.mean(mat_sd)),
                    "ratio": float(np.mean(seed_sd) / np.mean(mat_sd)),
                    "note": "seed sd = sqrt(mean((seed0 - seed1)^2) / 2) over pixels;"
                            " material sd = per-pixel sd across all stored MuJoCo scenes,"
                            " same view, averaged over pixels"}
    out["vs_mujoco"] = {}
    for sid in a.scenes:
        mj = views(a.data, sid)
        row = {}
        for arm in ("R1", "R2"):
            bl = views(R(f"{arm}_s0_d0"), sid)
            row[arm] = {"mean_abs_diff": float(np.mean([np.abs(x - y).mean() for x, y in zip(mj, bl)])),
                        "centre_mean_abs_diff": float(np.mean([np.abs(centre(x) - centre(y)).mean()
                                                               for x, y in zip(mj, bl)]))}
        row["R1_vs_R2_centre_mean_abs_diff"] = float(np.mean(
            [np.abs(centre(x) - centre(y)).mean()
             for x, y in zip(views(R("R1_s0_d0"), sid), views(R("R2_s0_d0"), sid))]))
        out["vs_mujoco"][sid] = row
        sheet = np.concatenate([np.concatenate(v, axis=1) for v in
                                (mj, views(R("R1_s0_d0"), sid), views(R("R2_s0_d0"), sid))], axis=0)
        Image.fromarray(sheet.astype(np.uint8)).save(os.path.join(a.root, f"sheet_{sid}.png"))
    with open(os.path.join(a.root, "summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
