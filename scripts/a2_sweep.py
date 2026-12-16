"""A2 pilot noise sweep: job lists, the geometric box mask, the analysis, the gate.

Image statistics only (cloud rules abc5c6e and 8e9e47c): no physics label is read
and nothing is scored against physics. Runs in plain Python (numpy, PIL); the
renders come from scripts/a2_blender_render.py.

    python scripts/a2_sweep.py jobs   --data data/pm_f31fix_loud_cam --root runs/a2_pilot/sweep
    python scripts/a2_sweep.py mask   --data data/pm_f31fix_loud_cam --root runs/a2_pilot/sweep
    python scripts/a2_sweep.py analyze --root runs/a2_pilot/sweep
    python scripts/a2_sweep.py gate-jobs  --root runs/a2_pilot/sweep
    python scripts/a2_sweep.py gate-check --root runs/a2_pilot/sweep

Declared lists (fixed before any render):
- signal: every 16th scene of the world's manifest (32 materials), R1, display
  pipeline, all 16 views, 4096 samples, seed 0, OIDN off.
- noise: the first 4 signal materials, seeds 0-3, at 256 / 1024 / 2048 / 4096
  samples, OIDN off (graded) and on (description only).
- gate: test_000078, 16 views, 256 samples, seed 0; and its view 0 with
  threads = 1 (R0 thread check).
Order: OIDN off by rising samples (the 4096 level renders the signal set first),
then the gate and the thread check, then every OIDN-on level.

Grading rule (abc5c6e, 8e9e47c), per grid g in {16, 8} (the block means of
perview_readout.block_features):
- box features: blocks with >= 50 % of their area inside the box's projected
  silhouette (camera rig and the 0.3 m cube at z 0.151; 8 x 8 subsamples per
  pixel), decided from geometry before any rendered pixel is read;
- signal var: per feature, across the 32 signal materials (4096, seed 0);
- noise var: per feature, the mean over the 4 noise materials of the variance
  across seeds 0-3 (ddof 1);
- pass: median over all box features of all 16 views of noise/signal <= 0.05
  at BOTH grids; the chosen level is the lowest passing, OIDN off.
Reported, not graded: the 90th percentile; the data-selected sensitivity cuts
(signal sd >= 1.0 grey, top 25 % by signal var); the common-mode floor test;
time per render; the thread check.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from perview_readout import block_features  # noqa: E402

LEVELS = (256, 1024, 2048, 4096)
SEEDS = (0, 1, 2, 3)
GRIDS = (16, 8)
VIEWS = tuple(range(16))
RES = 128
BOX_HALF = 0.15
BOX_Z = 0.151
FOVY_DEG = 45.0
SUPER = 8
CRITERION = 0.05
GATE_SCENE = "test_000078"


def label(n: int, d: int, s: int) -> str:
    return f"n{n}_d{d}_s{s}"


def out_path(root: str, lab: str, sid: str, v: int) -> str:
    return os.path.join(root, lab, sid, "renders", f"view_{v:03d}.png")


def signal_list(data: str) -> list[str]:
    with open(os.path.join(data, "manifest.json")) as fh:
        sids = [s["scene_id"] for s in json.load(fh)["scenes"]]
    return sids[::16]


def job(data, root, sid, v, n, s, d, lab=None, **extra) -> dict:
    lab = lab or label(n, d, s)
    j = {"data": data, "scene": sid, "arm": "R1", "view": v, "samples": n, "seed": s,
         "denoise": bool(d), "out": out_path(root, lab, sid, v), "group": lab}
    j.update(extra)
    return j


def cmd_jobs(a) -> None:
    data, root = os.path.abspath(a.data), os.path.abspath(a.root)
    sig = signal_list(data)
    noise = sig[:4]
    jobs: list[dict] = []
    for d in (0, 1):
        for n in LEVELS:
            if d == 0 and n == 4096:
                jobs += [job(data, root, sid, v, n, 0, 0) for sid in sig for v in VIEWS]
                seeds = SEEDS[1:]
            else:
                seeds = SEEDS
            jobs += [job(data, root, sid, v, n, s, d) for s in seeds for sid in noise for v in VIEWS]
        if d == 0:
            jobs += [job(data, root, GATE_SCENE, v, 256, 0, 0, lab="gate_n256_d0_s0") for v in VIEWS]
            jobs.append(job(data, root, GATE_SCENE, 0, 256, 0, 0, lab="r0_threads1", threads=1))
    outs = [j["out"] for j in jobs]
    assert len(outs) == len(set(outs)), "duplicate output path"
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "jobs.json"), "w") as fh:
        json.dump(jobs, fh, indent=1)
    with open(os.path.join(root, "lists.json"), "w") as fh:
        json.dump({"signal": sig, "noise": noise, "gate": GATE_SCENE, "levels": LEVELS,
                   "seeds": SEEDS, "views": VIEWS, "grids": GRIDS, "criterion": CRITERION}, fh, indent=1)
    groups: dict[str, int] = {}
    for j in jobs:
        groups[j["group"]] = groups.get(j["group"], 0) + 1
    print(f"{len(jobs)} jobs; signal {len(sig)}, noise {noise}")
    for g, k in groups.items():
        print(f"  {g}: {k}")


# -- geometric box mask ---------------------------------------------------------

def _camera_axes(pos, look_at):
    p, t = np.asarray(pos, float), np.asarray(look_at, float)
    f = t - p
    f /= np.linalg.norm(f)
    up = np.array([0.0, 0.0, 1.0]) - f[2] * f  # world +Z made orthogonal to f
    up /= np.linalg.norm(up)
    right = np.cross(f, up)
    return p, f, up, right


def project(points, pos, look_at, res=RES, fovy_deg=FOVY_DEG):
    """World points -> (u, v) pixel coordinates (u right, v down, origin top-left)."""
    p, f, up, right = _camera_axes(pos, look_at)
    d = np.asarray(points, float) - p
    zc, xc, yc = d @ f, d @ right, d @ up
    if np.any(zc <= 0):
        raise ValueError("point behind the camera")
    k = (res / 2) / math.tan(math.radians(fovy_deg) / 2)
    return np.stack([res / 2 + k * xc / zc, res / 2 - k * yc / zc], 1)


def _hull(pts):
    pts = sorted(map(tuple, pts))
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1])


def silhouette_coverage(pos, look_at, res=RES, sup=SUPER) -> np.ndarray:
    """(res, res) share of each pixel's sup x sup subsamples inside the box silhouette."""
    s = BOX_HALF
    corners = np.array([(x, y, BOX_Z + z) for x in (-s, s) for y in (-s, s) for z in (-s, s)])
    hull = _hull(project(corners, pos, look_at, res))  # counter-clockwise
    g = (np.arange(res * sup) + 0.5) / sup
    U, V = np.meshgrid(g, g)
    inside = np.ones_like(U, dtype=bool)
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        inside &= (b[0] - a[0]) * (V - a[1]) - (b[1] - a[1]) * (U - a[0]) >= 0
    return inside.reshape(res, sup, res, sup).mean(axis=(1, 3))


def box_masks(data: str) -> dict[int, np.ndarray]:
    """grid -> (16 views, g*g*3) boolean: block >= 50 % inside the silhouette."""
    sid = signal_list(data)[0]
    with open(os.path.join(data, sid, "sample.json")) as fh:
        frames = json.load(fh)["appearance"]["frames"]
    cov = np.stack([silhouette_coverage(f["position"], f["look_at"]) for f in frames])
    out = {}
    for g in GRIDS:
        b = cov.reshape(len(frames), g, RES // g, g, RES // g).mean(axis=(2, 4))
        out[g] = np.repeat(b.reshape(len(frames), g * g) >= 0.5, 3, axis=1)
        out[f"cov{g}"] = b
    out["pixel_cov"] = cov
    return out


def cmd_mask(a) -> None:
    m = box_masks(os.path.abspath(a.data))
    root = os.path.abspath(a.root)
    os.makedirs(root, exist_ok=True)
    np.savez(os.path.join(root, "box_mask.npz"), **{str(k): v for k, v in m.items()})
    for g in GRIDS:
        per_view = m[g].reshape(16, g * g, 3)[:, :, 0].sum(1)
        print(f"grid {g}: box blocks per view {per_view.tolist()}, total features {int(m[g].sum())}")


# -- analysis ---------------------------------------------------------------------

def load_views(root: str, lab: str, sid: str) -> np.ndarray:
    return np.stack([np.asarray(Image.open(out_path(root, lab, sid, v)).convert("RGB"))
                     for v in VIEWS])


def feats(root, lab, sids, g) -> np.ndarray:
    imgs = np.stack([load_views(root, lab, s) for s in sids]).astype(np.float64)
    return block_features(imgs, g)  # (B, 16, g*g*3)


def seconds_by_group(root: str) -> dict:
    out: dict[str, list[float]] = {}
    with open(os.path.join(root, "jobs.json")) as fh:
        jobs = json.load(fh)
    for name in ("state_log.jsonl",):
        p = os.path.join(root, name)
        if not os.path.exists(p):
            continue
        for line in open(p):
            r = json.loads(line)
            if r.get("event") == "render":
                out.setdefault(jobs[r["i"]]["group"], []).append(r["seconds"])
    return {k: {"n": len(v), "mean_s": float(np.mean(v))} for k, v in out.items()}


def cmd_analyze(a) -> None:
    root = os.path.abspath(a.root)
    with open(os.path.join(root, "lists.json")) as fh:
        L = json.load(fh)
    mk = np.load(os.path.join(root, "box_mask.npz"))
    report: dict = {"rule": "median over box features (>= 50 % silhouette) of noise var / "
                            "signal var <= 0.05 at both grids", "grids": {}, "levels": {}}
    for g in GRIDS:
        box = mk[str(g)]
        cov = np.repeat(mk[f"cov{g}"].reshape(16, g * g), 3, axis=1)
        S = feats(root, label(4096, 0, 0), L["signal"], g)
        sig_var = S.var(axis=0, ddof=1)
        sig_mean = S.mean(axis=0)
        floor = (cov == 0) & (sig_mean > 10.0)
        report["grids"][g] = {"box_features": int(box.sum()), "floor_features": int(floor.sum()),
                              "box_blocks_per_view": box.reshape(16, g * g, 3)[:, :, 0]
                              .sum(1).astype(int).tolist()}
        sd = np.sqrt(sig_var)
        top25 = sig_var >= np.quantile(sig_var, 0.75)
        for d in (0, 1):
            for n in L["levels"]:
                try:  # a level not yet rendered is reported as missing
                    per_seed = np.stack([feats(root, label(n, d, s), L["noise"], g)
                                         for s in L["seeds"]])
                except FileNotFoundError:
                    report["levels"].setdefault(f"n{n}_d{d}", {})[f"g{g}"] = "missing"
                    continue
                noise_var = per_seed.var(axis=0, ddof=1).mean(axis=0)  # (16, D)
                across_mat = per_seed.var(axis=1, ddof=1).mean(axis=0)  # fixed seed
                r = noise_var / sig_var
                row = report["levels"].setdefault(f"n{n}_d{d}", {})
                row[f"g{g}"] = {
                    "median": float(np.median(r[box])), "p90": float(np.quantile(r[box], 0.9)),
                    "pass": bool(np.median(r[box]) <= CRITERION) if d == 0 else None,
                    "sens_sd_ge_1": {"n": int((sd >= 1.0).sum()),
                                     "median": float(np.median(r[sd >= 1.0]))},
                    "sens_top25": {"n": int(top25.sum()), "median": float(np.median(r[top25]))},
                    "common_mode_floor": float(np.nanmedian(across_mat[floor] / noise_var[floor])),
                }
    chosen = None
    for n in L["levels"]:
        row = report["levels"].get(f"n{n}_d0", {})
        if all(isinstance(row.get(f"g{g}"), dict) and row[f"g{g}"]["pass"] for g in GRIDS):
            chosen = n
            break
    report["chosen_samples"] = chosen
    report["seconds"] = seconds_by_group(root)
    try:
        a0 = np.asarray(Image.open(out_path(root, "gate_n256_d0_s0", GATE_SCENE, 0)).convert("RGB"))
        a1 = np.asarray(Image.open(out_path(root, "r0_threads1", GATE_SCENE, 0)).convert("RGB"))
        report["r0_threads1_vs_auto"] = {"max_abs_diff": int(np.abs(a0.astype(int) - a1).max()),
                                         "identical": bool((a0 == a1).all())}
    except FileNotFoundError:
        report["r0_threads1_vs_auto"] = "missing"
    with open(os.path.join(root, "sweep_report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))


# -- gate (safeguard B) -----------------------------------------------------------

def cmd_gate_jobs(a) -> None:
    root = os.path.abspath(a.root)
    with open(os.path.join(root, "jobs.json")) as fh:
        jobs = json.load(fh)
    hroot = root + "_headless"
    # Sweep jobs carry a "group"; A2 full-run jobs (a2_assemble_world.py jobs) do not,
    # and there the gate adds every view of GATE_SCENE (safeguard B, 7ab2662).
    pick = [i for i, j in enumerate(jobs) if i % 64 == 0
            or j.get("group") == "gate_n256_d0_s0"
            or ("group" not in j and j["scene"] == GATE_SCENE)]
    hj = []
    for i in pick:
        j = dict(jobs[i])
        j["out"] = j["out"].replace(root, hroot, 1)
        j["live_index"] = i
        hj.append(j)
    with open(os.path.join(root, "gate_jobs.json"), "w") as fh:
        json.dump(hj, fh, indent=1)
    print(f"{len(hj)} gate jobs -> {hroot}")


def cmd_gate_check(a) -> None:
    root = os.path.abspath(a.root)
    with open(os.path.join(root, "gate_jobs.json")) as fh:
        hj = json.load(fh)
    bad = []
    for j in hj:
        live = j["out"].replace(root + "_headless", root, 1)
        x = np.asarray(Image.open(live).convert("RGB")).astype(int)
        y = np.asarray(Image.open(j["out"]).convert("RGB")).astype(int)
        if not (x == y).all():
            bad.append({"live_index": j["live_index"], "max_abs_diff": int(np.abs(x - y).max())})
    res = {"n": len(hj), "identical": len(hj) - len(bad), "differing": bad, "pass": not bad}
    with open(os.path.join(root, "gate_report.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


def cmd_cone(a) -> None:
    """Is the edge of MuJoCo's spot cone (cutoff 45 deg from z = 3: the floor
    circle r = 3 m) in frame, and how big is the step across it? Grey levels
    just inside (r = 2.85) minus just outside (r = 3.15), along each in-frame
    angle, in the stored MuJoCo images and in the Blender gate renders."""
    data, root = os.path.abspath(a.data), os.path.abspath(a.root)
    with open(os.path.join(data, GATE_SCENE, "sample.json")) as fh:
        frames = json.load(fh)["appearance"]["frames"]
    th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    ring = lambda r: np.stack([r * np.cos(th), r * np.sin(th), np.zeros_like(th)], 1)  # noqa: E731
    out = {}
    def front(pts, pos, look_at):
        p, fwd, _, _ = _camera_axes(pos, look_at)
        return (pts - p) @ fwd > 0.05  # the cameras sit inside the r = 3 m circle
    for f in frames:
        v = f["index"]
        rin, rout = ring(2.85), ring(3.15)
        vis = front(rin, f["position"], f["look_at"]) & front(rout, f["position"], f["look_at"])
        pin = np.full((len(th), 2), -1.0)
        pout = np.full((len(th), 2), -1.0)
        if vis.any():
            pin[vis] = project(rin[vis], f["position"], f["look_at"])
            pout[vis] = project(rout[vis], f["position"], f["look_at"])
        ok = vis & np.all((pin >= 0) & (pin < RES) & (pout >= 0) & (pout < RES), axis=1)
        row = {"in_frame_angles": int(ok.sum())}
        for name, path in (("mujoco", os.path.join(data, GATE_SCENE, "renders", f["file"])),
                           ("blender", out_path(root, "gate_n256_d0_s0", GATE_SCENE, v))):
            img = np.asarray(Image.open(path).convert("L")).astype(float)
            if ok.any():
                vi = img[pin[ok, 1].astype(int), pin[ok, 0].astype(int)]
                vo = img[pout[ok, 1].astype(int), pout[ok, 0].astype(int)]
                row[name] = {"inside": float(vi.mean()), "outside": float(vo.mean()),
                             "step": float((vi - vo).mean())}
        out[v] = row
    with open(os.path.join(root, "cone_report.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


WORST_SCENE = "test_000078"  # metallic 0.986: the glossiest box in the pilot


def cmd_select_smooth(a) -> None:
    """Cloud f48083f: the smooth-metal row, chosen by parameters before rendering:
    the scene with the highest metallic among roughness <= 0.2 and
    transmission < 0.2, over the whole world's manifest."""
    data = os.path.abspath(a.data)
    with open(os.path.join(data, "manifest.json")) as fh:
        sids = [s["scene_id"] for s in json.load(fh)["scenes"]]
    ok = []
    for sid in sids:
        with open(os.path.join(data, sid, "sample.json")) as fh:
            p = json.load(fh)["material_truth"]["appearance_params"]
        if p["roughness"] <= 0.2 and p["transmission"] < 0.2:
            ok.append((p["metallic"], sid, p))
    if not ok:
        print("no scene meets roughness <= 0.2 and transmission < 0.2")
        return
    ok.sort(reverse=True)
    m, sid, p = ok[0]
    print(json.dumps({"filter": "roughness <= 0.2 and transmission < 0.2; max metallic",
                      "n_eligible": len(ok), "chosen": sid,
                      "params": {k: p[k] for k in ("metallic", "roughness", "transmission",
                                                    "base_color")},
                      "runners_up": [(s, round(x, 3)) for x, s, _ in ok[1:4]]}, indent=1))


def cmd_worst_jobs(a) -> None:
    """Cloud 96e75c6 / f48083f: a worst-case box (default test_000078), seeds 0-3
    at 256, 16 views."""
    data, root = os.path.abspath(a.data), os.path.abspath(a.root)
    sid = a.scene or WORST_SCENE
    jobs = [job(data, root, sid, v, 256, s, 0, lab=f"worst_n256_d0_s{s}")
            for s in SEEDS for v in VIEWS]
    name = "jobs_worst.json" if sid == WORST_SCENE else f"jobs_worst_{sid}.json"
    with open(os.path.join(root, name), "w") as fh:
        json.dump(jobs, fh, indent=1)
    print(f"{len(jobs)} worst-case jobs ({sid}) -> {name}")


def cmd_permat(a) -> None:
    """Cloud 96e75c6 checks 1 and 2: per-material noise ratios at 256 (OIDN off),
    each against the same 32-material signal variance, with the materials'
    appearance parameters. Descriptive; grades nothing."""
    data, root = os.path.abspath(a.data), os.path.abspath(a.root)
    with open(os.path.join(root, "lists.json")) as fh:
        L = json.load(fh)
    mk = np.load(os.path.join(root, "box_mask.npz"))
    rows: dict = {}
    mats = [(sid, lambda s: label(256, 0, s)) for sid in L["noise"]]
    wdir = os.path.join(root, "worst_n256_d0_s0")
    for sid in sorted(os.listdir(wdir)) if os.path.isdir(wdir) else []:
        mats.append((sid, lambda s: f"worst_n256_d0_s{s}"))
    for g in GRIDS:
        box = mk[str(g)]
        sig_var = feats(root, label(4096, 0, 0), L["signal"], g).var(axis=0, ddof=1)
        for sid, lab in mats:
            try:
                per_seed = np.stack([feats(root, lab(s), [sid], g)[0] for s in L["seeds"]])
            except FileNotFoundError:
                continue
            r = per_seed.var(axis=0, ddof=1) / sig_var
            with open(os.path.join(data, sid, "sample.json")) as fh:
                p = json.load(fh)["material_truth"]["appearance_params"]
            e = rows.setdefault(sid, {k: round(p[k], 3) for k in ("metallic", "roughness",
                                                                  "transmission")})
            e[f"g{g}"] = {"median": float(np.median(r[box])),
                          "p90": float(np.quantile(r[box], 0.9))}
    with open(os.path.join(root, "permat_report.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    print(json.dumps(rows, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["jobs", "mask", "analyze", "gate-jobs", "gate-check", "cone",
                                    "worst-jobs", "permat", "select-smooth"])
    ap.add_argument("--scene", help="worst-jobs: the scene (default test_000078)")
    ap.add_argument("--data", default="data/pm_f31fix_loud_cam")
    ap.add_argument("--root", default="runs/a2_pilot/sweep")
    a = ap.parse_args()
    {"jobs": cmd_jobs, "mask": cmd_mask, "analyze": cmd_analyze,
     "gate-jobs": cmd_gate_jobs, "gate-check": cmd_gate_check, "cone": cmd_cone,
     "worst-jobs": cmd_worst_jobs, "permat": cmd_permat,
     "select-smooth": cmd_select_smooth}[a.cmd](a)


if __name__ == "__main__":
    main()
