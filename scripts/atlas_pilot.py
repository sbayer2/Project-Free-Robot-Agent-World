"""B-prime: a descriptive World Labs Atlas pilot (cloud design 919b86e).

Question (descriptive only, nothing graded): when Atlas generates a world from
one of our stored MuJoCo renders, does a shiny box keep a highlight, and does it
move with the view (view-dependent) or stay painted on, compared with a matte
box? Atlas GENERATES a scene around its input (its own camera, depth and novel
views); it does not reconstruct our 16 calibrated views, so nothing here bears on
the A2 renderer question, and it is not Marble.

This script only DECLARES the inputs, before any Atlas call, from appearance
parameters and stored pixels (no physics label is read):

- shiny: transmission < 0.2 and roughness <= 0.3, the 3 highest metallic;
- matte: transmission < 0.2 and roughness >= 0.7, the 3 lowest metallic;
- per scene, the stored 128 px MuJoCo view with the largest box-patch
  (max - median) grey level, the box patch being the geometric silhouette
  (pixels >= 50 % inside the projected cube; scripts/a2_sweep.py).

It writes <out>/inputs.json and copies each chosen PNG to <out>/inputs/.
Atlas resamples inputs to its own 720p-class grid.

    python scripts/atlas_pilot.py declare --data data/pm_f31fix_loud_cam --out runs/atlas_pilot
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from a2_sweep import silhouette_coverage  # noqa: E402


def load_params(data: str) -> list[tuple[str, dict]]:
    with open(os.path.join(data, "manifest.json")) as fh:
        sids = [s["scene_id"] for s in json.load(fh)["scenes"]]
    out = []
    for sid in sids:
        with open(os.path.join(data, sid, "sample.json")) as fh:
            out.append((sid, json.load(fh)["material_truth"]["appearance_params"]))
    return out


def highlight_view(data: str, sid: str) -> tuple[int, list[float]]:
    with open(os.path.join(data, sid, "sample.json")) as fh:
        frames = json.load(fh)["appearance"]["frames"]
    scores = []
    for f in frames:
        sil = silhouette_coverage(f["position"], f["look_at"]) >= 0.5
        grey = np.asarray(Image.open(os.path.join(data, sid, "renders", f["file"])).convert("L"),
                          dtype=float)
        box = grey[sil]
        scores.append(float(box.max() - np.median(box)))
    return int(np.argmax(scores)), scores


def cmd_declare(a) -> None:
    data, out = os.path.abspath(a.data), os.path.abspath(a.out)
    rows = [(sid, p) for sid, p in load_params(data) if p["transmission"] < 0.2]
    shiny = sorted([r for r in rows if r[1]["roughness"] <= 0.3],
                   key=lambda r: -r[1]["metallic"])[:3]
    matte = sorted([r for r in rows if r[1]["roughness"] >= 0.7],
                   key=lambda r: r[1]["metallic"])[:3]
    os.makedirs(os.path.join(out, "inputs"), exist_ok=True)
    chosen = []
    for group, rs in (("shiny", shiny), ("matte", matte)):
        for sid, p in rs:
            v, scores = highlight_view(data, sid)
            src = os.path.join(data, sid, "renders", f"view_{v:03d}.png")
            dst = os.path.join(out, "inputs", f"{group}_{sid}_view_{v:03d}.png")
            shutil.copyfile(src, dst)
            chosen.append({"group": group, "scene": sid, "view": v,
                           "params": {k: p[k] for k in ("metallic", "roughness", "transmission",
                                                        "base_color")},
                           "highlight_score": scores[v], "scores_all_views": scores,
                           "input_png": dst})
    decl = {"rules": {"shiny": "transmission < 0.2, roughness <= 0.3, top 3 metallic",
                      "matte": "transmission < 0.2, roughness >= 0.7, bottom 3 metallic",
                      "view": "argmax over 16 stored MuJoCo views of box-patch (max - median) "
                              "grey, box patch = silhouette coverage >= 0.5"},
            "n_eligible": {"shiny": sum(r[1]["roughness"] <= 0.3 for r in rows),
                           "matte": sum(r[1]["roughness"] >= 0.7 for r in rows)},
            "chosen": chosen}
    with open(os.path.join(out, "inputs.json"), "w") as fh:
        json.dump(decl, fh, indent=1)
    for c in chosen:
        print(f"{c['group']:5s} {c['scene']}: metallic {c['params']['metallic']:.3f} "
              f"roughness {c['params']['roughness']:.3f} transmission "
              f"{c['params']['transmission']:.3f} | view {c['view']:2d} "
              f"(highlight {c['highlight_score']:.0f} grey)")
    print("eligible:", decl["n_eligible"])


BLENDER_RES = 720
BLENDER_SAMPLES = 4096


def cmd_blender_jobs(a) -> None:
    """Owner's choice: "use Blender renders for the Atlas test". The MuJoCo inputs
    show no shiny/matte difference (no visible gloss; bright tops on every box), so
    the inputs become Blender R1 renders of the same six scenes and views (display
    pipeline, seed 0, OIDN off) at 4096 samples, rendered at 720 x 720 so Atlas,
    which resamples to a 720p-class grid, gets a sharp box. Same camera and
    framing as the 128 px renders (square image, vertical FOV 45 degrees). Jobs
    for scripts/a2_blender_render.py, run with res = 720."""
    data, out = os.path.abspath(a.data), os.path.abspath(a.out)
    with open(os.path.join(out, "inputs.json")) as fh:
        decl = json.load(fh)
    jobs = []
    for c in decl["chosen"]:
        jobs.append({"data": data, "scene": c["scene"], "arm": "R1", "view": c["view"],
                     "samples": BLENDER_SAMPLES, "seed": 0, "denoise": False,
                     "out": os.path.join(out, "inputs_blender", f"{c['group']}_{c['scene']}",
                                         "renders", f"view_{c['view']:03d}.png"),
                     "group": c["group"]})
    with open(os.path.join(out, "jobs_inputs_blender.json"), "w") as fh:
        json.dump(jobs, fh, indent=1)
    decl["source"] = {"renderer": "Blender R1 (scripts/a2_blender_render.py)", "pipeline": "display",
                      "res": BLENDER_RES, "samples": BLENDER_SAMPLES, "seed": 0, "denoise": False,
                      "reason": "MuJoCo inputs show no shiny/matte difference",
                      "inputs": [j["out"] for j in jobs]}
    with open(os.path.join(out, "inputs.json"), "w") as fh:
        json.dump(decl, fh, indent=1)
    print(f"{len(jobs)} Blender input jobs at {BLENDER_RES} px, {BLENDER_SAMPLES} samples")


def spz_header(raw: bytes) -> dict:
    """Parse an SPZ header from the first bytes of a (gzipped) .spz file.
    SPZ: gzip stream; inside, a 16-byte little-endian header: magic 'NGSP'
    (0x5053474e), version u32, numPoints u32, shDegree u8, fractionalBits u8,
    flags u8, reserved u8."""
    import struct
    import zlib
    body = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw)
    magic, version, n, sh, frac, flags, _res = struct.unpack("<IIIBBBB", body[:16])
    return {"magic_ok": magic == 0x5053474E, "version": version, "num_points": n,
            "sh_degree": sh, "fractional_bits": frac, "flags": flags}


def cmd_spz_header(a) -> None:
    """Cloud 88d3c34: does Atlas's raw splat asset carry higher-order spherical
    harmonics that the Blender import drops? Fetch only the first 64 KB of each
    world's .spz through the job JSON's signed URL (never printed or saved),
    and record the header. Owner's go: "download and push"."""
    import glob
    import urllib.request
    out = os.path.abspath(a.out)
    rows = {}
    for path in sorted(glob.glob(os.path.join(out, "jobs", "*.json"))):
        with open(path) as fh:
            job = json.load(fh)
        tag = os.path.basename(path).split("_")[0]
        url = (job.get("splat") or {}).get("url")
        if not url:
            rows[tag] = {"error": "no splat url"}
            continue
        if not url.startswith("https://"):
            rows[tag] = {"error": "splat url is not https"}
            continue
        req = urllib.request.Request(url, headers={"Range": "bytes=0-65535"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:  # nosec B310 - https checked above
                raw = resp.read(65536)
                status = resp.status
        except Exception as e:  # report the failure without the URL
            rows[tag] = {"error": type(e).__name__ + ": " + str(getattr(e, "code", ""))}
            continue
        h = spz_header(raw)
        h.update({"job": job["id"], "http_status": status, "bytes_read": len(raw),
                  "asset_count_in_job": (job.get("splat") or {}).get("count")})
        rows[tag] = h
    with open(os.path.join(out, "spz_headers.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    for tag, h in rows.items():
        print(tag, h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["declare", "blender-jobs", "spz-header"])
    ap.add_argument("--data", default="data/pm_f31fix_loud_cam")
    ap.add_argument("--out", default="runs/atlas_pilot")
    a = ap.parse_args()
    {"declare": cmd_declare, "blender-jobs": cmd_blender_jobs,
     "spz-header": cmd_spz_header}[a.cmd](a)


if __name__ == "__main__":
    main()
