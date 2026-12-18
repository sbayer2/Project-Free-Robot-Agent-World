"""Assemble an A2 Blender world: the stored world with only its renders replaced.

A2 (docs/RENDERER_ROBUSTNESS.md) reads the same readouts on a Blender re-render
of a stored world, e.g. data/pm_f31fix_loud_cam -> data/pm_f31fix_loud_cam_cyR1.
Everything except the 16 view PNGs per scene must be the source world's bytes:
manifest.json, every sample.json (physics, behavior, camera frames, material
truth). This script guarantees that and checks it.

    # 1. the render jobs for scripts/a2_blender_render.py (live or headless)
    python scripts/a2_assemble_world.py jobs --source data/pm_f31fix_loud_cam \
        --arm R1 --renders runs/a2/loud_cam_R1 --out runs/a2/loud_cam_R1/jobs.json
    # 2. after rendering: build the world (refuses if any render is missing or sized wrong)
    python scripts/a2_assemble_world.py assemble --source data/pm_f31fix_loud_cam \
        --renders runs/a2/loud_cam_R1 --dest data/pm_f31fix_loud_cam_cyR1
    # 3. an independent check (also run by assemble)
    python scripts/a2_assemble_world.py verify --source data/pm_f31fix_loud_cam \
        --dest data/pm_f31fix_loud_cam_cyR1

Standard library only. A provenance record goes BESIDE the world
(<dest>.assembly.json), so the world itself holds nothing the source lacks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys

PNG_SIG = b"\x89PNG\r\n\x1a\n"


def png_size(path: str) -> tuple[int, int]:
    """(width, height) from a PNG's IHDR chunk."""
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != PNG_SIG or head[12:16] != b"IHDR":
        raise ValueError(f"not a PNG: {path}")
    return struct.unpack(">II", head[16:24])


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scenes(source: str) -> list[str]:
    with open(os.path.join(source, "manifest.json")) as fh:
        return [s["scene_id"] for s in json.load(fh)["scenes"]]


def frames(source: str, sid: str) -> list[dict]:
    with open(os.path.join(source, sid, "sample.json")) as fh:
        return json.load(fh)["appearance"]["frames"]


def is_render(rel: str) -> bool:
    parts = rel.split(os.sep)
    return len(parts) == 3 and parts[1] == "renders" and parts[2].endswith(".png")


def walk(root: str) -> list[str]:
    out = []
    for d, _, files in os.walk(root):
        for f in files:
            out.append(os.path.relpath(os.path.join(d, f), root))
    return sorted(out)


def make_jobs(source: str, arm: str, renders: str, samples: int = 256, seed: int = 0) -> list[dict]:
    source, renders = os.path.abspath(source), os.path.abspath(renders)
    jobs = []
    for sid in scenes(source):
        for f in frames(source, sid):
            jobs.append({"data": source, "scene": sid, "arm": arm, "view": f["index"],
                         "samples": samples, "seed": seed, "denoise": False,
                         "out": os.path.join(renders, sid, "renders", f["file"])})
    return jobs


def verify(source: str, dest: str) -> list[str]:
    """Problems (empty = good): every non-image file of either tree must exist in
    both and be byte-identical; the render file names must match per scene."""
    problems = []
    src, dst = set(walk(source)), set(walk(dest))
    for rel in sorted(src | dst):
        if is_render(rel):
            if rel not in src:
                problems.append(f"extra render: {rel}")
            elif rel not in dst:
                problems.append(f"missing render: {rel}")
            continue
        if rel not in dst:
            problems.append(f"missing file: {rel}")
        elif rel not in src:
            problems.append(f"extra file: {rel}")
        elif sha256(os.path.join(source, rel)) != sha256(os.path.join(dest, rel)):
            problems.append(f"differs from source: {rel}")
    return problems


def assemble(source: str, renders: str, dest: str) -> dict:
    source, renders, dest = (os.path.abspath(p) for p in (source, renders, dest))
    if os.path.exists(dest):
        raise FileExistsError(f"{dest} exists; assemble writes a new world only")
    plan = []  # check every render before writing anything
    for sid in scenes(source):
        for f in frames(source, sid):
            want = os.path.join(source, sid, "renders", f["file"])
            got = os.path.join(renders, sid, "renders", f["file"])
            if not os.path.isfile(got):
                raise FileNotFoundError(f"missing render: {got}")
            if png_size(got) != png_size(want):
                raise ValueError(f"size {png_size(got)} != source {png_size(want)}: {got}")
            plan.append((sid, f["file"], got))
    tmp = dest + ".partial"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    for rel in walk(source):
        if not is_render(rel):
            os.makedirs(os.path.dirname(os.path.join(tmp, rel)) or tmp, exist_ok=True)
            shutil.copyfile(os.path.join(source, rel), os.path.join(tmp, rel))
    for sid, name, got in plan:
        out = os.path.join(tmp, sid, "renders", name)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copyfile(got, out)
    problems = verify(source, tmp)
    if problems:
        raise RuntimeError("assembled world fails verify: " + "; ".join(problems[:5]))
    os.rename(tmp, dest)
    record = {"source": source, "renders": renders, "dest": dest,
              "source_manifest_sha256": sha256(os.path.join(source, "manifest.json")),
              "n_scenes": len(scenes(source)), "n_renders": len(plan),
              "non_image_files_identical": len([r for r in walk(source) if not is_render(r)])}
    with open(dest + ".assembly.json", "w") as fh:
        json.dump(record, fh, indent=1)
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["jobs", "assemble", "verify"])
    ap.add_argument("--source", required=True)
    ap.add_argument("--renders")
    ap.add_argument("--dest")
    ap.add_argument("--arm", choices=["R1", "R2"])
    ap.add_argument("--out")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "jobs":
        jobs = make_jobs(a.source, a.arm, a.renders, a.samples, a.seed)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump(jobs, fh, indent=1)
        print(f"{len(jobs)} jobs -> {a.out}")
        return 0
    if a.cmd == "assemble":
        print(json.dumps(assemble(a.source, a.renders, a.dest), indent=1))
        return 0
    problems = verify(a.source, a.dest)
    print("\n".join(problems) or "verify: identical except renders")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
