"""Relabel a world's train/test split with a different region holdout (A4,
docs/HOLDOUT_KIND.md). Every scene keeps its images and physics: each scene directory in
the new world holds a rewritten sample.json (only "split" changes) and symlinks to
everything else in the source scene directory. Scene ids, and so their old train_/test_
prefixes, are unchanged; the loader reads the split from sample.json and the manifest,
never from the id.

    python scripts/a4_relabel_world.py --source data/pm_f31fix_loud_cam \
        --dest data/pm_f31fix_loud_cam_int --holdout interpolation

Refuses to write into an existing path.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pseudomarble.splits import (  # noqa: E402
    DEFAULT_REGION_HOLDOUT,
    EXTRAPOLATION_REGION_HOLDOUT,
    RegionHoldout,
)

HOLDOUTS = {"interpolation": DEFAULT_REGION_HOLDOUT, "extrapolation": EXTRAPOLATION_REGION_HOLDOUT}


def relabel(source: str, dest: str, holdout: RegionHoldout) -> dict:
    source = os.path.abspath(source)
    if os.path.exists(dest):
        raise FileExistsError(dest)
    manifest = json.load(open(os.path.join(source, "manifest.json")))
    os.makedirs(dest)
    counts = {"train": 0, "test": 0}
    for entry in manifest["scenes"]:
        sid = entry["scene_id"]
        src_dir, dst_dir = os.path.join(source, sid), os.path.join(dest, sid)
        record = json.load(open(os.path.join(src_dir, "sample.json")))
        split = holdout.label(record["physics"]["normalized"], entry.get("shape", "box"))
        record["split"] = entry["split"] = split
        counts[split] += 1
        os.makedirs(dst_dir)
        with open(os.path.join(dst_dir, "sample.json"), "w") as fh:
            json.dump(record, fh)
        for name in os.listdir(src_dir):
            if name != "sample.json":
                os.symlink(os.path.join(src_dir, name), os.path.join(dst_dir, name))
    manifest["split_summary"] = {"n_train": counts["train"], "n_test": counts["test"],
                                 "n_scenes": len(manifest["scenes"])}
    region = dataclasses.asdict(holdout)
    manifest["holdout_region"] = {k: (list(v) if v else []) if k != "kind" else v
                                  for k, v in region.items() if k != "shapes"}
    manifest["relabeled_from"] = source
    with open(os.path.join(dest, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    return manifest["split_summary"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--holdout", choices=sorted(HOLDOUTS), default="interpolation")
    a = ap.parse_args()
    print(json.dumps(relabel(a.source, a.dest, HOLDOUTS[a.holdout])))


if __name__ == "__main__":
    main()
