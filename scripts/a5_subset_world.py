"""Build one A5 training-set level (docs/DATA_SCALING.md §3) from a 2048-scene world.

Scenes with index < --max-index are kept. The interior box (splits.DEFAULT_REGION_HOLDOUT)
is the test set **only among the original 512 scenes** (index < 512, the A4 test set);
interior-box scenes with index >= 512 are dropped, so every level shares one test set and
one training-set hole. Everything else trains. Images and other files are symlinked; only
sample.json's "split" is rewritten (as a4_relabel_world does).

    python scripts/a5_subset_world.py --source data/pm_a5_loud_2048 \
        --dest data/pm_a5_loud_L3 --max-index 2048
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pseudomarble.splits import DEFAULT_REGION_HOLDOUT as INTERIOR  # noqa: E402

TEST_POOL = 512  # the original world's scenes; the A4 test set lives here


def label(index: int, essence_norm: dict, shape: str) -> str | None:
    inside = INTERIOR.contains(essence_norm, shape)
    if not inside:
        return "train"
    return "test" if index < TEST_POOL else None


def build(source: str, dest: str, max_index: int) -> dict:
    source = os.path.abspath(source)
    if os.path.exists(dest):
        raise FileExistsError(dest)
    manifest = json.load(open(os.path.join(source, "manifest.json")))
    os.makedirs(dest)
    kept, counts = [], {"train": 0, "test": 0, "dropped": 0}
    for entry in manifest["scenes"]:
        sid = entry["scene_id"]
        index = int(sid.rsplit("_", 1)[1])
        if index >= max_index:
            continue
        src_dir = os.path.join(source, sid)
        record = json.load(open(os.path.join(src_dir, "sample.json")))
        split = label(index, record["physics"]["normalized"], entry.get("shape", "box"))
        if split is None:
            counts["dropped"] += 1
            continue
        record["split"] = entry["split"] = split
        counts[split] += 1
        kept.append(entry)
        dst_dir = os.path.join(dest, sid)
        os.makedirs(dst_dir)
        with open(os.path.join(dst_dir, "sample.json"), "w") as fh:
            json.dump(record, fh)
        for name in os.listdir(src_dir):
            if name != "sample.json":
                os.symlink(os.path.join(src_dir, name), os.path.join(dst_dir, name))
    manifest["scenes"] = kept
    manifest["split_summary"] = {"n_train": counts["train"], "n_test": counts["test"],
                                 "n_scenes": len(kept), "n_dropped_interior": counts["dropped"]}
    manifest["holdout_region"] = {"kind": "interpolation, test pool = index < 512",
                                  "friction": list(INTERIOR.friction),
                                  "restitution": list(INTERIOR.restitution)}
    manifest["subset_of"] = {"source": source, "max_index": max_index}
    with open(os.path.join(dest, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    return manifest["split_summary"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--max-index", type=int, required=True)
    a = ap.parse_args()
    print(json.dumps(build(a.source, a.dest, a.max_index)))


if __name__ == "__main__":
    main()
