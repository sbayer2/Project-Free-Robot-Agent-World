"""A4 relabel: only the split changes; images are symlinked, never copied."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
R = pytest.importorskip("a4_relabel_world")


def make_world(root, norms):
    scenes = []
    for i, n in enumerate(norms):
        sid = f"train_{i:06d}"
        os.makedirs(os.path.join(root, sid, "renders"))
        open(os.path.join(root, sid, "renders", "v0.png"), "wb").write(b"png%d" % i)
        json.dump({"scene_id": sid, "split": "train", "physics": {"normalized": n}},
                  open(os.path.join(root, sid, "sample.json"), "w"))
        scenes.append({"scene_id": sid, "split": "train", "shape": "box"})
    manifest = os.path.join(root, "manifest.json")
    json.dump({"scenes": scenes, "split_summary": {}}, open(manifest, "w"))


def test_relabel_interior(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    inside = {"density": 0.9, "friction": 0.6, "restitution": 0.7}
    outside = {"density": 0.9, "friction": 0.2, "restitution": 0.7}
    make_world(str(src), [inside, outside])
    summary = R.relabel(str(src), str(dst), R.HOLDOUTS["interpolation"])
    assert summary == {"n_train": 1, "n_test": 1, "n_scenes": 2}
    m = json.load(open(dst / "manifest.json"))
    assert [e["split"] for e in m["scenes"]] == ["test", "train"]
    assert m["holdout_region"]["kind"] == "interpolation"
    rec = json.load(open(dst / "train_000000" / "sample.json"))
    assert rec["split"] == "test" and rec["physics"]["normalized"] == inside
    link = dst / "train_000000" / "renders"
    assert link.is_symlink() and (link / "v0.png").read_bytes() == b"png0"


def test_refuses_existing_dest(tmp_path):
    src = tmp_path / "src"
    make_world(str(src), [{"density": 0.1, "friction": 0.1, "restitution": 0.1}])
    os.makedirs(tmp_path / "dst")
    with pytest.raises(FileExistsError):
        R.relabel(str(src), str(tmp_path / "dst"), R.HOLDOUTS["interpolation"])
