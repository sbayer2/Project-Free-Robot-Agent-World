"""scripts/a2_assemble_world.py on a synthetic two-scene world: every non-image
file of an assembled A2 world is the source's bytes, only the renders change,
and a missing, mis-sized, extra or altered file is refused or reported."""

import json
import os
import struct
import sys
import zlib

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
A = pytest.importorskip("a2_assemble_world")


def png(path, w=4, h=4, value=0):
    """A valid w x h 8-bit RGB PNG filled with one grey level, stdlib only."""
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    raw = b"".join(b"\x00" + bytes([value]) * (3 * w) for _ in range(h))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def world(root, sids=("train_000000", "test_000001"), views=2):
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "manifest.json"), "w") as fh:
        json.dump({"version": 2, "scenes": [{"scene_id": s} for s in sids]}, fh)
    for s in sids:
        frames = [{"index": v, "file": f"view_{v:03d}.png"} for v in range(views)]
        os.makedirs(os.path.join(root, s), exist_ok=True)
        with open(os.path.join(root, s, "sample.json"), "w") as fh:
            json.dump({"scene_id": s, "appearance": {"frames": frames},
                       "physics": {"raw": {"friction": 0.5}}}, fh)
        for v in range(views):
            png(os.path.join(root, s, "renders", f"view_{v:03d}.png"), value=10)
    return root


def renders(root, sids=("train_000000", "test_000001"), views=2, w=4):
    for s in sids:
        for v in range(views):
            png(os.path.join(root, s, "renders", f"view_{v:03d}.png"), w=w, h=w, value=200)
    return root


def read(p):
    with open(p, "rb") as fh:
        return fh.read()


def test_assembled_world_keeps_every_non_image_byte_and_swaps_only_renders(tmp_path):
    src = world(str(tmp_path / "src"))
    rnd = renders(str(tmp_path / "rnd"))
    rec = A.assemble(src, rnd, str(tmp_path / "dst"))
    dst = str(tmp_path / "dst")
    assert rec["n_scenes"] == 2 and rec["n_renders"] == 4 and rec["non_image_files_identical"] == 3
    assert A.verify(src, dst) == []
    for rel in ("manifest.json", "train_000000/sample.json", "test_000001/sample.json"):
        assert read(os.path.join(src, rel)) == read(os.path.join(dst, rel))
    got = read(os.path.join(dst, "train_000000", "renders", "view_001.png"))
    assert got == read(os.path.join(rnd, "train_000000", "renders", "view_001.png"))
    assert got != read(os.path.join(src, "train_000000", "renders", "view_001.png"))
    assert os.path.isfile(dst + ".assembly.json")  # provenance beside, not inside
    assert not os.path.exists(os.path.join(dst, "assembly.json"))


def test_a_missing_render_is_refused_before_anything_is_written(tmp_path):
    src = world(str(tmp_path / "src"))
    rnd = renders(str(tmp_path / "rnd"))
    os.remove(os.path.join(rnd, "test_000001", "renders", "view_000.png"))
    with pytest.raises(FileNotFoundError):
        A.assemble(src, rnd, str(tmp_path / "dst"))
    assert not os.path.exists(tmp_path / "dst")


def test_a_render_of_the_wrong_size_is_refused(tmp_path):
    src = world(str(tmp_path / "src"))
    rnd = renders(str(tmp_path / "rnd"), w=8)
    with pytest.raises(ValueError):
        A.assemble(src, rnd, str(tmp_path / "dst"))


def test_an_existing_destination_is_never_overwritten(tmp_path):
    src = world(str(tmp_path / "src"))
    rnd = renders(str(tmp_path / "rnd"))
    os.makedirs(tmp_path / "dst")
    with pytest.raises(FileExistsError):
        A.assemble(src, rnd, str(tmp_path / "dst"))


def test_verify_reports_an_altered_missing_or_extra_file(tmp_path):
    src = world(str(tmp_path / "src"))
    rnd = renders(str(tmp_path / "rnd"))
    dst = str(tmp_path / "dst")
    A.assemble(src, rnd, dst)
    with open(os.path.join(dst, "train_000000", "sample.json"), "a") as fh:
        fh.write(" ")
    os.remove(os.path.join(dst, "manifest.json"))
    with open(os.path.join(dst, "test_000001", "notes.txt"), "w") as fh:
        fh.write("x")
    os.remove(os.path.join(dst, "test_000001", "renders", "view_001.png"))
    problems = A.verify(src, dst)
    assert "differs from source: train_000000/sample.json" in problems
    assert "missing file: manifest.json" in problems
    assert "extra file: test_000001/notes.txt" in problems
    assert "missing render: test_000001/renders/view_001.png" in problems


def test_jobs_cover_every_scene_and_view_in_the_render_layout(tmp_path):
    src = world(str(tmp_path / "src"), views=3)
    jobs = A.make_jobs(src, "R1", str(tmp_path / "rnd"))
    assert len(jobs) == 6
    assert {j["arm"] for j in jobs} == {"R1"} and {j["samples"] for j in jobs} == {256}
    assert {j["seed"] for j in jobs} == {0} and not any(j["denoise"] for j in jobs)
    assert jobs[0]["out"].endswith(os.path.join("rnd", "train_000000", "renders", "view_000.png"))
    assert set(jobs[0]) == {"data", "scene", "arm", "view", "samples", "seed", "denoise", "out"}
