import json

import pytest

from paper_retrieval.config import Settings
from paper_retrieval.prune import prune_candidates
from paper_retrieval.serving_copy import copy_serving, serving_items

OLD, KEEP = "20261202-145622", "20261203-141033"


def _settings(tmp_path, serving=True):
    return Settings(data_root=tmp_path / "pr", pipeline_root=None, snapshot_run_id=KEEP, paper_uuid_namespace="x",
                    serving_root=tmp_path / "fast" if serving else None)


def _build(s, run_id):
    items = serving_items(s, run_id, "full")
    for p in items["per_query"] + items["at_load"]:
        if p.suffix == ".parquet":
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"data")
        else:
            (p / "sub").mkdir(parents=True, exist_ok=True)
            (p / "manifest.json").write_text("{}")
            (p / "sub" / "x.bin").write_bytes(b"data")
    (s.snapshot_dir(run_id) / "manifest.json").write_text("{}")
    return items


def test_served_falls_back_without_a_copy(tmp_path):
    s = _settings(tmp_path)
    p = s.data_root / "indexes" / "x" / KEEP / "full"
    assert s.served(p) == p
    (s.serving_root / "indexes" / "x" / KEEP / "full").mkdir(parents=True)
    assert s.served(p) == s.serving_root / "indexes" / "x" / KEEP / "full"
    assert _settings(tmp_path, serving=False).served(p) == p
    assert s.served(tmp_path / "elsewhere") == tmp_path / "elsewhere"


def test_copy_then_prune_old_copies(tmp_path):
    s = _settings(tmp_path)
    for run in (OLD, KEEP):
        items = _build(s, run)
        copy_serving(s, run)
    for p in items["per_query"] + items["at_load"]:
        c = s.served(p)
        assert c != p and c.is_relative_to(s.serving_root) and not c.with_name(c.name + ".tmp").exists()
        assert (c / "sub" / "x.bin").read_bytes() == b"data" if c.is_dir() else c.read_bytes() == b"data"
    man = json.loads((s.serving_root / "_manifests" / KEEP / "full" / "manifest.json").read_text())
    assert man["run_id"] == KEEP and set(man["items"]) == {"per_query", "at_load"}
    # a second call keeps existing copies
    man2 = json.loads((copy_serving(s, KEEP) / "manifest.json").read_text())
    assert man2["copied_this_session"] == {}

    cand = prune_candidates(s, KEEP)
    fast = [p for p in cand if p.is_relative_to(s.serving_root)]
    assert fast and all(OLD in str(p) for p in fast) and not any(KEEP in str(p) for p in fast)
    assert s.serving_root / "_manifests" / OLD in fast


def test_copy_refuses_an_incomplete_build(tmp_path):
    s = _settings(tmp_path)
    _build(s, KEEP)
    serving_items(s, KEEP, "full")["per_query"][0].joinpath("manifest.json").unlink()
    (serving_items(s, KEEP, "full")["per_query"][0] / "sub" / "x.bin").unlink()
    (serving_items(s, KEEP, "full")["per_query"][0] / "sub").rmdir()
    serving_items(s, KEEP, "full")["per_query"][0].rmdir()
    with pytest.raises(SystemExit):
        copy_serving(s, KEEP)
