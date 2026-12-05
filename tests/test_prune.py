import json

import pytest

from paper_retrieval.config import Settings, set_env_value
from paper_retrieval.prune import prune, prune_candidates

OLD, MID, KEEP, NEWER = "20261103-152800", "20261202-145622", "20261203-141033", "20261210-000000"


def _settings(tmp_path):
    return Settings(data_root=tmp_path / "pr", pipeline_root=tmp_path / "pipe", snapshot_run_id=KEEP, paper_uuid_namespace="x")


def _touch(p, n=10):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * n)


def _layout(s):
    r = s.data_root
    for run in (OLD, MID, KEEP, NEWER):
        snap = r / "snapshots" / run
        for f in ("manifest.json", "papers.parquet", "edges.parquet", "passages.parquet", "passages_papers.parquet",
                  "fulltext/by_paper.parquet", "chunks/para/full/chunks.parquet"):
            _touch(snap / f)
        for b in ("full",):
            _touch(r / "embeddings" / "m" / run / b / "chunks-para" / "vectors.npy")
            _touch(r / "indexes" / "bm25-chunks-para" / run / b / "bm25s" / "x")
    _touch(r / "snapshots" / OLD / "chunks/para/eval/chunks.parquet")
    _touch(r / "embeddings" / "m" / OLD / "eval" / "chunks-para" / "vectors.npy")
    _touch(r / "indexes" / "bm25-chunks-para" / OLD / "eval" / "bm25s" / "x")


def test_prune_keeps_eval_kept_and_newer_runs(tmp_path):
    s = _settings(tmp_path)
    _layout(s)
    rel = {str(p.relative_to(s.data_root)) for p in prune_candidates(s, KEEP)}
    assert rel >= {
        f"embeddings/m/{OLD}/full", f"indexes/bm25-chunks-para/{OLD}/full", f"snapshots/{OLD}/chunks/para/full",
        f"embeddings/m/{MID}/full", f"indexes/bm25-chunks-para/{MID}/full",
        f"snapshots/{MID}/fulltext", f"snapshots/{MID}/chunks", f"snapshots/{MID}/passages.parquet",
        f"snapshots/{MID}/passages_papers.parquet",
    }
    assert not any(KEEP in x or NEWER in x or "/eval" in x for x in rel)
    assert not any(x.endswith(("manifest.json", "papers.parquet", "edges.parquet")) and "passages" not in x for x in rel)
    # OLD keeps the snapshot files its eval build reads
    assert f"snapshots/{OLD}/passages.parquet" not in rel and f"snapshots/{OLD}/fulltext" not in rel

    summary = prune(s, KEEP, dry_run=True)
    assert summary["paths"] == len(rel) and (s.data_root / "embeddings/m" / MID / "full").exists()
    summary = prune(s, KEEP)
    assert not (s.data_root / "embeddings/m" / MID / "full").exists()
    assert (s.data_root / "embeddings/m" / OLD / "eval").exists() and (s.data_root / "snapshots" / MID / "papers.parquet").exists()
    assert (s.data_root / "embeddings/m" / KEEP / "full").exists() and (s.data_root / "embeddings/m" / NEWER / "full").exists()
    record = json.loads((s.data_root / "runs").glob("*-prune/manifest.json").__next__().read_text())
    assert record["keep_run_id"] == KEEP and len(record["deleted"]) == len(rel)
    assert prune_candidates(s, KEEP) == [] or all("libraries" in str(p) for p in prune_candidates(s, KEEP))


def test_prune_refuses_unknown_snapshot(tmp_path):
    s = _settings(tmp_path)
    _layout(s)
    with pytest.raises(SystemExit):
        prune_candidates(s, "20990101-000000")


def test_set_env_value(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("A=1\nPR_SNAPSHOT_RUN_ID=old\n# c\n")
    monkeypatch.setenv("PR_SNAPSHOT_RUN_ID", "old")  # restored after the test
    monkeypatch.setenv("B", "")
    set_env_value("PR_SNAPSHOT_RUN_ID", "new", env)
    assert env.read_text() == "A=1\nPR_SNAPSHOT_RUN_ID=new\n# c\n"
    set_env_value("B", "2", env)
    assert env.read_text().endswith("B=2\n")
