import json

import numpy as np
import polars as pl
import pytest

from paper_retrieval import dense


def _reuse_build(path, ids):
    path.mkdir(parents=True)
    vecs = np.arange(len(ids) * 4, dtype=np.float16).reshape(len(ids), 4)
    np.save(path / "vectors.npy", vecs)
    pl.DataFrame({"doc_id": ids}).write_parquet(path / "doc_ids.parquet")
    (path / "manifest.json").write_text("{}")
    return vecs


@pytest.mark.parametrize("leftovers", [False, True])
def test_every_vector_reused_encodes_nothing(tmp_path, monkeypatch, leftovers):
    # A rebuild whose documents are all unchanged (e.g. a pipeline run that only changed references) must
    # assemble the build from the old vectors without loading the model; it used to crash concatenating
    # zero shards.
    def no_encoder(*a, **k):
        raise AssertionError("nothing to encode, the model must not be loaded")

    monkeypatch.setattr(dense, "Encoder", no_encoder)
    old_ids = ["a", "b", "c"]
    old = _reuse_build(tmp_path / "old", old_ids)
    out = tmp_path / "new_build"
    if leftovers:
        (out / "new" / "shards").mkdir(parents=True)  # leftovers of a crashed attempt
    ids, texts = ["c", "a", "b"], ["tc", "ta", "tb"]
    reuse_texts = {"a": "ta", "b": "tb", "c": "tc"}
    res = dense.embed_with_reuse("qwen3-emb-4b", ids, texts, out, tmp_path / "old", reuse_texts, {})
    assert res == out
    np.testing.assert_array_equal(np.load(out / "vectors.npy"), old[[2, 0, 1]])
    assert pl.read_parquet(out / "doc_ids.parquet")["doc_id"].to_list() == ids
    counts = json.loads((out / "manifest.json").read_text())["counts"]
    assert counts["reused"] == 3 and counts["encoded"] == 0
    assert not (out / "new").exists()
