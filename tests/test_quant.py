"""int8 passage vectors: the build quantizes per dimension, and the CPU kernel scores exactly the dequantized vectors."""

import numpy as np
import torch

from paper_retrieval.config import CorpusInputs, Settings
from paper_retrieval.dense import embedding_dir
from paper_retrieval.quant import Int8Vectors, build_int8_vectors


def test_int8_build_and_scores(tmp_path):
    s = Settings(data_root=tmp_path, snapshot_run_id="r", paper_uuid_namespace="", corpus=CorpusInputs(parquet="", fulltext_root=tmp_path, metadata_dir=tmp_path))
    rng = np.random.default_rng(0)
    v = rng.standard_normal((5000, 64)).astype(np.float32) * np.linspace(0.1, 2, 64, dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    src = embedding_dir(s, "m", "r", "full", "chunks-para")
    src.mkdir(parents=True)
    np.save(src / "vectors.npy", v.astype(np.float16))
    (src / "manifest.json").write_text("{}")
    iv = Int8Vectors(build_int8_vectors(s, "m", "r", "full", "chunks-para"))
    assert iv.codes.dtype == torch.int8 and iv.shape == (5000, 64)
    q = rng.standard_normal((3, 64)).astype(np.float32)
    deq = iv.codes.float().numpy() * iv.scale.numpy()
    np.testing.assert_allclose(iv.scores(q).numpy(), q @ deq.T, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(iv.scores(q[:1], slice(100, 130)).numpy(), q[:1] @ deq[100:130].T, rtol=1e-5, atol=1e-5)
    # quantization keeps the ranking close to the fp16 vectors
    exact = q @ v.T
    top_exact, top_int8 = np.argsort(-exact, 1)[:, :50], np.argsort(-iv.scores(q).numpy(), 1)[:, :50]
    assert np.mean([len(set(a) & set(b)) / 50 for a, b in zip(top_exact, top_int8)]) > 0.9
