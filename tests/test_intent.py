from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

from paper_retrieval.engine import Engine
from paper_retrieval.intent import IntentModel, edge_doc
from paper_retrieval.tools import Service, ToolError

DOCS = [edge_doc("we compare against [CIT] as our main baseline", ["experiments"], 3),
        edge_doc("following prior work [CIT]", ["introduction"], 1),
        edge_doc(None, None, 0),
        edge_doc("outperforms [CIT] on all benchmarks", ["results"], 6),
        edge_doc("see [CIT] for a survey", ["related work"], 1),
        edge_doc("baseline methods include [CIT]", ["experiments"], 2)]
Y = [1, 0, 0, 1, 0, 1]


def test_portable_model_matches_sklearn(tmp_path):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
    clf = LogisticRegression(C=4.0, solver="liblinear").fit(vec.fit_transform(DOCS), Y)
    IntentModel.from_sklearn(vec, clf, 0.4, {"note": "test"}).save(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"model.json", "model.npz"}  # no pickle
    m = IntentModel.load(tmp_path)
    new = DOCS + [edge_doc("an unseen sentence with [CIT]", ["method"], 2)]
    np.testing.assert_allclose(m.predict(new), clf.predict_proba(vec.transform(new))[:, 1], rtol=0, atol=1e-12)
    assert m.threshold == 0.4 and m.info == {"note": "test"}


def _engine_without_intent() -> Engine:
    e = object.__new__(Engine)  # no indexes or models: only what neighbors / graph_config use
    a = sp.csr_matrix(np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0]], dtype=np.float32))  # p0 cites p1, p2; p1 cites p2
    e.graph = SimpleNamespace(a=a, at=a.T.tocsr())
    e.pids = ["p0", "p1", "p2"]
    e.pidx = {p: i for i, p in enumerate(e.pids)}
    e._w = None
    e.intent_threshold = None
    return e


def test_engine_runs_without_intent_model():
    e = _engine_without_intent()
    assert not e.has_intent
    assert e.graph_config("baseline") == "any" and e.graph_config("any") == "any"
    assert e.neighbors("p0", "refs") == [("p1", None), ("p2", None)]
    assert e.neighbors("p2", "cited_by") == [("p0", None), ("p1", None)]


def test_tools_without_intent_model():
    e = _engine_without_intent()
    e.resolve = lambda x: x if x in e.pidx else None
    s = object.__new__(Service)
    s.engine = e
    assert s._relation_notes("baseline") and not s._relation_notes("any")
    with pytest.raises(ToolError):
        s.get_citation_neighbors("p0", intent="baseline")


def test_neighbors_intent_labels():
    """Edges without an in-text marker are `unknown` (never `baseline`), even when their prior P is at the threshold."""
    import polars as pl

    from paper_retrieval.tools import edge_intent_label

    thr = 0.2732044965838481
    prior = float(np.float32(thr))  # the stored float32 prior lands just above the threshold, as in the full build
    assert prior >= thr
    e = object.__new__(Engine)
    a = sp.csr_matrix(np.array([[0, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.float32))
    e.graph = SimpleNamespace(a=a, at=a.T.tocsr())
    e.pids = ["p0", "p1", "p2", "p3"]
    e.pidx = {p: i for i, p in enumerate(e.pids)}
    w = sp.csr_matrix((np.array([0.9, 0.1, prior], dtype=np.float32), ([0, 0, 0], [1, 2, 3])), shape=(4, 4))
    e.graph.wt = w.T.tocsr()
    e._w = w
    e.intent_threshold = thr
    e._contexts = pl.DataFrame({"citing_paper_id": ["p0", "p0"], "cited_paper_id": ["p1", "p2"], "n_mentions": [3, 1],
                                "contexts": ["we compare against [CIT]", "see [CIT]"]})
    e.run_id = "test"
    e.resolve = lambda x: x if x in e.pidx else None
    e.record = lambda pid: {"paper_id": pid}
    s = object.__new__(Service)
    s.engine = e
    got = {r["paper_id"]: r["intent"] for r in s.get_citation_neighbors("p0")["results"]}
    assert got == {"p1": "baseline", "p2": "other", "p3": "unknown"}
    assert [r["paper_id"] for r in s.get_citation_neighbors("p0", intent="baseline")["results"]] == ["p1"]
    assert {r["paper_id"] for r in s.get_citation_neighbors("p0", intent="other")["results"]} == {"p2", "p3"}
    cb = s.get_citation_neighbors("p3", direction="cited_by")["results"]
    assert cb[0]["intent"] == "unknown" and cb[0]["context"] is None
    assert edge_intent_label(None, True, thr) is None and edge_intent_label(0.5, True, None) is None
