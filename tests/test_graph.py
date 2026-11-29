import json

import numpy as np
import polars as pl
import scipy.sparse as sp

from paper_retrieval.graph import CitationGraph, seeds_from_run


def _graph(tmp_path):
    # 0 cites 1, 2; 3 cites 1, 2; 4 cites 2; 5 isolated
    ids = [f"p{i}" for i in range(6)]
    a = sp.csr_matrix((np.ones(5, dtype=np.float32), ([0, 0, 3, 3, 4], [1, 2, 1, 2, 2])), shape=(6, 6))
    sp.save_npz(tmp_path / "adjacency.npz", a)
    pl.DataFrame({"paper_id": ids}).write_parquet(tmp_path / "ids.parquet")
    (tmp_path / "manifest.json").write_text(json.dumps({"build": "eval"}))
    return CitationGraph(tmp_path)


def test_neighbor_methods(tmp_path):
    g = _graph(tmp_path)
    assert [d for d, _ in g.run("refs", [[("p0", 1.0)]], 10)[0]] == ["p1", "p2"]
    assert dict(g.run("citers", [[("p2", 1.0)]], 10)[0]) == {"p0": 1.0, "p3": 1.0, "p4": 1.0}
    # p1 is co-cited with p2 by p0 and p3
    co = dict(g.run("cocite", [[("p1", 1.0)]], 10)[0])
    assert co["p2"] == 2.0 and co["p1"] == 2.0 and "p5" not in co
    # p0 and p3 share two references, p0 and p4 share one
    cp = dict(g.run("couple", [[("p0", 1.0)]], 10)[0])
    assert cp["p3"] == 2.0 and cp["p4"] == 1.0
    # degree normalization lowers the hub p2 relative to raw counts
    assert abs(dict(g.run("cocite", [[("p1", 1.0)]], 10, norm=1.0)[0])["p2"] - 2.0 / 3) < 1e-6


def test_ppr_and_seeds(tmp_path):
    g = _graph(tmp_path)
    r = g.run("ppr", [[("p0", 1.0)]], 10, alpha=0.5)[0]
    assert r[0][0] == "p0" and "p5" not in dict(r)
    assert abs(sum(s for _, s in r) - 1.0) < 1e-4
    assert g.run("ppr", [[("unknown", 1.0)]], 10) == [[]]
    assert seeds_from_run([[("a", 9.0), ("b", 8.0), ("c", 1.0)]], 2) == [[("a", 1.0), ("b", 0.5)]]
