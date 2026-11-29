"""Citation-graph channels: 1-hop neighbors, co-citation, bibliographic
coupling, and personalized PageRank (PPR), each scored from a weighted set of seed papers.

The graph of a build holds only that build's papers and the edges between them (`eval`: citing and cited
paper both <= 2024), so a 2025 query paper is never in it. In evaluation the seeds of a query are therefore
either the top results of a text retriever (pseudo-relevance feedback; no gold information) or, in the
"known references" diagnostic, references revealed by the caller.

Matrix A (n x n, CSR): A[i, j] = 1 when paper i cites paper j (deduplicated, self-citations dropped).
For a seed vector s (n):
  refs      A^T s           papers the seeds cite
  citers    A s             papers citing the seeds
  nbrs      refs + citers
  cocite    A^T (A s)       papers cited together with the seeds
  couple    A (A^T s)       papers sharing references with the seeds
  ppr       personalized PageRank on the undirected graph, restart to s
  brefs     W^T s           references of the seeds weighted by the edge's P(baseline) (intent.py), W = A * P
  bcocite   W^T (A s)       papers that the seeds' co-citing papers use as baselines
Scores of cocite / couple are divided by the candidate's degree ** `norm` (0 = raw counts, 0.5 = cosine-like).
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from .config import Settings
from .corpus import build_max_year, index_dir
from .manifest import code_version, utc_now, write_manifest

log = logging.getLogger(__name__)
GRAPH_INDEX = "citation-graph"
METHODS = ("refs", "citers", "nbrs", "cocite", "couple", "ppr", "brefs", "bcocite")


def build_graph(settings: Settings, run_id: str, build: str, force: bool = False) -> Path:
    out = index_dir(settings, GRAPH_INDEX, run_id, build)
    if (out / "manifest.json").exists() and not force:
        return out
    t0 = time.time()
    snap = settings.snapshot_dir(run_id)
    max_year = build_max_year(build)
    papers = pl.read_parquet(snap / "papers.parquet", columns=["paper_id", "year"])
    if max_year is not None:
        excluded = papers.filter(pl.col("year") > max_year)["paper_id"]
        papers = papers.filter(pl.col("year") <= max_year)
    else:
        excluded = pl.Series([], dtype=pl.String)
    papers = papers.sort("paper_id")
    ids = papers["paper_id"].to_list()
    idx = {p: i for i, p in enumerate(ids)}
    e = pl.read_parquet(snap / "edges.parquet", columns=["citing_paper_id", "cited_paper_id", "is_self"])
    n_all = e.height
    e = e.filter(~pl.col("is_self") & pl.col("citing_paper_id").is_in(ids) & pl.col("cited_paper_id").is_in(ids))
    e = e.filter(pl.col("citing_paper_id") != pl.col("cited_paper_id")).select("citing_paper_id", "cited_paper_id").unique()
    rows = np.array([idx[p] for p in e["citing_paper_id"].to_list()], dtype=np.int32)
    cols = np.array([idx[p] for p in e["cited_paper_id"].to_list()], dtype=np.int32)
    a = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(ids), len(ids)))
    out.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out / "adjacency.npz", a)
    pl.DataFrame({"paper_id": ids}).write_parquet(out / "ids.parquet")
    write_manifest(out, {
        "name": GRAPH_INDEX, "build": build, "snapshot": run_id, "max_year": max_year, "created": utc_now(),
        "code": code_version(), "wall_seconds": round(time.time() - t0, 1),
        "parameters": {"edges": "citing -> cited, both papers in the build; self-citations and repeats dropped"},
        "excluded_paper_ids": {"count": excluded.len(), "rule": f"year > {max_year}" if max_year else None},
        "counts": {"papers": len(ids), "snapshot_edges": n_all, "edges": int(a.nnz),
                   "papers_with_refs": int((np.diff(a.indptr) > 0).sum()),
                   "papers_cited": int((np.asarray(a.sum(0)).ravel() > 0).sum())},
    })
    return out


class CitationGraph:
    def __init__(self, path: Path):
        self.manifest = json.loads((path / "manifest.json").read_text())
        self.a = sp.load_npz(path / "adjacency.npz").tocsr().astype(np.float32)
        self.at = self.a.T.tocsr()
        self.ids = pl.read_parquet(path / "ids.parquet")["paper_id"].to_list()
        self.idx = {p: i for i, p in enumerate(self.ids)}
        self.out_deg = np.asarray(self.a.sum(1)).ravel()
        self.in_deg = np.asarray(self.a.sum(0)).ravel()
        und = (self.a + self.at).tocsr()
        und.data[:] = 1.0
        deg = np.asarray(und.sum(1)).ravel()
        inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        self.p_t = (sp.diags(inv.astype(np.float32)) @ und).T.tocsr()  # column-stochastic transition, transposed

    def set_edge_intent(self, intent: pl.DataFrame) -> None:
        """Edge weights W[i, j] = P(baseline) of i citing j (missing edges: 0)."""
        i = np.array([self.idx[p] for p in intent["citing_paper_id"].to_list()], dtype=np.int32)
        j = np.array([self.idx[p] for p in intent["cited_paper_id"].to_list()], dtype=np.int32)
        w = sp.csr_matrix((intent["p_baseline"].to_numpy().astype(np.float32), (i, j)), shape=self.a.shape)
        self.wt = w.T.tocsr()

    def seed_matrix(self, seeds: list[list[tuple[str, float]]]) -> sp.csr_matrix:
        """(n x q) sparse matrix of seed weights; seeds not in the graph are dropped."""
        r, c, v = [], [], []
        for qi, ss in enumerate(seeds):
            for pid, w in ss:
                i = self.idx.get(pid)
                if i is not None:
                    r.append(i), c.append(qi), v.append(w)
        return sp.csr_matrix((np.array(v, dtype=np.float32), (r, c)), shape=(len(self.ids), len(seeds)))

    def scores(self, method: str, s: sp.csr_matrix, norm: float = 0.0, alpha: float = 0.5, iters: int = 20) -> np.ndarray:
        """(n x q) dense scores."""
        if method == "refs":
            x = self.at @ s
        elif method == "citers":
            x = self.a @ s
        elif method == "nbrs":
            x = self.at @ s + self.a @ s
        elif method == "cocite":
            x = self.at @ (self.a @ s)
            deg = self.in_deg
        elif method == "couple":
            x = self.a @ (self.at @ s)
            deg = self.out_deg
        elif method == "brefs":
            x = self.wt @ s
        elif method == "bcocite":
            x = self.wt @ (self.a @ s)
        elif method == "ppr":
            s0 = s.toarray()
            tot = s0.sum(0, keepdims=True)
            s0 = np.divide(s0, tot, out=np.zeros_like(s0), where=tot > 0)
            x = s0.copy()
            for _ in range(iters):
                x = (1 - alpha) * (self.p_t @ x) + alpha * s0
            return x
        else:
            raise ValueError(method)
        x = x.toarray() if sp.issparse(x) else np.asarray(x)
        if method in ("cocite", "couple") and norm:
            x = x / np.power(np.maximum(deg, 1.0), norm)[:, None]
        return x

    def run(self, method: str, seeds: list[list[tuple[str, float]]], depth: int, norm: float = 0.0, alpha: float = 0.5,
            batch: int = 256) -> list[list[tuple[str, float]]]:
        out: list[list[tuple[str, float]]] = []
        for b in range(0, len(seeds), batch):
            x = self.scores(method, self.seed_matrix(seeds[b : b + batch]), norm=norm, alpha=alpha)
            for qi in range(x.shape[1]):
                col = x[:, qi]
                nz = np.flatnonzero(col > 0)
                top = nz[np.argsort(-col[nz], kind="stable")[:depth]]
                out.append([(self.ids[i], float(col[i])) for i in top])
        return out


def seeds_from_run(run: list[list[tuple[str, float]]], k: int, weighting: str = "rank") -> list[list[tuple[str, float]]]:
    """Top-k papers of a base run as seeds. `rank`: weight 1/(rank+1); `uniform`: weight 1."""
    out = []
    for r in run:
        top = r[:k]
        if weighting == "uniform":
            out.append([(d, 1.0) for d, _ in top])
        else:
            out.append([(d, 1.0 / (i + 1)) for i, (d, _) in enumerate(top)])
    return out
