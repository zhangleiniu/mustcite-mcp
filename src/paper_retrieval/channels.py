"""Recall channels, paper-level aggregation of chunk hits, RRF fusion, and a run cache.

A channel maps (task, queries) to ranked paper lists of depth DEPTH. Channel runs are cached under
runs/channel-cache/<testset version>/<snapshot>/<channel>/<task>_<split>.parquet so fusion and rerank
ablations reuse them.

Channel names:
  bm25-paper                         BM25 over title + abstract
  bm25-chunks-<chunking>[-<agg>]     BM25 over chunks, aggregated to papers
  dense-papers-<model>               dense, title + abstract
  dense-chunks-<chunking>-<model>[-<agg>]
Aggregations: `max` (default), `sum3` (sum of the paper's top-3 chunk scores), `rrf` (sum of 1/(60+rank)).
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .config import Settings
from .evaluate import check_eval_build

log = logging.getLogger(__name__)
DEPTH = 200
CHUNK_DEPTH = 2000
RunResult = list[list[tuple[str, float]]]


def aggregate(chunk_hits: list[list[tuple[str, float]]], agg: str, depth: int = DEPTH) -> RunResult:
    """chunk ids look like '<paper_id>:c<n>'."""
    out = []
    for hits in chunk_hits:
        per: dict[str, list[float]] = defaultdict(list)
        for rank, (cid, s) in enumerate(hits):
            pid = cid.rsplit(":", 1)[0]
            per[pid].append(1.0 / (60 + rank) if agg == "rrf" else s)
        if agg == "max":
            sc = {p: max(v) for p, v in per.items()}
        elif agg == "sum3":
            sc = {p: sum(sorted(v, reverse=True)[:3]) for p, v in per.items()}
        elif agg == "rrf":
            sc = {p: sum(v) for p, v in per.items()}
        else:
            raise ValueError(agg)
        out.append(sorted(sc.items(), key=lambda x: -x[1])[:depth])
    return out


def rrf(runs: list[RunResult], weights: list[float] | None = None, k: int = 60, depth: int = DEPTH) -> RunResult:
    weights = weights or [1.0] * len(runs)
    out = []
    for per_q in zip(*runs):
        sc: dict[str, float] = defaultdict(float)
        for w, ranked in zip(weights, per_q):
            for r, (d, _) in enumerate(ranked):
                sc[d] += w / (k + r + 1)
        out.append(sorted(sc.items(), key=lambda x: -x[1])[:depth])
    return out


class ChannelRunner:
    """Holds loaded indexes / encoders across calls (they are expensive to load)."""

    def __init__(self, settings: Settings, run_id: str, build: str = "eval", device: str = "cuda"):
        self.settings, self.run_id, self.build, self.device = settings, run_id, build, device
        self._cache: dict[str, Any] = {}

    # -- loaders
    def _bm25(self, unit: str):
        key = f"bm25:{unit}"
        if key not in self._cache:
            from .bm25 import BM25Index, build_paper_bm25, build_chunk_bm25

            path = build_paper_bm25(self.settings, self.run_id, self.build) if unit == "paper" else build_chunk_bm25(self.settings, self.run_id, self.build, unit)
            idx = BM25Index(path)
            if self.build == "eval":
                check_eval_build(idx.manifest)
            self._cache[key] = idx
        return self._cache[key]

    def graph(self):
        if "graph" not in self._cache:
            from .graph import CitationGraph, build_graph

            g = CitationGraph(build_graph(self.settings, self.run_id, self.build))
            if self.build == "eval":
                check_eval_build(g.manifest)
            from .corpus import index_dir

            intent = index_dir(self.settings, "citation-intent", self.run_id, self.build) / "edge_intent.parquet"
            if intent.exists():
                g.set_edge_intent(pl.read_parquet(intent, columns=["citing_paper_id", "cited_paper_id", "p_baseline"]))
            self._cache["graph"] = g
        return self._cache["graph"]

    def _encoder(self, model: str):
        key = f"enc:{model}"
        if key not in self._cache:
            from .dense import Encoder

            # free other encoders first (GPU memory)
            for k in [k for k in self._cache if k.startswith("enc:")]:
                del self._cache[k]
            self._cache[key] = Encoder(model, device=self.device)
        return self._cache[key]

    def _dense(self, model: str, unit: str):
        key = f"dense:{model}:{unit}"
        if key not in self._cache:
            from .dense import DenseIndex, embedding_dir

            for k in [k for k in self._cache if k.startswith("dense:")]:
                del self._cache[k]
            import torch

            torch.cuda.empty_cache()
            idx = DenseIndex(embedding_dir(self.settings, model, self.run_id, self.build, unit), device=self.device)
            if self.build == "eval":
                check_eval_build(idx.manifest)
            self._cache[key] = idx
        return self._cache[key]

    def query_vectors(self, model: str, task: str, queries: list[str]) -> np.ndarray:
        from .dense import INSTRUCT_PAPER, INSTRUCT_SEARCH

        return self._encoder(model).encode_queries(queries, INSTRUCT_PAPER if task == "t2" else INSTRUCT_SEARCH)

    # -- chunk hits are cached separately so aggregation variants share one search
    def _chunk_hits(self, base: str, task: str, queries: list[str], search) -> list[list[tuple[str, float]]]:
        ctx = getattr(self, "_ctx", None)  # (version, split, query_ids) set by cached_run
        path = None
        if ctx:
            version, split, qids = ctx
            path = cache_path(self.settings, version, self.run_id, base + "-hits", task, split)
            if path.exists():
                df = pl.read_parquet(path)
                got = {q: list(zip(d, s)) for q, d, s in zip(df["query_id"].to_list(), df["ranked"].to_list(), df["scores"].to_list())}
                if all(q in got for q in qids):
                    return [got[q] for q in qids]
                if len(qids) < len(got):
                    path = path.with_name(path.stem + f"_n{len(qids)}.parquet")
        hits = search()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            pl.DataFrame({"query_id": qids, "ranked": [[d for d, _ in r] for r in hits],
                          "scores": [[float(x) for _, x in r] for r in hits]}).write_parquet(path)
        return hits

    # -- channels
    def run(self, channel: str, task: str, queries: list[str]) -> RunResult:
        if channel == "bm25-paper":
            return self._bm25("paper").search(queries, k=DEPTH)
        m = re.fullmatch(r"bm25-chunks-(\w+?)(?:-(max|sum3|rrf))?", channel)
        if m:
            unit = f"chunks-{m.group(1)}"
            hits = self._chunk_hits(f"bm25-{unit}", task, queries, lambda: self._bm25(unit).search(queries, k=CHUNK_DEPTH))
            return aggregate(hits, m.group(2) or "max")
        m = re.fullmatch(r"dense-papers-([\w.\-]+)", channel)
        if m:
            q = self.query_vectors(m.group(1), task, queries)
            return self._dense(m.group(1), "papers").search(q, k=DEPTH)
        m = re.fullmatch(r"dense-chunks-(\w+?)-([\w.]+(?:-[\w.]+)*?)(?:-(max|sum3|rrf))?", channel)
        if m:
            chunking, model, agg = m.group(1), m.group(2), m.group(3) or "max"

            def search():
                q = self.query_vectors(model, task, queries)
                return self._dense(model, f"chunks-{chunking}").search(q, k=CHUNK_DEPTH)

            hits = self._chunk_hits(f"dense-chunks-{chunking}-{model}", task, queries, search)
            return aggregate(hits, agg)
        raise ValueError(f"unknown channel {channel!r}")


def cache_path(settings: Settings, version: str, run_id: str, channel: str, task: str, split: str) -> Path:
    return settings.runs_dir / "channel-cache" / version / run_id / channel / f"{task}_{split}.parquet"


def cached_run(runner: ChannelRunner, version: str, channel: str, task: str, split: str, queries: pl.DataFrame) -> RunResult:
    path = cache_path(runner.settings, version, runner.run_id, channel, task, split)
    if path.exists():
        df = pl.read_parquet(path)
        got = {q: list(zip(d, s)) for q, d, s in zip(df["query_id"].to_list(), df["ranked"].to_list(), df["scores"].to_list())}
        want = queries["query_id"].to_list()
        if all(q in got for q in want):
            return [got[q] for q in want]
        if len(want) < len(got):  # never replace a fuller cache with a subset
            path = path.with_name(path.stem + f"_n{len(want)}.parquet")
    runner._ctx = (version, split, queries["query_id"].to_list())
    try:
        res = runner.run(channel, task, queries["query"].to_list())
    finally:
        runner._ctx = None
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"query_id": queries["query_id"], "ranked": [[d for d, _ in r] for r in res],
                  "scores": [[float(s) for _, s in r] for r in res]}).write_parquet(path)
    return res
