"""Retriever specs for evaluation, built from cached channel runs.

  <channel>                          see channels.py
  rrf:<spec>+<spec>+...              reciprocal-rank fusion (k=60), optional weights as <spec>*<w>
  rerank:<model>:<n>:<base spec>     cross-encoder rerank of the base spec's top n (rerank.py)
  graph:<method>:<k>:<base spec>     citation-graph channel seeded with the base spec's top k (graph.py);
                                     method = refs|citers|nbrs|cocite|couple|ppr, options appended with '-':
                                     n<x> degree normalization exponent, a<x> PPR restart, u uniform seed weights
  pin:<n>:(<spec A>)+(<spec B>)      A's top n first, then B's order without them
  random                             placeholder
"""

from __future__ import annotations

import random

import polars as pl

from .channels import ChannelRunner, RunResult, cached_run, rrf


def _split_top(spec: str, sep: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for ch in spec:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return parts


def run_spec(runner: ChannelRunner, version: str, task: str, split: str, queries: pl.DataFrame, spec: str) -> RunResult:
    spec = spec.strip()
    if spec.startswith("(") and spec.endswith(")"):
        spec = spec[1:-1]
    if spec == "random":
        from .corpus import paper_corpus

        ids = paper_corpus(runner.settings, runner.run_id, runner.build)["paper_id"].to_list()
        rng = random.Random(0)
        return [[(d, 0.0) for d in rng.sample(ids, 100)] for _ in range(queries.height)]
    if spec.startswith("rrf:"):
        parts = _split_top(spec[4:], "+")
        runs, weights = [], []
        for p in parts:
            w = 1.0
            if "*" in p and not p.endswith(")"):
                p, ws = p.rsplit("*", 1)
                w = float(ws)
            runs.append(run_spec(runner, version, task, split, queries, p))
            weights.append(w)
        return rrf(runs, weights)
    if spec.startswith("rerank:"):
        from .rerank import rerank_run

        _, model, n, base = spec.split(":", 3)
        base_run = run_spec(runner, version, task, split, queries, base)
        return rerank_run(runner, version, task, split, queries, base_run, model, int(n), base)
    if spec.startswith("pin:"):
        _, n, rest = spec.split(":", 2)
        a_spec, b_spec = _split_top(rest, "+")
        a = run_spec(runner, version, task, split, queries, a_spec)
        b = run_spec(runner, version, task, split, queries, b_spec)
        out = []
        for ra, rb in zip(a, b):
            top = ra[: int(n)]
            seen = {d for d, _ in top}
            out.append([(d, 1e6 - i) for i, (d, _) in enumerate(top)] + [(d, s) for d, s in rb if d not in seen])
        return out
    if spec.startswith("graph:"):
        from .graph import seeds_from_run

        _, method, k, base = spec.split(":", 3)
        name, *opts = method.split("-")
        kw = {"norm": 0.0, "alpha": 0.5}
        weighting = "rank"
        for o in opts:
            if o == "u":
                weighting = "uniform"
            elif o[0] == "n":
                kw["norm"] = float(o[1:])
            elif o[0] == "a":
                kw["alpha"] = float(o[1:])
            else:
                raise ValueError(f"unknown graph option {o!r}")
        memo = ("graphrun", spec, task, split, tuple(queries["query_id"].to_list()))
        if memo not in runner._cache:
            base_run = run_spec(runner, version, task, split, queries, base)
            runner._cache[memo] = runner.graph().run(name, seeds_from_run(base_run, int(k), weighting), depth=200, **kw)
        return runner._cache[memo]
    return cached_run(runner, version, spec, task, split, queries)
