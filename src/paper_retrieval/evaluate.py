"""Offline evaluation: run a retriever on a test split, score it, save run + metrics.

Retrievers must be built on the `eval` build; `check_eval_build` refuses anything else.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Callable

import polars as pl

from .config import Settings
from .manifest import code_version, utc_now

KS_RECALL = (10, 20, 50, 100)
RunResult = list[list[tuple[str, float]]]
Retriever = Callable[[list[str]], RunResult]


class EvalBuildError(RuntimeError):
    pass


def check_eval_build(manifest: dict) -> None:
    if manifest.get("build") != "eval":
        raise EvalBuildError(f"index {manifest.get('name')} is a {manifest.get('build')!r} build; evaluation needs 'eval'")


def load_queries(settings: Settings, version: str, task: str, split: str) -> pl.DataFrame:
    return pl.read_parquet(settings.data_root / "eval" / version / f"{task}_{split}.parquet")


def query_metrics(ranked: list[str], gold: set[str]) -> dict[str, float]:
    m: dict[str, float] = {}
    for k in KS_RECALL:
        m[f"R@{k}"] = len(gold.intersection(ranked[:k])) / len(gold)
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:10]) if d in gold)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(10, len(gold))))
    m["nDCG@10"] = dcg / idcg
    m["Hit@10"] = float(any(d in gold for d in ranked[:10]))
    first = next((i for i, d in enumerate(ranked[:100]) if d in gold), None)
    m["MRR@100"] = 0.0 if first is None else 1.0 / (first + 1)
    return m


def score(queries: pl.DataFrame, results: RunResult) -> pl.DataFrame:
    rows = []
    for gold, res in zip(queries["gold"].to_list(), results):
        rows.append(query_metrics([d for d, _ in res], set(gold)))
    return pl.concat([queries.select([c for c in ("query_id", "tier", "n_gold") if c in queries.columns]), pl.DataFrame(rows)], how="horizontal")


def summarize(per_query: pl.DataFrame) -> dict[str, dict[str, float]]:
    metric_cols = [c for c in per_query.columns if "@" in c]

    def agg(df: pl.DataFrame) -> dict[str, float]:
        return {"n": df.height} | {c: round(float(df[c].mean()), 4) for c in metric_cols}

    out = {"all": agg(per_query)}
    if "tier" in per_query.columns:
        out["lexical+hard"] = agg(per_query.filter(pl.col("tier") != "named"))
        for t in ("named", "lexical", "hard"):
            out[t] = agg(per_query.filter(pl.col("tier") == t))
    return out


def run_eval(
    settings: Settings,
    version: str,
    task: str,
    split: str,
    retriever_name: str,
    retriever: Retriever,
    retriever_info: dict,
    out_dir: Path,
    k: int = 100,
    limit: int | None = None,
) -> dict:
    queries = load_queries(settings, version, task, split)
    if limit:
        queries = queries.head(limit)
    t0 = time.time()
    results = retriever(queries["query"].to_list())
    wall = time.time() - t0
    results = [r[:k] for r in results]
    per_query = score(queries, results)
    summary = summarize(per_query)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{task}_{split}_{retriever_name}"
    pl.DataFrame(
        {
            "query_id": queries["query_id"],
            "ranked": [[d for d, _ in r] for r in results],
            "scores": [[s for _, s in r] for r in results],
        }
    ).write_parquet(out_dir / f"{tag}.run.parquet")
    per_query.write_parquet(out_dir / f"{tag}.per_query.parquet")
    record = {
        "task": task, "split": split, "test_set_version": version, "retriever": retriever_name,
        "retriever_info": retriever_info, "created": utc_now(), "code": code_version(),
        "n_queries": queries.height, "search_seconds": round(wall, 1), "metrics": summary,
    }
    (out_dir / f"{tag}.metrics.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def evaluate_specs(runner, version: str, tasks: list[str], splits: list[str], specs: list[str], out_dir: Path,
                   limit: int | None = None) -> list[dict]:
    """Evaluate retriever specs; append one JSON line per (spec, task, split) to out_dir/results.jsonl."""
    from .retrievers import run_spec

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in tasks:
        for split in splits:
            queries = load_queries(runner.settings, version, task, split)
            if limit:
                queries = queries.head(limit)
            for spec in specs:
                t0 = time.time()
                # subset tasks ("t2-baseline", ...) share the base task's queries, caches, and instructions
                res = run_spec(runner, version, task.split("-")[0], split, queries, spec)
                per_query = score(queries, [r[:100] for r in res])
                import hashlib

                tag = hashlib.sha1(spec.encode()).hexdigest()[:12]
                run_path = out_dir / "runs" / version / (f"{task}_{split}_{tag}" + (f"_n{limit}" if limit else "") + ".parquet")
                run_path.parent.mkdir(parents=True, exist_ok=True)
                pl.DataFrame({"query_id": queries["query_id"], "ranked": [[d for d, _ in r[:100]] for r in res],
                              "scores": [[float(x) for _, x in r[:100]] for r in res]}).write_parquet(run_path)
                rec = {"spec": spec, "task": task, "split": split, "version": version, "snapshot": runner.run_id,
                       "n": queries.height, "limit": limit, "run_file": str(run_path), "seconds": round(time.time() - t0, 1),
                       "created": utc_now(), "code": code_version()["commit"], "metrics": summarize(per_query)}
                with (out_dir / "results.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                rows.append(rec)
    return rows
