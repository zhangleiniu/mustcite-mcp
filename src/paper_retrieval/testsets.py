"""Test sets T1 (citation sentence -> cited papers) and T2 (paper -> references).

Both come from the snapshot only: T1 from `passages.parquet` citation markers, T2 from `edges.parquet`.
Queries come from papers of QUERY_YEAR; gold papers must be in the `eval` build (year <= 2024).
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from pathlib import Path
from typing import Any

import polars as pl

from .bm25 import BM25Index, build_paper_bm25
from .config import Settings
from .corpus import EVAL_MAX_YEAR, paper_corpus
from .manifest import code_version, utc_now, write_manifest
from .sentences import clean_citation_sentence, paper_names, sentence_names_paper, split_sentences

log = logging.getLogger(__name__)

QUERY_YEAR = 2025
SEED = 20261111

# T1 filters
T1_MIN_WORDS = 8
T1_MAX_WORDS = 60
T1_MAX_MARKERS = 5
T1_MIN_CONTENT_WORDS = 4
T1_MIN_ALPHA = 0.7
T1_PER_PAPER = 2  # at most this many sampled queries per citing paper
T1_SAMPLE = {"dev": 5000, "test": 5000}
T2_SAMPLE = {"dev": 2000, "test": 2000}
TIER_TOPK = 10

_STOP = set(
    """a an the and or of to in on for with by from at as is are was were be been being this that these
    those it its their they them we our us he she his her has have had do does did not no but if then than
    so such which who whom whose what when where while how why can could may might will would should must
    also into over under between among about after before during through via both each other others more most
    some any many much several various further thus hence however therefore here there all only same different
    one two three first second new well very""".split()
)
_GENERIC = set(
    """method methods approach approaches work works prior previous paper papers study studies propose proposed
    proposes use used uses using follow following follows recent recently existing model models result results
    performance shown show shows based see details setting settings similar etc et al technique techniques
    framework frameworks literature research researchers line lines related reference references work's
    adopt adopted adopts employ employed employs apply applied applies introduce introduced introduces
    inspired original implementation implementations code official default baseline baselines""".split()
)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-]+")


def _split_of(paper_id: str) -> str:
    return "dev" if hashlib.sha1(paper_id.encode()).digest()[0] % 2 == 0 else "test"


def _surnames(authors: list[str] | None) -> set[str]:
    out = set()
    for a in authors or []:
        parts = re.sub(r"[^\w\s'’\-]", " ", a).split()
        if parts:
            out.add(parts[-1])
    return out


def _content_words(text: str) -> int:
    return sum(1 for w in _WORD_RE.findall(text) if w.lower() not in _STOP and w.lower() not in _GENERIC)


def _alpha_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    return sum(c.isalpha() for c in chars) / max(1, len(chars))


def extract_t1_candidates(settings: Settings, run_id: str, papers: pl.DataFrame) -> pl.DataFrame:
    """Every body sentence of a QUERY_YEAR paper that carries a citation marker."""
    year = dict(zip(papers["paper_id"].to_list(), papers["year"].to_list()))
    citing = papers.filter(pl.col("year") == QUERY_YEAR)["paper_id"]
    paras = (
        pl.scan_parquet(settings.snapshot_dir(run_id) / "passages.parquet")
        .filter(
            pl.col("paper_id").is_in(citing.implode())
            & (pl.col("kind") == "paragraph")
            & (pl.col("section_type") == "body")
            & (pl.col("citations").list.len() > 0)
        )
        .select("passage_id", "paper_id", "section", "text", "citations")
        .collect()
    )
    rows: list[dict[str, Any]] = []
    for r in paras.iter_rows(named=True):
        cits, text = r["citations"], r["text"]
        for si, s in enumerate(split_sentences(text, [(c["start"], c["end"]) for c in cits])):
            cs = [c for c in cits if s.start <= c["start"] < s.end]
            if not cs:
                continue
            cited = {c["cited_paper_id"] for c in cs if c["cited_paper_id"]} - {r["paper_id"]}
            gold = sorted(g for g in cited if year.get(g, 9999) <= EVAL_MAX_YEAR)
            rows.append(
                {
                    "query_id": f"t1:{r['passage_id']}:{si}",
                    "citing_paper_id": r["paper_id"],
                    "passage_id": r["passage_id"],
                    "section": r["section"],
                    "raw_sentence": s.text,
                    "marker_spans": [[c["start"] - s.start, c["end"] - s.start] for c in cs],
                    "n_markers": len(cs),
                    "n_cited_in_corpus": len(cited),
                    "n_cited_after_cutoff": len(cited) - len(gold),
                    "gold": gold,
                    "cited_in_corpus": sorted(cited),
                }
            )
    return pl.DataFrame(rows)


def clean_and_filter_t1(cand: pl.DataFrame, papers: pl.DataFrame) -> pl.DataFrame:
    """Add `query`, `names_hit` and `drop_reason` (null = kept)."""
    authors = dict(zip(papers["paper_id"].to_list(), papers["authors"].to_list()))
    names = {}
    titles = dict(zip(papers["paper_id"].to_list(), papers["title"].to_list()))
    abstracts = dict(zip(papers["paper_id"].to_list(), papers["abstract"].to_list()))
    queries, reasons, named = [], [], []
    seen: set[str] = set()
    for r in cand.iter_rows(named=True):
        surn: set[str] = set()
        for pid in r["cited_in_corpus"]:
            surn |= _surnames(authors.get(pid))
        q = clean_citation_sentence(r["raw_sentence"], [tuple(x) for x in r["marker_spans"]], surn)
        queries.append(q)
        n_words = len(q.split())
        reason = None
        if not r["gold"]:
            reason = "no_gold_le_2024" if r["n_cited_in_corpus"] else "no_in_corpus_citation"
        elif r["n_markers"] > T1_MAX_MARKERS:
            reason = "too_many_citations"
        elif n_words < T1_MIN_WORDS:
            reason = "too_short"
        elif n_words > T1_MAX_WORDS:
            reason = "too_long"
        elif _alpha_ratio(q) < T1_MIN_ALPHA:
            reason = "not_prose"
        elif _content_words(q) < T1_MIN_CONTENT_WORDS:
            reason = "generic"
        else:
            key = q.lower()
            if key in seen:
                reason = "duplicate_text"
            seen.add(key)
        reasons.append(reason)
        hit = None
        if reason is None:
            for pid in r["gold"]:
                if pid not in names:
                    names[pid] = paper_names(titles.get(pid) or "", abstracts.get(pid) or "")
                h = sentence_names_paper(q, *names[pid])
                if h:
                    hit = h
                    break
        named.append(hit)
    return cand.with_columns(
        pl.Series("query", queries), pl.Series("drop_reason", reasons, dtype=pl.String),
        pl.Series("names_hit", named, dtype=pl.String),
    )


def _tiers(df: pl.DataFrame, index: BM25Index) -> pl.DataFrame:
    hits = index.search(df["query"].to_list(), k=TIER_TOPK)
    lexical = [bool(set(g) & {d for d, _ in h}) for g, h in zip(df["gold"].to_list(), hits)]
    return df.with_columns(pl.Series("bm25_top10_hit", lexical)).with_columns(
        pl.when(pl.col("names_hit").is_not_null())
        .then(pl.lit("named"))
        .when(pl.col("bm25_top10_hit"))
        .then(pl.lit("lexical"))
        .otherwise(pl.lit("hard"))
        .alias("tier")
    )


def _sample_per_paper(df: pl.DataFrame, per_paper: int, n: int, seed: int) -> pl.DataFrame:
    df = df.sample(fraction=1.0, shuffle=True, seed=seed)
    df = df.with_columns(pl.int_range(pl.len()).over("citing_paper_id").alias("_r")).filter(pl.col("_r") < per_paper)
    return df.drop("_r").sample(n=min(n, df.height), shuffle=True, seed=seed + 1).sort("query_id")


def build_t1_t2(settings: Settings, run_id: str, version: str, force: bool = False) -> Path:
    out = settings.data_root / "eval" / version
    if (out / "manifest.json").exists() and not force:
        raise SystemExit(f"{out} exists; pass --force to rebuild")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bm25_dir = build_paper_bm25(settings, run_id, "eval")
    index = BM25Index(bm25_dir)
    papers = paper_corpus(settings, run_id, "full")
    venue = dict(zip(papers["paper_id"].to_list(), papers["venue"].to_list()))

    # ---- T1
    log.info("T1: extracting citation sentences")
    cand = extract_t1_candidates(settings, run_id, papers)
    cand = clean_and_filter_t1(cand, papers)
    cand = cand.with_columns(
        pl.col("citing_paper_id").map_elements(_split_of, return_dtype=pl.String).alias("split"),
        pl.col("citing_paper_id").replace_strict(venue, default=None).alias("venue"),
    )
    drops = dict(cand.group_by("drop_reason").len().iter_rows())
    pool = cand.filter(pl.col("drop_reason").is_null()).drop("drop_reason")
    log.info("T1: %d candidates, %d kept; computing BM25 tiers", cand.height, pool.height)
    pool = _tiers(pool, index)
    pool = pool.with_columns(pl.lit("t1").alias("task"), pl.col("gold").list.len().alias("n_gold"))
    pool.write_parquet(out / "t1_pool.parquet")
    t1 = {}
    for i, split in enumerate(("dev", "test")):
        t1[split] = _sample_per_paper(pool.filter(pl.col("split") == split), T1_PER_PAPER, T1_SAMPLE[split], SEED + 10 * i)
        t1[split].write_parquet(out / f"t1_{split}.parquet")

    # ---- T2
    log.info("T2: paper -> references")
    edges = pl.read_parquet(settings.snapshot_dir(run_id) / "edges.parquet")
    yr = papers.select("paper_id", "year")
    t2_all = (
        papers.filter(pl.col("year") == QUERY_YEAR)
        .select(
            pl.col("paper_id").alias("citing_paper_id"), "venue", "title", "abstract", "abstract_source"
        )
        .join(
            edges.filter(~pl.col("is_self"))
            .join(yr.rename({"paper_id": "cited_paper_id", "year": "cited_year"}), on="cited_paper_id")
            .group_by("citing_paper_id")
            .agg(
                pl.col("cited_paper_id").filter(pl.col("cited_year") <= EVAL_MAX_YEAR).unique().sort().alias("gold"),
                (pl.col("cited_year") > EVAL_MAX_YEAR).sum().alias("n_refs_after_cutoff"),
            ),
            on="citing_paper_id",
            how="left",
        )
        .with_columns(pl.col("gold").fill_null([]))
    )
    t2_all = t2_all.with_columns(
        pl.when(pl.col("abstract_source") == "none")
        .then(pl.lit("no_abstract"))
        .when(pl.col("gold").list.len() == 0)
        .then(pl.lit("no_gold_le_2024"))
        .otherwise(None)
        .alias("drop_reason")
    )
    t2_drops = dict(t2_all.group_by("drop_reason").len().iter_rows())
    t2_pool = (
        t2_all.filter(pl.col("drop_reason").is_null())
        .drop("drop_reason")
        .with_columns(
            ("t2:" + pl.col("citing_paper_id")).alias("query_id"),
            (pl.col("title") + "\n" + pl.col("abstract")).alias("query"),
            pl.col("citing_paper_id").map_elements(_split_of, return_dtype=pl.String).alias("split"),
            pl.col("gold").list.len().alias("n_gold"),
            pl.lit("t2").alias("task"),
        )
    )
    t2_pool.write_parquet(out / "t2_pool.parquet")
    t2 = {}
    for i, split in enumerate(("dev", "test")):
        t2[split] = t2_pool.filter(pl.col("split") == split).sample(
            n=min(T2_SAMPLE[split], t2_pool.filter(pl.col("split") == split).height), shuffle=True, seed=SEED + 100 + i
        ).sort("query_id")
        t2[split].write_parquet(out / f"t2_{split}.parquet")

    def tiers(df: pl.DataFrame) -> dict[str, int]:
        return dict(sorted(df.group_by("tier").len().iter_rows()))

    def dist(s: pl.Series) -> dict[str, float]:
        return {k: float(s.quantile(q)) for k, q in [("p5", 0.05), ("p25", 0.25), ("median", 0.5), ("p75", 0.75), ("p95", 0.95)]} | {"mean": round(float(s.mean()), 2), "max": int(s.max())}

    write_manifest(
        out,
        {
            "name": "test sets T1, T2",
            "version": version,
            "snapshot": run_id,
            "created": utc_now(),
            "code": code_version(),
            "tier_index": {"path": str(bm25_dir.relative_to(settings.data_root)), "manifest": index.manifest},
            "parameters": {
                "query_year": QUERY_YEAR, "gold_max_year": EVAL_MAX_YEAR, "seed": SEED,
                "t1": {"min_words": T1_MIN_WORDS, "max_words": T1_MAX_WORDS, "max_markers": T1_MAX_MARKERS,
                       "min_content_words": T1_MIN_CONTENT_WORDS, "min_alpha": T1_MIN_ALPHA,
                       "per_paper": T1_PER_PAPER, "sample": T1_SAMPLE, "tier_topk": TIER_TOPK,
                       "sections": "body paragraphs"},
                "t2": {"sample": T2_SAMPLE, "query": "title + abstract (metadata, else TEI)"},
                "split": "sha1(citing paper_id)[0] even -> dev, odd -> test",
            },
            "counts": {
                "t1": {
                    "candidate_sentences": cand.height,
                    "drop_reasons": {str(k): v for k, v in drops.items()},
                    "pool": pool.height,
                    "pool_by_split": dict(pool.group_by("split").len().iter_rows()),
                    "pool_tiers": tiers(pool),
                    "pool_citing_papers": pool["citing_paper_id"].n_unique(),
                    **{split: {"queries": t1[split].height, "citing_papers": t1[split]["citing_paper_id"].n_unique(),
                               "tiers": tiers(t1[split]), "n_gold": dist(t1[split]["n_gold"])} for split in t1},
                },
                "t2": {
                    "query_papers": t2_all.height,
                    "drop_reasons": {str(k): v for k, v in t2_drops.items()},
                    "pool": t2_pool.height,
                    "pool_by_split": dict(t2_pool.group_by("split").len().iter_rows()),
                    **{split: {"queries": t2[split].height, "n_gold": dist(t2[split]["n_gold"])} for split in t2},
                },
            },
            "wall_seconds": round(time.time() - t0, 1),
        },
    )
    return out
