"""Paper-level corpus for a build: `eval` = papers up to a year cutoff, `full` = all.

The text of a paper document is its title plus abstract. The snapshot's `abstract` column comes from
OpenPapers metadata; when it is empty, the TEI abstract units from `passages.parquet` are used.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from .config import Settings

EVAL_MAX_YEAR = 2024
BUILDS = ("eval", "full")


def build_max_year(build: str) -> int | None:
    if build == "eval":
        return EVAL_MAX_YEAR
    if build == "full":
        return None
    raise ValueError(f"unknown build {build!r}; expected one of {BUILDS}")


def snapshot_papers(settings: Settings, run_id: str, columns: list[str] | None = None) -> pl.DataFrame:
    return pl.read_parquet(settings.served(settings.snapshot_dir(run_id) / "papers.parquet"), columns=columns)


def tei_abstracts(settings: Settings, run_id: str) -> pl.DataFrame:
    """paper_id -> abstract text joined from TEI abstract units."""
    path = settings.served(settings.snapshot_dir(run_id) / "passages.parquet")
    return (
        pl.scan_parquet(path)
        .filter((pl.col("section_type") == "abstract") & (pl.col("kind") == "paragraph"))
        .select("paper_id", "seq", "text")
        .sort("paper_id", "seq")
        .group_by("paper_id", maintain_order=True)
        .agg(pl.col("text").str.join("\n").alias("tei_abstract"))
        .collect()
    )


def paper_corpus(settings: Settings, run_id: str, build: str) -> pl.DataFrame:
    """One row per paper in the build: paper_id, venue, year, title, abstract, abstract_source."""
    max_year = build_max_year(build)
    papers = snapshot_papers(
        settings, run_id, ["paper_id", "venue", "year", "title", "abstract", "authors"]
    )
    if max_year is not None:
        papers = papers.filter(pl.col("year") <= max_year)
    papers = papers.join(tei_abstracts(settings, run_id), on="paper_id", how="left")
    meta_ok = pl.col("abstract").is_not_null() & (pl.col("abstract").str.strip_chars().str.len_chars() >= 20)
    tei_ok = pl.col("tei_abstract").is_not_null() & (pl.col("tei_abstract").str.len_chars() >= 20)
    return (
        papers.with_columns(
            pl.when(meta_ok).then(pl.lit("metadata")).when(tei_ok).then(pl.lit("tei")).otherwise(pl.lit("none")).alias("abstract_source"),
            pl.when(meta_ok)
            .then(pl.col("abstract").str.strip_chars())
            .when(tei_ok)
            .then(pl.col("tei_abstract"))
            .otherwise(pl.lit(""))
            .alias("abstract"),
        )
        .drop("tei_abstract")
        .sort("paper_id")
    )


def paper_text(df: pl.DataFrame) -> list[str]:
    return [f"{t}\n{a}" if a else t for t, a in zip(df["title"].to_list(), df["abstract"].to_list())]


def index_dir(settings: Settings, name: str, run_id: str, build: str) -> Path:
    build_max_year(build)
    return settings.data_root / "indexes" / name / run_id / build
