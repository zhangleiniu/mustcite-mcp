"""`snapshot`: freeze one corpus run's paper table plus public links into this project's data root.

Inputs (read-only; locations in config.CorpusInputs):
- masterset-toolkit's `all_papers_with_refs.parquet` (paper table with in-corpus references);
- OpenPapers' `metadata/<venue>/<venue>_<year>.json` (official url, OpenReview id, DOI);
- optional, when a pipeline runs the toolkit: its `pipeline.lock` and `dataframe-ready.json` (marker of the latest
  run), and `raw-data-ready.json` (written when the metadata was last replaced).

Outputs in `snapshots/<run_id>/`:
- `papers.parquet`: one row per paper, with `url`, `openreview_id`, `doi`, and the fallback key
  `(venue, year, original_id)`.
- `edges.parquet`: one row per matched reference (citing -> cited), including self-references and
  repeated pairs exactly as in the parquet; flags mark both. `ref_tei_id` is the reference's GROBID
  `xml:id` (masterset-toolkit `tei_id`, since d92018a), null for Nougat references and older runs.
- `manifest.json`: input paths, checksums, raw/ consistency checks, counts, coverage per venue.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from .config import Settings
from .manifest import code_version, mtime_utc, sha256_file, utc_now, write_manifest

log = logging.getLogger(__name__)

_METADATA_FILE_RE = re.compile(r"^(?P<venue>[a-z0-9]+)_(?P<year>\d{4})\.json$")
_OPENREVIEW_RE = re.compile(r"openreview\.net/(?:forum|pdf)\?(?:.*&)?id=([A-Za-z0-9_\-]+)")
_BIBTEX_DOI_RE = re.compile(r"""(?i)\bdoi\s*=\s*[{"]\s*([^}"]+?)\s*[}"]""")
_DOI_PREFIX_RE = re.compile(r"(?i)^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)")
_FULLTEXT_SUFFIXES = (".grobid.tei.xml", ".md")

_REF_DTYPE = pl.List(
    pl.Struct(
        {
            "target": pl.Utf8,
            "tei_id": pl.Utf8,  # GROBID xml:id; absent (null) before masterset-toolkit d92018a
            "matched_paper_id": pl.Utf8,
            "title": pl.Utf8,
            "title_from_ref": pl.Utf8,
            "venue": pl.Utf8,
            "year": pl.Int64,
        }
    )
)


class SnapshotError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Small parsers (unit-tested)
# ---------------------------------------------------------------------------


def live_paper_id(namespace: uuid.UUID, title: str, venue: str, year: int, original_id: str) -> str:
    """Same formula as masterset-toolkit's dataframe builder (`preprocessing/dataframe_builder/1-dataframe-builder.py`)."""
    key = f"{title.strip().lower()}|{venue.strip().lower()}|{int(year)}|{original_id.strip().lower()}"
    return str(uuid.uuid5(namespace, key))


def normalize_doi(raw: str | None) -> str | None:
    if not raw:
        return None
    doi = _DOI_PREFIX_RE.sub("", raw.strip()).strip().lower()
    return doi if doi.startswith("10.") and "/" in doi else None


def doi_from_bibtex(bibtex: str | None) -> str | None:
    if not bibtex:
        return None
    m = _BIBTEX_DOI_RE.search(bibtex)
    return normalize_doi(m.group(1)) if m else None


def openreview_id_from(*urls: str | None) -> str | None:
    for url in urls:
        if url:
            m = _OPENREVIEW_RE.search(url)
            if m:
                return m.group(1)
    return None


def file_stem(path: str) -> str:
    """Filename without directory and without the pdf / TEI / markdown suffix."""
    name = path.rsplit("/", 1)[-1]
    for suffix in (".pdf", *_FULLTEXT_SUFFIXES):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def run_start_utc(run_id: str) -> datetime:
    """Run ids are the UTC start time, `YYYYmmdd-HHMMSS`."""
    return datetime.strptime(run_id, "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------


def _check_lock(settings: Settings, when: str) -> None:
    lock = settings.corpus.lock
    if lock is not None and lock.exists():
        raise SnapshotError(f"{lock} exists ({when}); a pipeline run is in progress. Retry later.")


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _list_metadata_files(metadata_dir: Path) -> list[tuple[str, int, Path]]:
    files = []
    for venue_dir in sorted(p for p in metadata_dir.iterdir() if p.is_dir()):
        for f in sorted(venue_dir.glob("*.json")):  # `*.json.bak` does not match
            m = _METADATA_FILE_RE.match(f.name)
            if m and m.group("venue") == venue_dir.name:
                files.append((venue_dir.name, int(m.group("year")), f))
    return files


def _check_raw_belongs_to_run(
    run_id: str,
    run_marker: dict[str, Any] | None,
    raw_marker: dict[str, Any] | None,
    raw_marker_path: Path,
    metadata_files: list[tuple[str, int, Path]],
) -> dict[str, Any]:
    """The metadata is replaced on every push; confirm the copy on disk is the one this run consumed."""
    checks: dict[str, Any] = {}
    problems: list[str] = []

    marker_is_this_run = run_marker is not None and run_marker.get("run_id") == run_id
    checks["dataframe_ready_is_this_run"] = marker_is_this_run
    raw_batch = raw_marker.get("batch_id") if raw_marker else None
    checks["raw_batch_id"] = raw_batch
    if marker_is_this_run:
        expected = run_marker.get("source_batch_id")
        checks["run_source_batch_id"] = expected
        checks["batch_id_match"] = raw_batch == expected
        if raw_batch != expected:
            problems.append(f"raw batch {raw_batch} != run source batch {expected}")
    else:
        checks["batch_id_match"] = None
        problems.append("dataframe-ready.json describes another run; cannot confirm raw/ batch id")

    start = run_start_utc(run_id)
    newest = max(f.stat().st_mtime for _, _, f in metadata_files)
    newest_dt = datetime.fromtimestamp(newest, timezone.utc)
    checks["run_start_utc"] = start.strftime("%Y-%m-%dT%H:%M:%SZ")
    checks["newest_metadata_mtime_utc"] = newest_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    checks["metadata_older_than_run_start"] = newest_dt <= start
    if newest_dt > start:
        problems.append("a raw/metadata file was modified after the run started")
    if raw_marker is not None:
        marker_dt = datetime.fromtimestamp(raw_marker_path.stat().st_mtime, timezone.utc)
        checks["raw_marker_mtime_utc"] = marker_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        checks["metadata_older_than_raw_marker"] = newest_dt <= marker_dt
        if newest_dt > marker_dt:
            problems.append("a raw/metadata file is newer than raw-data-ready.json")
    checks["problems"] = problems
    return checks


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _load_metadata(
    metadata_files: list[tuple[str, int, Path]], namespace: uuid.UUID
) -> pl.DataFrame:
    rows = []
    for venue, year, path in metadata_files:
        for rec in json.loads(path.read_text(encoding="utf-8")):
            pdf_path = rec.get("pdf_path")
            if not pdf_path:
                continue  # never downloaded, so never in the parquet
            source_ids = rec.get("source_ids")
            extra = rec.get("bibtex_extra")
            rows.append(
                {
                    "meta_paper_id": live_paper_id(
                        namespace,
                        str(rec.get("title", "")),
                        str(rec.get("conference", venue)),
                        int(rec.get("year", year)),
                        str(rec.get("id", "")),
                    ),
                    "meta_venue": venue,
                    "meta_year": year,
                    "original_id": str(rec.get("id", "")),
                    "meta_stem": file_stem(str(pdf_path)),
                    "url": (str(rec["url"]).strip() or None) if rec.get("url") else None,
                    "openreview_url": rec.get("openreview_url") or None,
                    "source_openreview": source_ids.get("openreview")
                    if isinstance(source_ids, dict)
                    else None,
                    "extra_doi": normalize_doi(str(extra.get("doi")))
                    if isinstance(extra, dict) and extra.get("doi")
                    else None,
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None)


def _join_metadata(papers: pl.DataFrame, meta: pl.DataFrame) -> pl.DataFrame:
    """Exact id recomputation first; `(venue, year, pdf filename stem)` as fallback."""
    meta_cols = [c for c in meta.columns if c not in ("meta_paper_id", "meta_venue", "meta_year", "meta_stem")]

    dup_ids = meta.filter(pl.col("meta_paper_id").is_duplicated())
    if dup_ids.height:
        log.warning("%d metadata records share a computed id; keeping the first", dup_ids.height)
    by_id = papers.join(
        meta.unique("meta_paper_id", keep="first").rename({"meta_paper_id": "paper_id"}).select(
            "paper_id", *meta_cols
        ),
        on="paper_id",
        how="left",
    ).with_columns(
        pl.when(pl.col("original_id").is_not_null())
        .then(pl.lit("paper_id"))
        .otherwise(None)
        .alias("metadata_match")
    )

    matched = by_id.filter(pl.col("metadata_match").is_not_null())
    rest = by_id.filter(pl.col("metadata_match").is_null()).drop(meta_cols)
    if rest.height == 0:
        return matched
    stem_meta = meta.unique(["meta_venue", "meta_year", "meta_stem"], keep="none").select(
        pl.col("meta_venue").alias("venue"),
        pl.col("meta_year").alias("year"),
        pl.col("meta_stem").alias("fulltext_stem"),
        *meta_cols,
    )
    by_stem = rest.join(stem_meta, on=["venue", "year", "fulltext_stem"], how="left").with_columns(
        pl.when(pl.col("original_id").is_not_null())
        .then(pl.lit("venue_year_filename"))
        .otherwise(None)
        .alias("metadata_match")
    )
    return pl.concat([matched, by_stem.select(matched.columns)])


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_snapshot(
    settings: Settings, run_id: str, *, force: bool = False, allow_raw_mismatch: bool = False
) -> Path:
    t0 = time.monotonic()
    namespace = uuid.UUID(settings.paper_uuid_namespace)
    _check_lock(settings, "before reading")

    corpus = settings.corpus
    parquet_path = corpus.parquet_path(run_id)
    if not parquet_path.exists():
        raise SnapshotError(f"no parquet for run {run_id}: {parquet_path}")

    out_dir = settings.snapshot_dir(run_id)
    if out_dir.exists() and not force:
        raise SnapshotError(f"{out_dir} exists; pass --force to rebuild it")

    run_marker_path = corpus.run_marker
    raw_marker_path = corpus.raw_marker
    run_marker = _read_json(run_marker_path) if run_marker_path else None
    raw_marker = _read_json(raw_marker_path) if raw_marker_path else None
    marker_is_this_run = run_marker is not None and run_marker.get("run_id") == run_id

    # --- parquet integrity -------------------------------------------------
    log.info("hashing %s", parquet_path)
    parquet_sha = sha256_file(parquet_path)
    if marker_is_this_run and run_marker.get("checksum") and run_marker["checksum"] != parquet_sha:
        raise SnapshotError(
            f"parquet checksum {parquet_sha} != dataframe-ready.json {run_marker['checksum']}"
        )

    # --- raw/metadata belongs to this run -----------------------------------
    metadata_dir = corpus.require("metadata_dir")
    metadata_files = _list_metadata_files(metadata_dir)
    if run_marker_path is None and raw_marker_path is None:
        raw_checks = {"skipped": "no pipeline markers configured", "problems": []}
    else:
        raw_checks = _check_raw_belongs_to_run(run_id, run_marker, raw_marker, raw_marker_path, metadata_files)
    if raw_checks["problems"] and not allow_raw_mismatch:
        raise SnapshotError(
            "the metadata may not belong to this run: "
            + "; ".join(raw_checks["problems"])
            + " (pass --allow-raw-mismatch to continue; unmatched papers will be reported)"
        )

    # --- load ----------------------------------------------------------------
    log.info("reading parquet")
    raw = pl.read_parquet(parquet_path)
    papers = raw.with_columns(
        pl.col("authors").str.json_decode(pl.List(pl.Utf8)),
        pl.col("references").str.json_decode(_REF_DTYPE),
        pl.col("path").alias("fulltext_path"),
        pl.col("path").str.extract(r"^([a-z]+)_output/").alias("fulltext_source"),
        pl.col("path").map_elements(file_stem, return_dtype=pl.Utf8).alias("fulltext_stem"),
    ).drop("path")

    log.info("reading %d metadata files", len(metadata_files))
    meta = _load_metadata(metadata_files, namespace)

    # --- join ----------------------------------------------------------------
    joined = _join_metadata(papers.drop("references"), meta)
    joined = joined.with_columns(
        pl.struct("openreview_url", "source_openreview", "url")
        .map_elements(
            lambda r: r["source_openreview"]
            or openreview_id_from(r["openreview_url"], r["url"]),
            return_dtype=pl.Utf8,
        )
        .alias("openreview_id"),
        pl.col("bibtex").map_elements(doi_from_bibtex, return_dtype=pl.Utf8).alias("bibtex_doi"),
    ).with_columns(
        pl.coalesce("bibtex_doi", "extra_doi").alias("doi"),
        pl.when(pl.col("bibtex_doi").is_not_null())
        .then(pl.lit("bibtex"))
        .when(pl.col("extra_doi").is_not_null())
        .then(pl.lit("bibtex_extra"))
        .otherwise(None)
        .alias("doi_source"),
    )

    # --- full text on disk ---------------------------------------------------
    run_data = corpus.require("fulltext_root")
    joined = joined.with_columns(
        pl.col("fulltext_path")
        .map_elements(lambda p: bool(p) and (run_data / p).is_file(), return_dtype=pl.Boolean)
        .alias("fulltext_exists")
    )

    # --- edges ---------------------------------------------------------------
    edges = (
        papers.select(pl.col("paper_id").alias("citing_paper_id"), "references")
        .explode("references")
        .unnest("references")
        .filter(pl.col("matched_paper_id").is_not_null())
        .select(
            "citing_paper_id",
            pl.col("matched_paper_id").alias("cited_paper_id"),
            pl.col("target").alias("ref_target"),
            pl.col("tei_id").alias("ref_tei_id"),
            pl.col("title_from_ref").alias("ref_title"),
        )
        .with_columns(
            (pl.col("citing_paper_id") == pl.col("cited_paper_id")).alias("is_self"),
            pl.struct("citing_paper_id", "cited_paper_id").is_first_distinct().not_().alias(
                "is_repeat"
            ),
        )
    )
    all_ids = set(papers["paper_id"].to_list())
    dangling = edges.filter(~pl.col("cited_paper_id").is_in(list(all_ids))).height
    n_refs = edges.group_by("citing_paper_id").len("n_in_corpus_refs")
    joined = joined.join(
        n_refs.rename({"citing_paper_id": "paper_id"}), on="paper_id", how="left"
    ).with_columns(pl.col("n_in_corpus_refs").fill_null(0))

    # A DOI or url is only usable as a paper identifier if it names one paper. Volume-level DOIs
    # (ECCV 2022) and conflicting chapter DOIs are dropped; shared urls (UAI listing pages) are
    # kept, since they are still the official public page, but flagged.
    doi_shared = (pl.col("doi").is_not_null()) & (pl.len().over("doi") > 1)
    shared_dois = joined.filter(doi_shared).select("paper_id", "venue", "year", "doi")
    joined = joined.with_columns(
        pl.when(doi_shared).then(None).otherwise(pl.col("doi")).alias("doi"),
        pl.when(doi_shared).then(None).otherwise(pl.col("doi_source")).alias("doi_source"),
        (pl.col("url").is_not_null() & (pl.len().over("url") == 1)).alias("url_unique"),
    )

    papers_out = joined.select(
        "paper_id",
        "venue",
        "year",
        "original_id",
        "title",
        "abstract",
        "authors",
        "url",
        "url_unique",
        "openreview_id",
        "doi",
        "doi_source",
        "bibtex",
        "fulltext_path",
        "fulltext_source",
        "fulltext_exists",
        "n_in_corpus_refs",
        "metadata_match",
    ).sort(["year", "venue", "paper_id"])

    # --- counts and coverage ---------------------------------------------------
    n_papers = papers_out.height
    n_edges = edges.height
    n_self = int(edges["is_self"].sum())
    n_repeat_nonself = edges.filter(~pl.col("is_self") & pl.col("is_repeat")).height
    cov_exprs = [
        pl.len().alias("papers"),
        pl.col("url").is_not_null().mean().alias("url"),
        pl.col("url_unique").mean().alias("url_unique"),
        pl.col("openreview_id").is_not_null().mean().alias("openreview_id"),
        pl.col("doi").is_not_null().mean().alias("doi"),
        (pl.col("abstract").str.strip_chars() != "").mean().alias("abstract"),
        ((pl.col("fulltext_source") == "grobid") & pl.col("fulltext_exists")).mean().alias("tei"),
        pl.col("fulltext_exists").mean().alias("any_fulltext"),
    ]
    coverage = papers_out.group_by("venue").agg(cov_exprs).sort("venue")
    total_cov = papers_out.select(pl.lit("ALL").alias("venue"), *cov_exprs)
    coverage = pl.concat([coverage, total_cov.cast(coverage.schema)])
    no_url = papers_out.filter(pl.col("url").is_null()).select(
        "paper_id", "venue", "year", "original_id", "title"
    )
    no_metadata = papers_out.filter(pl.col("metadata_match").is_null()).height
    meta_not_in_run = meta.filter(
        ~pl.col("meta_paper_id").is_in(list(all_ids))
    ).select("meta_venue", "meta_year", "original_id")

    _check_lock(settings, "after reading")

    # --- write atomically ------------------------------------------------------
    tmp_dir = out_dir.with_name(out_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    papers_out.write_parquet(tmp_dir / "papers.parquet", compression="zstd")
    edges.write_parquet(tmp_dir / "edges.parquet", compression="zstd")

    manifest: dict[str, Any] = {
        "kind": "snapshot",
        "run_id": run_id,
        "created_at": utc_now(),
        "code": code_version(),
        "parameters": {
            "paper_uuid_namespace": str(namespace),
            "allow_raw_mismatch": allow_raw_mismatch,
        },
        "inputs": {
            "parquet": {"path": str(parquet_path), "sha256": parquet_sha, "mtime_utc": mtime_utc(parquet_path)},
            "dataframe_ready": {"path": str(run_marker_path) if run_marker_path else None, "content": run_marker},
            "raw_data_ready": {
                "path": str(raw_marker_path) if raw_marker_path else None,
                "batch_id": raw_marker.get("batch_id") if raw_marker else None,
                "venues_updated": raw_marker.get("venues_updated") if raw_marker else None,
                "mtime_utc": mtime_utc(raw_marker_path) if raw_marker else None,
            },
            "metadata_dir": str(metadata_dir),
            "metadata_files": {
                f"{v}/{f.name}": {"mtime_utc": mtime_utc(f), "bytes": f.stat().st_size}
                for v, _, f in metadata_files
            },
            "fulltext_root": str(run_data),
        },
        "raw_consistency": raw_checks,
        "counts": {
            "papers": n_papers,
            "papers_expected_from_marker": run_marker.get("paper_count") if marker_is_this_run else None,
            "edges_matched": n_edges,
            "edges_expected_from_marker": run_marker.get("reference_edge_count") if marker_is_this_run else None,
            "edges_self": n_self,
            "edges_non_self": n_edges - n_self,
            "edges_non_self_repeated_pairs": n_repeat_nonself,
            "edges_distinct_non_self": n_edges - n_self - n_repeat_nonself,
            "edges_dangling": dangling,
            "papers_without_metadata_match": no_metadata,
            "metadata_match_methods": dict(
                papers_out.group_by("metadata_match").len().iter_rows()
            ),
            "metadata_records_with_pdf": meta.height,
            "metadata_records_not_in_run": meta_not_in_run.height,
            "fulltext_source": dict(papers_out.group_by("fulltext_source").len().iter_rows()),
            "fulltext_missing_on_disk": int((~papers_out["fulltext_exists"]).sum()),
            "doi_source": dict(papers_out.group_by("doi_source").len().iter_rows()),
            "doi_dropped_shared": shared_dois.height,
            "papers_with_shared_url": int((~papers_out["url_unique"]).sum()),
        },
        "coverage_by_venue": coverage.to_dicts(),
        "papers_without_url": no_url.to_dicts(),
        "dois_dropped_shared": shared_dois.group_by("venue", "year", "doi")
        .len("papers")
        .sort("venue", "year", "doi")
        .to_dicts(),
        "shared_urls": papers_out.filter(~pl.col("url_unique"))
        .group_by("venue", "year", "url")
        .len("papers")
        .sort("venue", "year", "url")
        .to_dicts(),
        "metadata_records_not_in_run": meta_not_in_run.head(200).to_dicts(),
        "outputs": {
            "papers.parquet": {"rows": n_papers},
            "edges.parquet": {"rows": n_edges},
        },
        "wall_time_seconds": None,
    }
    manifest["wall_time_seconds"] = round(time.monotonic() - t0, 1)
    write_manifest(tmp_dir, manifest)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_dir.rename(out_dir)
    log.info("wrote %s in %.0fs", out_dir, manifest["wall_time_seconds"])
    return out_dir
