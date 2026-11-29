"""BM25 indexes (bm25s, English Snowball stemming, English stopwords)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import bm25s
import numpy as np
import polars as pl
import Stemmer

from .config import Settings
from .corpus import index_dir, paper_corpus, paper_text
from .manifest import code_version, utc_now, write_manifest

_STEMMER = Stemmer.Stemmer("english")
PAPER_INDEX = "bm25-paper"


def tokenize(texts: list[str], show_progress: bool = False):
    return bm25s.tokenize(texts, stopwords="en", stemmer=_STEMMER, show_progress=show_progress)


def build_paper_bm25(settings: Settings, run_id: str, build: str, force: bool = False) -> Path:
    out = index_dir(settings, PAPER_INDEX, run_id, build)
    if (out / "manifest.json").exists() and not force:
        return out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    corpus = paper_corpus(settings, run_id, build)
    retriever = bm25s.BM25(k1=1.2, b=0.75)
    retriever.index(tokenize(paper_text(corpus), show_progress=True), show_progress=True)
    retriever.save(str(out / "bm25s"))
    corpus.select("paper_id").write_parquet(out / "doc_ids.parquet")
    write_manifest(
        out,
        {
            "name": PAPER_INDEX,
            "build": build,
            "snapshot": run_id,
            "created": utc_now(),
            "code": code_version(),
            "parameters": {"k1": 1.2, "b": 0.75, "stemmer": "snowball-english", "stopwords": "bm25s en",
                           "document": "title + abstract (metadata, else TEI abstract)"},
            "counts": {
                "documents": corpus.height,
                "abstract_source": dict(corpus.group_by("abstract_source").len().iter_rows()),
            },
            "wall_seconds": round(time.time() - t0, 1),
        },
    )
    return out


class BM25Index:
    """A saved bm25s index whose documents are identified by `doc_ids.parquet`."""

    def __init__(self, path: Path):
        self.path = path
        self.manifest = json.loads((path / "manifest.json").read_text())
        self.retriever = bm25s.BM25.load(str(path / "bm25s"))
        self.doc_ids = np.array(pl.read_parquet(path / "doc_ids.parquet")[:, 0].to_list(), dtype=object)

    def search(self, queries: list[str], k: int = 100, n_threads: int = 16) -> list[list[tuple[str, float]]]:
        tokens = tokenize(queries)
        docs, scores = self.retriever.retrieve(tokens, k=k, n_threads=n_threads, show_progress=False)
        out = []
        for row_d, row_s in zip(docs, scores):
            out.append([(self.doc_ids[d], float(s)) for d, s in zip(row_d, row_s) if s > 0])
        return out


def build_chunk_bm25(settings: Settings, run_id: str, build: str, unit: str, force: bool = False) -> Path:
    """BM25 over passage chunks; `unit` = 'chunks-<chunking>'. Documents carry the 'title | section' prefix."""
    from .chunks import build_chunks, chunk_texts

    chunking = unit.removeprefix("chunks-")
    out = index_dir(settings, f"bm25-{unit}", run_id, build)
    if (out / "manifest.json").exists() and not force:
        return out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cdir = build_chunks(settings, run_id, chunking, build)
    df = pl.read_parquet(cdir / "chunks.parquet", columns=["chunk_id", "paper_id", "section", "text"])
    retriever = bm25s.BM25(k1=1.2, b=0.75)
    retriever.index(tokenize(chunk_texts(settings, run_id, df), show_progress=True), show_progress=True)
    retriever.save(str(out / "bm25s"))
    df.select(pl.col("chunk_id").alias("paper_id")).write_parquet(out / "doc_ids.parquet")
    write_manifest(out, {
        "name": f"bm25-{unit}", "build": build, "snapshot": run_id, "created": utc_now(), "code": code_version(),
        "parameters": {"k1": 1.2, "b": 0.75, "stemmer": "snowball-english", "stopwords": "bm25s en",
                       "document": "title | section + chunk text", "chunks_manifest": str(cdir / "manifest.json")},
        "counts": {"documents": df.height}, "wall_seconds": round(time.time() - t0, 1),
    })
    return out
