"""Retrieval chunks derived from passages.parquet units.

Chunkings (by name):
- `para`: abstract + body paragraphs; units repeated in >= TEMPLATE_MIN_PAPERS papers dropped; consecutive
  short units in the same section merged up to MERGE_TARGET chars; units over SPLIT_MAX chars split at
  sentence boundaries into ~MERGE_TARGET-char pieces. Text prefixed with "<title> | <section>".
- `para_app`: the same plus appendix paragraphs.

Output: snapshots/<run_id>/chunks/<name>/<build>/chunks.parquet with chunk_id, paper_id, section, text, n_chars,
unit_seqs; manifest.json.
"""

from __future__ import annotations

import time
from pathlib import Path

import polars as pl

from .config import Settings
from .corpus import build_max_year
from .manifest import code_version, utc_now, write_manifest
from .sentences import split_sentences

TEMPLATE_MIN_PAPERS = 5
MERGE_MIN = 300
MERGE_TARGET = 1200
SPLIT_MAX = 2400

CHUNKINGS = {
    "para": ("abstract", "body"),
    "para_app": ("abstract", "body", "appendix"),
}


def chunks_dir(settings: Settings, run_id: str, name: str, build: str) -> Path:
    return settings.snapshot_dir(run_id) / "chunks" / name / build


def _split_long(text: str) -> list[str]:
    sents = split_sentences(text)
    out, cur = [], ""
    for s in sents:
        if cur and len(cur) + len(s.text) + 1 > MERGE_TARGET:
            out.append(cur)
            cur = s.text
        else:
            cur = f"{cur} {s.text}".strip()
    if cur:
        out.append(cur)
    # sentences longer than SPLIT_MAX (flattened tables, proofs): hard cut
    final = []
    for t in out:
        while len(t) > SPLIT_MAX:
            cut = t.rfind(" ", 0, MERGE_TARGET) or MERGE_TARGET
            final.append(t[:cut])
            t = t[cut:].strip()
        final.append(t)
    return [t for t in final if t]


def _chunk_paper(rows: list[dict]) -> list[tuple[str, str, list[int]]]:
    """rows: units of one paper in document order -> [(section, text, unit_seqs)]."""
    out: list[tuple[str, str, list[int]]] = []
    buf_sec, buf_text, buf_seqs = None, "", []

    def flush():
        nonlocal buf_sec, buf_text, buf_seqs
        if buf_text:
            out.append((buf_sec or "", buf_text, buf_seqs))
        buf_sec, buf_text, buf_seqs = None, "", []

    for r in rows:
        sec = r["section"] or ("Abstract" if r["section_type"] == "abstract" else "")
        text = r["text"]
        if len(text) > SPLIT_MAX:
            flush()
            for piece in _split_long(text):
                out.append((sec, piece, [r["seq"]]))
            continue
        if buf_text and (sec != buf_sec or len(buf_text) + len(text) + 1 > MERGE_TARGET or len(buf_text) >= MERGE_MIN):
            flush()
        if not buf_text:
            buf_sec = sec
        buf_text = f"{buf_text}\n{text}" if buf_text else text
        buf_seqs.append(r["seq"])
    flush()
    return out


def build_chunks(settings: Settings, run_id: str, name: str, build: str, force: bool = False) -> Path:
    out = chunks_dir(settings, run_id, name, build)
    if (out / "manifest.json").exists() and not force:
        return out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    max_year = build_max_year(build)
    papers = pl.read_parquet(settings.snapshot_dir(run_id) / "papers.parquet", columns=["paper_id", "year", "title"])
    if max_year is not None:
        papers = papers.filter(pl.col("year") <= max_year)
    units = (
        pl.scan_parquet(settings.snapshot_dir(run_id) / "passages.parquet")
        .filter(
            pl.col("paper_id").is_in(papers["paper_id"].implode())
            & (pl.col("kind") == "paragraph")
            & pl.col("section_type").is_in(list(CHUNKINGS[name]))
            & (pl.col("n_papers_same_text") < TEMPLATE_MIN_PAPERS)
            & (pl.col("n_chars") >= 20)
        )
        .select("paper_id", "seq", "section_type", "section", "text")
        .sort("paper_id", "seq")
        .collect()
    )
    ids, pids, secs, texts, seqs = [], [], [], [], []
    for (pid,), g in units.group_by("paper_id", maintain_order=True):
        for i, (sec, text, useqs) in enumerate(_chunk_paper(g.to_dicts())):
            ids.append(f"{pid}:c{i}")
            pids.append(pid)
            secs.append(sec)
            texts.append(text)
            seqs.append(useqs)
    df = pl.DataFrame({"chunk_id": ids, "paper_id": pids, "section": secs, "text": texts, "unit_seqs": seqs})
    df = df.with_columns(pl.col("text").str.len_chars().alias("n_chars"))
    df.write_parquet(out / "chunks.parquet")
    write_manifest(out, {
        "name": f"chunks-{name}", "build": build, "snapshot": run_id, "created": utc_now(), "code": code_version(),
        "parameters": {"section_types": list(CHUNKINGS[name]), "template_min_papers": TEMPLATE_MIN_PAPERS,
                       "merge_min": MERGE_MIN, "merge_target": MERGE_TARGET, "split_max": SPLIT_MAX,
                       "text_prefix": "title | section (added at embedding / indexing time)"},
        "counts": {"papers": int(df["paper_id"].n_unique()), "chunks": df.height, "units": units.height,
                   # str.len_chars() is UInt32 and polars sums in that type: cast first or it wraps at 2^32
                   "chars": int(df["n_chars"].cast(pl.Int64).sum()),
                   "n_chars": {q: float(df["n_chars"].quantile(v)) for q, v in [("p5", .05), ("median", .5), ("p95", .95)]}},
        "wall_seconds": round(time.time() - t0, 1),
    })
    return out


def chunk_texts(settings: Settings, run_id: str, df: pl.DataFrame) -> list[str]:
    titles = dict(pl.read_parquet(settings.snapshot_dir(run_id) / "papers.parquet", columns=["paper_id", "title"]).iter_rows())
    return [f"{titles.get(p, '')} | {s}\n{t}" for p, s, t in zip(df["paper_id"].to_list(), df["section"].to_list(), df["text"].to_list())]


def embed_chunks(settings: Settings, run_id: str, build: str, model_key: str, name: str, force: bool = False,
                 shard_size: int = 200_000, worker: int = 0, n_workers: int = 1) -> Path | None:
    from .dense import Encoder, embed_texts_resumable, embedding_dir

    out = embedding_dir(settings, model_key, run_id, build, f"chunks-{name}")
    if (out / "manifest.json").exists() and not force:
        return out
    cdir = build_chunks(settings, run_id, name, build)
    df = pl.read_parquet(cdir / "chunks.parquet", columns=["chunk_id", "paper_id", "section", "text"])
    params = {"name": f"{model_key}-chunks-{name}", "build": build, "snapshot": run_id, "unit": f"chunks-{name}",
              "chunks_manifest": str(cdir / "manifest.json"), "max_length": 512}
    from .dense import embed_with_reuse, reuse_source

    src = reuse_source(settings, model_key, run_id, build, f"chunks-{name}")
    if src:
        reuse = embedding_dir(settings, model_key, src[0], src[1], f"chunks-{name}")
        if (reuse / "manifest.json").exists():
            edf = pl.read_parquet(chunks_dir(settings, src[0], name, src[1]) / "chunks.parquet",
                                  columns=["chunk_id", "paper_id", "section", "text"])
            reuse_texts = dict(zip(edf["chunk_id"].to_list(), chunk_texts(settings, src[0], edf)))
            del edf
            return embed_with_reuse(model_key, df["chunk_id"].to_list(), chunk_texts(settings, run_id, df), out, reuse,
                                    reuse_texts, params, shard_size=shard_size, worker=worker, n_workers=n_workers)
    enc = Encoder(model_key, max_length=512)
    return embed_texts_resumable(enc, df["chunk_id"].to_list(), chunk_texts(settings, run_id, df), out, shard_size=shard_size,
                                 worker=worker, n_workers=n_workers,
                                 params={"name": f"{model_key}-chunks-{name}", "build": build, "snapshot": run_id,
                                         "unit": f"chunks-{name}", "chunks_manifest": str(cdir / "manifest.json")})
