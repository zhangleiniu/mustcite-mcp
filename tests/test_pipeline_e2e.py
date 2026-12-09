"""End to end on a synthetic corpus in masterset-toolkit's layout plus OpenPapers metadata, without a GPU:
snapshot -> passages -> every CPU build step (chunks, full text, BM25, citation graph; intent skipped without a model).
This is the path a user of the public tools takes (config.CorpusInputs without a pipeline)."""

import json
import uuid
from pathlib import Path

import polars as pl

from paper_retrieval.config import CorpusInputs, Settings
from paper_retrieval.snapshot import build_snapshot, live_paper_id

NS = "f47ac10b-58cc-4372-a567-0d02b2c3d479"
RUN = "demo"


def _tei(title: str, abstract: str, body: list[str], bibl: list[tuple[str, str]]) -> str:
    bibls = "".join(f'<biblStruct xml:id="{bid}"><analytic><title type="main">{t}</title><author><persName><surname>Doe</surname>'
                    f'</persName></author></analytic><monogr><imprint><date when="2023"/></imprint></monogr></biblStruct>'
                    for bid, t in bibl)
    paras = "".join(f"<p>{p}</p>" for p in body)
    return ('<?xml version="1.0" encoding="UTF-8"?><TEI xmlns="http://www.tei-c.org/ns/1.0" '
            'xmlns:xml="http://www.w3.org/XML/1998/namespace">'
            f'<teiHeader><fileDesc><titleStmt><title>{title}</title></titleStmt></fileDesc>'
            f'<profileDesc><abstract><div><p>{abstract}</p></div></abstract></profileDesc></teiHeader>'
            f'<text><body><div><head n="1">Introduction</head>{paras}</div></body>'
            f'<back><div type="references"><listBibl>{bibls}</listBibl></div></back></text></TEI>')


PAPERS = [  # (original id, title, abstract, year, body paragraphs, references as (tei id, cited original id))
    ("p1", "Sparse attention for long documents", "We make attention sparse to read long documents.", 2023,
     ["Transformers are costly on long inputs, so we sparsify attention over long documents."], []),
    ("p2", "Retrieval augmented summarization", "We summarize long documents with retrieved evidence.", 2024,
     ['We build on sparse attention <ref type="bibr" target="#b0">[1]</ref> to summarize long documents.'], [("b0", "p1")]),
    ("p3", "Benchmarking long document summarizers", "A benchmark for summarizers of long documents.", 2025,
     ['We compare against retrieval augmented summarization <ref type="bibr" target="#b0">[1]</ref> and sparse '
      'attention <ref type="bibr" target="#b1">[2]</ref> as baselines.'], [("b0", "p2"), ("b1", "p1")]),
]


def _ref(oid, i, tei_id, cited_id, title):
    """p3 is shaped like masterset-toolkit d92018a output: a `tei_id`, and a renumbered `target` that differs
    from it (so only the tei_id route resolves its markers). p1/p2 are older output: no `tei_id`."""
    ref = {"target": tei_id, "matched_paper_id": cited_id, "title": title, "title_from_ref": title,
           "venue": "democonf", "year": 2023}
    if oid == "p3":
        ref.update(target=f"b{7 + i}", tei_id=tei_id)
    return ref


def _corpus(tmp_path):
    data, meta_root = tmp_path / "toolkit-data", tmp_path / "openpapers" / "metadata"
    ns = uuid.UUID(NS)
    ids = {oid: live_paper_id(ns, t, "democonf", y, oid) for oid, t, _, y, _, _ in PAPERS}
    titles = {oid: t for oid, t, *_ in PAPERS}
    rows, meta = [], {}
    for oid, title, abstract, year, body, refs in PAPERS:
        rel = f"grobid_output/democonf/{year}/{oid}.grobid.tei.xml"
        (data / rel).parent.mkdir(parents=True, exist_ok=True)
        (data / rel).write_text(_tei(title, abstract, body, [(b, titles[c]) for b, c in refs]), encoding="utf-8")
        rows.append({
            "paper_id": ids[oid], "title": title, "abstract": abstract, "authors": json.dumps(["Ada Lovelace"]),
            "venue": "democonf", "year": year, "bibtex": f"@inproceedings{{{oid}, doi={{10.1234/{oid}}}}}", "path": rel,
            "references": json.dumps([_ref(oid, i, b, ids[c], titles[c]) for i, (b, c) in enumerate(refs)]),
        })
        meta.setdefault(year, []).append({"id": oid, "title": title, "conference": "democonf", "year": year,
                                          "pdf_path": f"papers/democonf/{year}/{oid}.pdf", "url": f"https://example.org/{oid}"})
    pq = data / "train_eval_set" / "v1.0" / "all_papers_with_refs.parquet"
    pq.parent.mkdir(parents=True)
    pl.DataFrame(rows).write_parquet(pq)
    for year, recs in meta.items():
        (meta_root / "democonf").mkdir(parents=True, exist_ok=True)
        (meta_root / "democonf" / f"democonf_{year}.json").write_text(json.dumps(recs))
    settings = Settings(data_root=tmp_path / "pr-data", snapshot_run_id=RUN, paper_uuid_namespace=NS,
                        corpus=CorpusInputs(parquet=str(pq), fulltext_root=data, metadata_dir=meta_root))
    return settings, ids


def test_public_tools_to_indexes(tmp_path, monkeypatch):
    from paper_retrieval.bm25 import BM25Index, build_chunk_bm25
    from paper_retrieval.cli import build_indexes
    from paper_retrieval.passages import build_passages

    monkeypatch.setattr("paper_retrieval.cli.hook", lambda name: None)  # as distributed: no deployment extension
    settings, ids = _corpus(tmp_path)
    snap = build_snapshot(settings, RUN)
    man = json.loads((snap / "manifest.json").read_text())
    assert man["counts"]["papers"] == 3 and man["counts"]["edges_matched"] == 3
    assert man["counts"]["papers_without_metadata_match"] == 0
    assert man["raw_consistency"] == {"skipped": "no pipeline markers configured", "problems": []}
    papers = pl.read_parquet(snap / "papers.parquet")
    assert papers["url"].to_list() == [f"https://example.org/{o}" for o in ("p1", "p2", "p3")]
    assert papers["fulltext_exists"].all() and papers["doi"].to_list() == ["10.1234/p1", "10.1234/p2", "10.1234/p3"]

    edges = pl.read_parquet(snap / "edges.parquet")
    assert sorted(edges.filter(pl.col("ref_tei_id").is_not_null())["ref_tei_id"].to_list()) == ["b0", "b1"]

    build_passages(settings, RUN, workers=1)
    pman = json.loads((snap / "passages_manifest.json").read_text())
    assert pman["counts"]["papers_by_target_map"] == {"renumbering": 2, "tei_id": 1}
    units = pl.read_parquet(snap / "passages.parquet")
    cited = units.explode("citations").unnest("citations").filter(pl.col("cited_paper_id").is_not_null())
    assert set(zip(cited["paper_id"], cited["cited_paper_id"])) == {(ids["p2"], ids["p1"]), (ids["p3"], ids["p2"]),
                                                                    (ids["p3"], ids["p1"])}

    out = build_indexes(settings, RUN, "full", ["chunks", "passage-text", "fulltext", "bm25-paper", "bm25-chunks", "graph", "intent"])
    assert out["intent"] == "skipped: no citation-intent model"
    from paper_retrieval.graph import CitationGraph

    g = CitationGraph(settings.data_root / "indexes" / "citation-graph" / RUN / "full")
    assert g.a.nnz == 3
    idx = BM25Index(build_chunk_bm25(settings, RUN, "full", "chunks-para"))
    assert idx.doc_ids is not None and len(idx.doc_ids) > 0

    # the engine's passage store: same rows as chunks.parquet, and memory-mapped BM25 gives the same rows and scores
    from paper_retrieval.chunks import chunks_dir
    from paper_retrieval.passage_store import PassageStore

    store = PassageStore(Path(out["passage-text"]))
    ch = pl.read_parquet(chunks_dir(settings, RUN, "para", "full") / "chunks.parquet")
    assert len(store) == ch.height
    assert [store.id(j) for j in range(ch.height)] == ch["chunk_id"].to_list() == store.ids(list(range(ch.height)))
    assert [store.text(j) for j in range(ch.height)] == ch["text"].to_list()
    assert [store.section(j) for j in range(ch.height)] == ch["section"].to_list()
    store.check_ids(idx.path / "doc_ids.parquet", "paper_id")
    assert store.paper_index(sorted(ids.values())).null_count == 0
    mm = BM25Index(idx.path, mmap=True, load_ids=False)
    q = ["graph neural network", "retrieval"]
    assert [[(store.id(j), s) for j, s in r] for r in mm.search_rows(q, k=3)] == idx.search(q, k=3)
