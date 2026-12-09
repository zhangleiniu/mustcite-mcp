"""Query-time retrieval engine (V3): one build (`full` for serving, `eval` for T4) held in memory.

It runs the evaluated configuration (serving.py) for arbitrary queries, with filters, the original-query fusion, and evidence passages. Offline evaluation (retrievers.py) and this engine share
the same channels, fusion, reranker and graph code; differences: passage vectors are searched on the CPU in
bfloat16 (GPU memory holds the encoders and the reranker), and nothing is cached across queries.

Memory (full build): passage vectors ~8.7 GB RAM (int8, quant.py; ~17 GB as bf16); passage ids, sections and texts (passage_store) and the passage
BM25 index are memory-mapped (page cache, not anonymous memory); GPU: Qwen3-Embedding-4B +
0.6B + Qwen3-Reranker-4B (fp16) + paper vectors ~19 GB.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import re
import subprocess
import threading
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .channels import aggregate, rrf
from .config import Settings
from .corpus import build_max_year, index_dir, paper_corpus, paper_text
from .manifest import code_version, utc_now, write_manifest
from .serving import RELATION_GRAPH, SERVING

log = logging.getLogger(__name__)

INSTRUCT = {
    "search": "Given a description of research from a scientific paper, retrieve the papers that it refers to or that are most relevant to it",
    "paper": "Given the title and abstract of a scientific paper, retrieve papers that it builds on, compares with, or cites",
}
RERANK_INSTRUCT = {
    "search": "Given a description of research from a scientific paper, judge whether the document is a paper it refers to or that is highly relevant to it",
    "paper": "Given the title and abstract of a scientific paper (the query), judge whether the document is a paper that the query paper builds on, compares with, or would cite",
}
DEFAULT_ORIGINAL_WEIGHT = 1.0


def fulltext_path(settings: Settings, run_id: str) -> Path:
    return settings.snapshot_dir(run_id) / "fulltext" / "by_paper.parquet"


def build_fulltext(settings: Settings, run_id: str, force: bool = False) -> Path:
    """passages.parquet re-sorted by (paper_id, seq) in small row groups, so get_paper can read one paper's text
    with row-group skipping instead of scanning 15 M rows. Independent of the build."""
    out = fulltext_path(settings, run_id)
    if (out.parent / "manifest.json").exists() and not force:
        return out
    t0 = time.time()
    df = (pl.scan_parquet(settings.snapshot_dir(run_id) / "passages.parquet")
          .select("passage_id", "paper_id", "seq", "kind", "section_type", "section", "subsection", "text")
          .sort("paper_id", "seq").collect())
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out, row_group_size=20_000, statistics=True)
    write_manifest(out.parent, {"name": "fulltext-by-paper", "snapshot": run_id, "created": utc_now(), "code": code_version(),
                                "source": "passages.parquet", "counts": {"units": df.height, "papers": int(df["paper_id"].n_unique())},
                                "wall_seconds": round(time.time() - t0, 1)})
    return out


def norm_author(name: str) -> str:
    """Author name for matching: accents dropped, case folded, punctuation (. , - _ ') turned into spaces, whitespace
    collapsed. "José-Luis Pérez" and "jose luis perez" agree; "J. Pérez" stays a different string (initials do not
    match full names)."""
    import unicodedata

    s = unicodedata.normalize("NFKD", name or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).casefold()
    return " ".join(re.sub(r"[.,\-_'’]", " ", s).split())


@dataclass
class Filters:
    venues: list[str] | None = None
    year_min: int | None = None
    year_max: int | None = None
    exclude_ids: list[str] = field(default_factory=list)
    authors: list[str] | None = None  # a paper matches if any of these names is among its authors (norm_author)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Filters":
        d = d or {}
        v = d.get("venues")
        a = [x for x in (d.get("authors") or []) if isinstance(x, str) and x.strip()]
        return cls([x.lower() for x in v] if v else None, d.get("year_min"), d.get("year_max"), list(d.get("exclude_ids") or []),
                   a or None)

    def active(self) -> bool:
        return bool(self.venues or self.year_min is not None or self.year_max is not None or self.exclude_ids or self.authors)


@dataclass
class QueryResult:
    ranked: list[tuple[str, float]]               # final order
    ranks: dict[str, dict[str, int]]              # paper_id -> channel -> 1-based rank
    timings: dict[str, float]


class GPUUnavailable(RuntimeError):
    """The GPU models could not be loaded (no GPU with enough free memory, or the load failed). Nothing stays allocated;
    the next query tries again."""


# free memory a load needs: the three models + paper vectors hold ~17.9 GB after loading and ~19.3 GB after queries
# (activations; 4090, 2026-11-13), plus headroom
GPU_NEED_MB = int(os.environ.get("PR_SERVER_GPU_NEED_MB", "20000"))


def gpu_free_mb() -> dict[int, int]:
    """Free memory per visible CUDA device, from nvidia-smi (matched by UUID, so CUDA_VISIBLE_DEVICES and device
    ordering do not matter, and no CUDA context is created on devices we do not use)."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=20, check=True).stdout
    by_uuid = {}
    for line in out.strip().splitlines():
        u, free = [x.strip() for x in line.split(",")]
        by_uuid[u.removeprefix("GPU-")] = int(free)
    res = {}
    for i in range(torch.cuda.device_count()):
        u = str(torch.cuda.get_device_properties(i).uuid)
        if u in by_uuid:
            res[i] = by_uuid[u]
    return res


def pick_gpu(need_mb: int = GPU_NEED_MB) -> str:
    """The visible GPU with the most free memory, if it has at least `need_mb`; otherwise GPUUnavailable."""
    if not torch.cuda.is_available():
        raise GPUUnavailable("no CUDA device visible")
    try:
        free = gpu_free_mb()
    except Exception as e:  # noqa: BLE001 - nvidia-smi missing or failed: fall back to the CUDA runtime
        log.warning("nvidia-smi failed (%r); using torch.cuda.mem_get_info", e)
        free = {i: torch.cuda.mem_get_info(i)[0] // 2**20 for i in range(torch.cuda.device_count())}
    if not free:
        raise GPUUnavailable("could not read free GPU memory")
    best = max(free, key=free.get)
    if free[best] < need_mb:
        shown = ", ".join(f"cuda:{i} {mb} MB" for i, mb in sorted(free.items()))
        raise GPUUnavailable(f"GPU busy: the search models need {need_mb} MB of free GPU memory, free now: {shown}. "
                             "Other jobs are using the GPUs; try again later.")
    return f"cuda:{best}"


class Engine:
    def __init__(self, settings: Settings, run_id: str, build: str, device: str = "auto",
                 original_weight: float = DEFAULT_ORIGINAL_WEIGHT, gpu_idle_seconds: float = 0):
        """gpu_idle_seconds > 0: release the GPU (encoders, reranker, paper vectors) after that many idle seconds and
        reload on the next query; the CPU-side indexes stay in memory.

        device "auto": at every (re)load, use the visible GPU with the most free memory (pick_gpu); a fixed device
        such as "cuda:0" is always used as given."""
        t0 = time.time()
        self.settings, self.run_id, self.build = settings, run_id, build
        self.device_spec = device
        self.device = device if device != "auto" else None
        self.enc_paper = self.enc_chunk = self.reranker = self.paper_vecs = None
        self.original_weight = original_weight
        self.lock = threading.RLock()
        self.max_year = build_max_year(build)
        self._load_papers()
        self._load_chunks()
        self._load_dense()
        self._load_bm25()
        self._load_graph()
        self.gpu_loads = 0
        try:
            self._load_gpu()
        except GPUUnavailable as e:
            if gpu_idle_seconds <= 0:
                raise
            # on-demand mode: start without the GPU models; the first query loads them
            log.warning("starting without GPU models: %s", e)
        self.load_seconds = round(time.time() - t0, 1)
        self.gpu_idle_seconds = gpu_idle_seconds
        self._last_used = time.time()
        log.info("engine %s/%s loaded in %.0fs", run_id, build, self.load_seconds)
        if gpu_idle_seconds > 0:
            # the watcher holds only a weak reference: a thread holding `self` would keep a replaced engine (and its
            # tens of GB of CPU indexes) alive after /admin/reload
            threading.Thread(target=_idle_watch, args=(weakref.ref(self),), daemon=True).start()

    # ------------------------------------------------------------------ loading
    def _load_papers(self) -> None:
        corp = paper_corpus(self.settings, self.run_id, self.build)
        meta = pl.read_parquet(self.settings.served(self.settings.snapshot_dir(self.run_id) / "papers.parquet"),
                               columns=["paper_id", "original_id", "url", "openreview_id", "doi", "fulltext_exists"])
        self.papers = corp.join(meta, on="paper_id", how="left").sort("paper_id")
        self.pids = self.papers["paper_id"].to_list()
        self.pidx = {p: i for i, p in enumerate(self.pids)}
        self.n = len(self.pids)
        self.venue_arr = np.array(self.papers["venue"].to_list(), dtype=object)
        self.venues = sorted({v for v in self.venue_arr if v})
        self.year_arr = self.papers["year"].to_numpy()
        self.doc_text = paper_text(self.papers)
        self.rows = self.papers.select("paper_id", "title", "venue", "year", "authors", "url", "openreview_id", "doi").to_dicts()
        self.abstracts = self.papers["abstract"].to_list()
        # lowercase titles/abstracts for exact_search's substring prefilter (Rust, multithreaded; ~260 MB on full)
        self._ta_lower = self.papers.select(pl.col("title").fill_null("").str.to_lowercase().alias("t"),
                                            pl.col("abstract").fill_null("").str.to_lowercase().alias("a"))
        # author index for filters.authors: normalized name -> paper indices; last name -> printed names (suggestions)
        self.author_idx: dict[str, list[int]] = {}
        self.author_names: dict[str, dict[str, int]] = {}
        for i, names in enumerate(self.papers["authors"].to_list()):
            for a in names or []:
                na = norm_author(a)
                if not na:
                    continue
                self.author_idx.setdefault(na, []).append(i)
                last = self.author_names.setdefault(na.split()[-1], {})
                last[a] = last.get(a, 0) + 1
        # external-key lookup for find_related_papers(url=...)
        self.key_to_pid: dict[str, str] = {}
        for r in self.papers.select("paper_id", "url", "openreview_id", "doi").iter_rows():
            for k in r[1:]:
                if k:
                    self.key_to_pid[_norm_key(k)] = r[0]

    def _load_chunks(self) -> None:
        from .passage_store import PassageStore, build_passage_store

        sp = self.settings.served(build_passage_store(self.settings, self.run_id, SERVING["chunking"], self.build))
        _check_build(json.loads((sp / "manifest.json").read_text()), self.build)
        self.passages = PassageStore(sp)  # ids, sections, texts: memory-mapped, row j = passage j everywhere below
        pi = self.passages.paper_index(self.pids)
        assert pi.null_count == 0, "passages of papers missing from the paper table"
        cp = pi.to_numpy().astype(np.int32)
        assert (np.diff(cp) >= 0).all(), "chunks must be grouped by paper in paper_id order"
        self.chunk_paper = cp
        starts = np.searchsorted(cp, np.arange(self.n), side="left")
        ends = np.searchsorted(cp, np.arange(self.n), side="right")
        self.chunk_range = np.stack([starts, ends], 1)
        self.manifests = {"passage_text": str(sp)}

    def _load_dense(self) -> None:
        from .dense import embedding_dir

        pdir = self.settings.served(embedding_dir(self.settings, SERVING["paper_model"], self.run_id, self.build, "papers"))
        pman = json.loads((pdir / "manifest.json").read_text())
        _check_build(pman, self.build)
        ids = pl.read_parquet(pdir / "doc_ids.parquet")["doc_id"].to_list()
        assert ids == self.pids, "paper embeddings are not aligned with the paper table"
        self._paper_vecs_cpu = torch.from_numpy(np.load(pdir / "vectors.npy"))  # moved to the GPU by _load_gpu
        cdir = embedding_dir(self.settings, SERVING["chunk_model"], self.run_id, self.build, f"chunks-{SERVING['chunking']}")
        cman = json.loads((cdir / "manifest.json").read_text())
        _check_build(cman, self.build)
        self.passages.check_ids(cdir / "doc_ids.parquet", "doc_id")  # passage embeddings aligned with the store
        self.manifests |= {"paper_embeddings": str(pdir), "passage_embeddings": str(cdir)}
        if SERVING["passage_vectors"] == "int8":
            from .quant import Int8Vectors, build_int8_vectors

            qdir = self.settings.served(build_int8_vectors(self.settings, SERVING["chunk_model"], self.run_id, self.build,
                                                           f"chunks-{SERVING['chunking']}"))
            _check_build(json.loads((qdir / "manifest.json").read_text()), self.build)
            self.chunk_vecs = Int8Vectors(qdir)
            assert self.chunk_vecs.shape[0] == len(self.passages)
            self.manifests["passage_vectors_int8"] = str(qdir)
            return
        v = np.load(cdir / "vectors.npy", mmap_mode="r")
        self.chunk_vecs = torch.empty((v.shape[0], v.shape[1]), dtype=torch.bfloat16)
        step = 1_000_000
        for i in range(0, v.shape[0], step):
            self.chunk_vecs[i : i + step] = torch.from_numpy(np.ascontiguousarray(v[i : i + step])).to(torch.bfloat16)

    def _load_bm25(self) -> None:
        from .bm25 import BM25Index, build_chunk_bm25

        p = self.settings.served(build_chunk_bm25(self.settings, self.run_id, self.build, f"chunks-{SERVING['chunking']}"))
        # memory-mapped score matrix (page cache, not anonymous memory); rows are mapped to ids by the passage store
        self.bm25_chunks = BM25Index(p, mmap=True, load_ids=False)
        _check_build(self.bm25_chunks.manifest, self.build)
        self.passages.check_ids(p / "doc_ids.parquet", "paper_id")  # bm25 doc_ids.parquet names its column paper_id
        self.manifests["bm25_chunks"] = str(p)

    def _load_graph(self) -> None:
        from .graph import CitationGraph, build_graph

        gp = self.settings.served(build_graph(self.settings, self.run_id, self.build))
        self.graph = CitationGraph(gp)
        _check_build(self.graph.manifest, self.build)
        assert self.graph.ids == self.pids, "graph ids are not aligned with the paper table"
        ip = self.settings.served(index_dir(self.settings, "citation-intent", self.run_id, self.build))
        self.intent_path = ip  # contexts.parquet (citing sentences) is always built; the intent model is optional
        self._contexts = None
        self.manifests["graph"] = str(gp)
        if (ip / "edge_intent.parquet").exists():
            intent = pl.read_parquet(ip / "edge_intent.parquet", columns=["citing_paper_id", "cited_paper_id", "p_baseline"])
            self.graph.set_edge_intent(intent)
            self._w = self.graph.wt.T.tocsr()
            # the model's own threshold, not the manifest's rounded copy (rounding moved edges across it)
            mj = ip / "model.json"  # predict_intent keeps a copy of the model next to its predictions
            self.intent_threshold = float(json.loads(mj.read_text())["threshold"] if mj.exists()
                                          else json.loads((ip / "manifest.json").read_text())["metrics"]["threshold"])
            self.manifests["intent"] = str(ip)
        else:  # no citation-intent model: relation `baseline` ranks as `any`, neighbors carry no P(baseline)
            log.warning("no citation-intent predictions in %s; relation 'baseline' falls back to 'any'", ip)
            self._w = None
            self.intent_threshold = None

    @property
    def has_intent(self) -> bool:
        return self._w is not None

    def graph_config(self, relation: str) -> str:
        """The graph configuration a relation type runs (serving.RELATION_GRAPH); `baseline` needs intent weights."""
        g = RELATION_GRAPH.get(relation, "any")
        return "any" if g == "baseline" and not self.has_intent else g

    def _load_models(self) -> None:
        from .dense import Encoder
        from .rerank import Reranker

        self.enc_paper = Encoder(SERVING["paper_model"], device=self.device)
        self.enc_chunk = Encoder(SERVING["chunk_model"], device=self.device)
        gc.collect()
        self.reranker = Reranker(SERVING["reranker"], device=self.device)

    # ------------------------------------------------------------------ GPU on demand
    def gpu_loaded(self) -> bool:
        return getattr(self, "reranker", None) is not None

    def _drop_gpu(self) -> None:
        self.enc_paper = self.enc_chunk = self.reranker = None
        self.paper_vecs = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_gpu(self) -> None:
        """Load encoders, reranker and paper vectors onto a GPU, all or nothing: a failed load (e.g. out of memory
        because another job took the GPU) frees whatever was already allocated and raises GPUUnavailable."""
        t0 = time.time()
        if self.device_spec == "auto":
            self.device = pick_gpu()
        err = None
        try:
            self._load_models()
            self.paper_vecs = self._paper_vecs_cpu.to(self.device)
        except Exception as e:  # noqa: BLE001
            err = repr(e)  # keep only the text: the exception's traceback would hold the partly loaded tensors
        if err is not None:
            self._drop_gpu()
            raise GPUUnavailable(f"loading the search models on {self.device} failed ({err[:300]}); GPU memory freed. "
                                 "Another job may be using the GPU; try again later.")
        self.gpu_loads += 1
        log.info("GPU models loaded on %s in %.1fs", self.device, time.time() - t0)

    def _gpu(self) -> None:
        """Call under self.lock before any GPU work: reload the models if they were released."""
        self._last_used = time.time()
        if not self.gpu_loaded():
            self._load_gpu()

    def release_gpu(self) -> None:
        with self.lock:
            if not self.gpu_loaded():
                return
            self._drop_gpu()
            log.info("GPU released after %.0fs idle", time.time() - self._last_used)

    def idle_check(self) -> None:
        if self.gpu_loaded() and time.time() - self._last_used > self.gpu_idle_seconds:
            self.release_gpu()

    def info(self) -> dict:
        return {"gpu_loaded": self.gpu_loaded(), "device": self.device if self.gpu_loaded() else None, "gpu_idle_seconds": self.gpu_idle_seconds, "gpu_loads": self.gpu_loads,
                "snapshot": self.run_id, "build": self.build, "max_year": self.max_year, "papers": self.n, "venues": self.venues,
                "passages": len(self.passages), "graph_edges": int(self.graph.a.nnz), "load_seconds": self.load_seconds,
                "configuration": SERVING["spec"], "original_weight": self.original_weight, "indexes": self.manifests}

    # ------------------------------------------------------------------ helpers
    def paper_mask(self, f: Filters) -> np.ndarray | None:
        if not f.active():
            return None
        m = np.ones(self.n, dtype=bool)
        if f.venues:
            m &= np.isin(self.venue_arr, f.venues)
        if f.year_min is not None:
            m &= self.year_arr >= int(f.year_min)
        if f.year_max is not None:
            m &= self.year_arr <= int(f.year_max)
        if f.authors:
            am = np.zeros(self.n, dtype=bool)
            for a in f.authors:
                am[self.author_idx.get(norm_author(a), [])] = True
            m &= am
        for p in f.exclude_ids:
            i = self.pidx.get(p)
            if i is not None:
                m[i] = False
        return m

    def author_check(self, names: list[str]) -> dict[str, dict]:
        """Per requested name: papers in this build, and (when none) printed names sharing its last name, most papers
        first, as suggestions."""
        out = {}
        for a in names:
            na = norm_author(a)
            n = len(self.author_idx.get(na, []))
            sugg = []
            if n == 0 and na:
                cands = self.author_names.get(na.split()[-1], {})
                sugg = [f"{k} ({v} papers)" for k, v in sorted(cands.items(), key=lambda kv: -kv[1])[:5]]
            out[a] = {"papers": n, "suggestions": sugg}
        return out

    def resolve(self, ref: str) -> str | None:
        if ref in self.pidx:
            return ref
        return self.key_to_pid.get(_norm_key(ref))

    def encode(self, texts: list[str], kind: str, which: str) -> np.ndarray:
        self._gpu()
        enc = self.enc_paper if which == "paper" else self.enc_chunk
        return enc.encode_queries(texts, INSTRUCT[kind])

    # ------------------------------------------------------------------ channels
    def _dense_papers(self, q: np.ndarray, mask: np.ndarray | None, depth: int) -> list[list[tuple[str, float]]]:
        self._gpu()
        qt = torch.from_numpy(q).to(self.device, dtype=torch.float16)
        s = (qt @ self.paper_vecs.T).float()
        if mask is not None:
            s[:, torch.from_numpy(~mask).to(self.device)] = -1e4
        ts, ti = torch.topk(s, min(depth, self.n), dim=1)
        out = []
        for row_i, row_s in zip(ti.cpu().numpy(), ts.cpu().numpy()):
            out.append([(self.pids[i], float(x)) for i, x in zip(row_i, row_s) if x > -1e3])
        return out

    def _chunk_scores(self, q: np.ndarray, mask: np.ndarray | None) -> torch.Tensor:
        if isinstance(self.chunk_vecs, torch.Tensor):  # bf16
            s = (self.chunk_vecs @ torch.from_numpy(q.astype(np.float32)).to(torch.bfloat16).T).float().T  # (nq, nchunks)
        else:  # int8
            s = self.chunk_vecs.scores(q)
        if mask is not None:
            s[:, torch.from_numpy(~mask[self.chunk_paper])] = -1e4
        return s

    def _dense_chunk_rows(self, q: np.ndarray, mask: np.ndarray | None, depth: int) -> list[list[tuple[int, float]]]:
        s = self._chunk_scores(q, mask)
        ts, ti = torch.topk(s, min(depth, s.shape[1]), dim=1)
        return [[(int(i), float(x)) for i, x in zip(ri, rs) if x > -1e3] for ri, rs in zip(ti.numpy(), ts.numpy())]

    def _bm25_chunk_rows(self, queries: list[str], mask: np.ndarray | None, depth: int) -> list[list[tuple[int, float]]]:
        if mask is None:
            return self.bm25_chunks.search_rows(queries, k=depth)
        wm = mask[self.chunk_paper].astype(np.float32)
        return self.bm25_chunks.search_rows(queries, k=min(depth, int(wm.sum()) or 1), weight_mask=wm)

    def _with_ids(self, runs: list[list[tuple[int, float]]]) -> list[list[tuple[str, float]]]:
        """Passage rows -> passage ids (one Arrow take per query)."""
        return [list(zip(self.passages.ids([j for j, _ in r]), [s for _, s in r])) for r in runs]

    def _dense_chunks(self, q: np.ndarray, mask: np.ndarray | None, depth: int) -> list[list[tuple[str, float]]]:
        return self._with_ids(self._dense_chunk_rows(q, mask, depth))

    def _bm25_chunks(self, queries: list[str], mask: np.ndarray | None, depth: int) -> list[list[tuple[str, float]]]:
        return self._with_ids(self._bm25_chunk_rows(queries, mask, depth))

    def text_fusion(self, queries: list[str], kind: str, mask: np.ndarray | None) -> tuple[list, dict]:
        """F before reranking: RRF(dense papers x2, BM25 passages sum3, dense passages max) per query."""
        t = {}
        t0 = time.time()
        qp = self.encode(queries, kind, "paper")
        qc = self.encode(queries, kind, "chunk")
        t["encode"] = time.time() - t0
        t0 = time.time()
        dp = self._dense_papers(qp, mask, SERVING["channel_depth"])
        t["dense_papers"] = time.time() - t0
        t0 = time.time()
        dc = aggregate(self._dense_chunks(qc, mask, SERVING["chunk_depth"]), "max", SERVING["channel_depth"])
        t["dense_passages"] = time.time() - t0
        t0 = time.time()
        bc = aggregate(self._bm25_chunks(queries, mask, SERVING["chunk_depth"]), "sum3", SERVING["channel_depth"])
        t["bm25_passages"] = time.time() - t0
        fused = rrf([dp, bc, dc], [2.0, 1.0, 1.0], k=SERVING["rrf_k"], depth=SERVING["channel_depth"])
        channels = {"dense": dp, "bm25": bc, "passages": dc}
        return fused, {"channels": channels, "timings": t, "qc": qc}

    def rerank(self, queries: list[str], kind: str, runs: list) -> list:
        self._gpu()
        n = SERVING["rerank_top"]
        pairs, where = [], []
        for qi, r in enumerate(runs):
            for d, _ in r[:n]:
                pairs.append((queries[qi], self.doc_text[self.pidx[d]]))
                where.append((qi, d))
        scores = self.reranker.score(pairs, RERANK_INSTRUCT[kind]) if pairs else []
        per: list[list[tuple[str, float]]] = [[] for _ in runs]
        for (qi, d), s in zip(where, scores):
            per[qi].append((d, float(s)))
        out = []
        for qi, r in enumerate(runs):
            top = sorted(per[qi], key=lambda x: -x[1])
            out.append(top + [(d, -1.0 - i) for i, (d, _) in enumerate(r[n:])])
        return out

    def graph_channels(self, f_runs: list, relation: str, mask: np.ndarray | None, extra_seeds: list | None = None) -> list[list]:
        from .graph import seeds_from_run

        depth = SERVING["channel_depth"] if mask is None else 5000
        out = []
        for method, k, opts in SERVING["graph"][self.graph_config(relation)]:
            seeds = seeds_from_run(f_runs, k)
            if extra_seeds:
                seeds = [s + e for s, e in zip(seeds, extra_seeds)]
            res = self.graph.run(method, seeds, depth=depth, alpha=opts.get("alpha", 0.5))
            if mask is not None:
                res = [[(d, s) for d, s in r if mask[self.pidx[d]]][: SERVING["channel_depth"]] for r in res]
            out.append(res)
        return out

    # ------------------------------------------------------------------ the full pipeline
    def search(self, query: str, original_query: str | None = None, kind: str = "search", relation: str = "any",
               filters: Filters | None = None, depth: int = 100, exclude_self: str | None = None,
               original_weight: float | None = None, use_graph: bool = True) -> QueryResult:
        """F -> graph -> pin:1, for `query` and (when different) `original_query`, fused by RRF."""
        filters = filters or Filters()
        if exclude_self:
            filters.exclude_ids = list(filters.exclude_ids) + [exclude_self]
        queries = [query]
        if original_query and original_query.strip() and original_query.strip() != query.strip():
            queries.append(original_query.strip())
        w_orig = self.original_weight if original_weight is None else original_weight
        with self.lock:
            mask = self.paper_mask(filters)
            t0 = time.time()
            base, info = self.text_fusion(queries, kind, mask)
            t1 = time.time()
            f_runs = self.rerank(queries, kind, base)
            t2 = time.time()
            g = self.graph_channels(f_runs, relation, mask) if use_graph else []
            t3 = time.time()
        finals = []
        for qi in range(len(queries)):
            if not g:
                finals.append(f_runs[qi])
                continue
            fused = rrf([[f_runs[qi]]] + [[gr[qi]] for gr in g], None, k=SERVING["rrf_k"], depth=SERVING["channel_depth"])[0]
            top = f_runs[qi][: SERVING["pin"]]
            seen = {d for d, _ in top}
            finals.append([(d, 1e6 - i) for i, (d, _) in enumerate(top)] + [(d, s) for d, s in fused if d not in seen])
        if len(queries) == 2:
            final = rrf([[finals[0]], [finals[1]]], [1.0, w_orig], k=SERVING["rrf_k"], depth=SERVING["channel_depth"])[0]
        else:
            final = finals[0]
        final = final[:depth]
        ranks: dict[str, dict[str, int]] = {}

        def note(name: str, run: list) -> None:
            for r, (d, _) in enumerate(run):
                ranks.setdefault(d, {}).setdefault(name, r + 1)

        note("rerank", f_runs[0][: SERVING["rerank_top"]])
        for name, runs in info["channels"].items():
            note(name, runs[0])
        for gr in g:
            note("graph", gr[0])
        if len(queries) == 2:
            note("original", finals[1])
        timings = {k: round(v, 3) for k, v in info["timings"].items()} | {
            "text_total": round(t1 - t0, 3), "rerank": round(t2 - t1, 3), "graph": round(t3 - t2, 3)}
        self._last_qc = info["qc"]
        return QueryResult(final, {d: ranks.get(d, {}) for d, _ in final}, timings)

    # ------------------------------------------------------------------ passages
    def best_passages(self, query: str, paper_ids: list[str], per_paper: int = 1, kind: str = "search",
                      qvec: np.ndarray | None = None) -> dict[str, list[dict]]:
        """Each paper's passages closest to the query (Qwen3-Embedding-0.6B), for evidence."""
        if qvec is None:
            with self.lock:
                qvec = self.encode([query], kind, "chunk")
        q = torch.from_numpy(qvec[0].astype(np.float32)).to(torch.bfloat16)
        out = {}
        for p in paper_ids:
            i = self.pidx.get(p)
            if i is None:
                continue
            a, b = self.chunk_range[i]
            if b <= a:
                out[p] = [{"paper_id": p, "section": "Abstract", "passage_id": None, "text": self.abstracts[i][:1200], "score": None}]
                continue
            if isinstance(self.chunk_vecs, torch.Tensor):
                s = (self.chunk_vecs[a:b] @ q).float().numpy()
            else:
                s = self.chunk_vecs.scores(qvec[:1], slice(a, b))[0].numpy()
            top = np.argsort(-s)[:per_paper]
            ps = self.passages
            out[p] = [{"paper_id": p, "section": ps.section(a + j) or None, "passage_id": ps.id(a + j),
                       "text": ps.text(a + j), "score": round(float(s[j]), 4)} for j in top]
        return out

    def search_passages(self, query: str, paper_ids: list[str] | None = None, k: int = 20) -> list[dict]:
        """Passage-level RRF of dense (0.6B) and BM25 over passages, optionally restricted to papers."""
        mask = None
        if paper_ids:
            mask = np.zeros(self.n, dtype=bool)
            for p in paper_ids:
                i = self.pidx.get(p)
                if i is not None:
                    mask[i] = True
            if not mask.any():
                return []
        with self.lock:
            qc = self.encode([query], "search", "chunk")
            dc_rows = self._dense_chunk_rows(qc, mask, 500)
            bc_rows = self._bm25_chunk_rows([query], mask, 500)
        dc, bc = self._with_ids(dc_rows), self._with_ids(bc_rows)
        fused = rrf([dc, bc], [1.0, 1.0], k=SERVING["rrf_k"], depth=k)[0]
        dr = {c: r + 1 for r, (c, _) in enumerate(dc[0])}
        br = {c: r + 1 for r, (c, _) in enumerate(bc[0])}
        row = {c: j for run, rows in ((dc[0], dc_rows[0]), (bc[0], bc_rows[0])) for (c, _), (j, _) in zip(run, rows)}
        out = []
        for c, s in fused:
            j = row[c]
            out.append({"paper_id": self.pids[self.chunk_paper[j]], "passage_id": c, "section": self.passages.section(j) or None,
                        "text": self.passages.text(j), "score": round(s, 5), "ranks": {"dense": dr.get(c), "bm25": br.get(c)}})
        return out

    def exact_search(self, term: str, paper_ids: list[str] | None = None, k: int = 50) -> tuple[list[dict], dict]:
        """Case-insensitive literal match in titles, abstracts and passages. Without paper_ids, passage candidates
        come from BM25 (top 20,000) and are then checked literally; titles/abstracts are scanned in full."""
        pat = re.compile(r"(?<![\w])" + re.escape(term.strip()) + r"(?![\w])", re.I)
        hits: list[dict] = []
        if paper_ids:
            cand = []
            for p in paper_ids:
                i = self.pidx.get(p)
                if i is not None:
                    a, b = self.chunk_range[i]
                    cand.extend(range(a, b))
            scanned = "all passages of the given papers"
            pids_scan = [p for p in paper_ids if p in self.pidx]
        else:
            with self.lock:
                cand = [j for j, _ in self.bm25_chunks.search_rows([term], k=20_000)[0]]
            scanned = f"top {len(cand)} BM25 passages"
            # a regex match implies a case-insensitive substring match, so only papers passing this filter can match
            q = term.strip().lower()
            pids_scan = [self.pids[i] for i in self._ta_lower.with_row_index().filter(
                pl.col("t").str.contains(q, literal=True) | pl.col("a").str.contains(q, literal=True))["index"].to_list()]
        for p in pids_scan:
            i = self.pidx[p]
            for field_name, txt in (("title", self.rows[i]["title"]), ("abstract", self.abstracts[i])):
                m = pat.search(txt or "")
                if m:
                    hits.append({"paper_id": p, "where": field_name, "passage_id": None, "section": None,
                                 "text": _window(txt, m.start(), m.end())})
        for j in cand:
            txt = self.passages.text(j)
            m = pat.search(txt)
            if m:
                hits.append({"paper_id": self.pids[self.chunk_paper[j]], "where": "passage", "passage_id": self.passages.id(j),
                             "section": self.passages.section(j) or None, "text": _window(txt, m.start(), m.end())})
        n_papers = len({h["paper_id"] for h in hits})
        # papers with a title / abstract match first, then by number of matching passages
        score: dict[str, float] = {}
        for h in hits:
            score[h["paper_id"]] = score.get(h["paper_id"], 0) + (10 if h["where"] == "title" else 3 if h["where"] == "abstract" else 1)
        hits.sort(key=lambda h: (-score[h["paper_id"]], h["paper_id"], h["where"] != "title"))
        return hits[:k], {"matching_papers": n_papers, "matches": len(hits), "scanned": scanned}

    # ------------------------------------------------------------------ papers and graph
    def record(self, pid: str) -> dict:
        r = dict(self.rows[self.pidx[pid]])
        authors = r.get("authors") or []
        r["authors"] = authors[:8] + (["et al."] if len(authors) > 8 else [])
        return r

    def fulltext(self, pid: str) -> pl.DataFrame:
        return (pl.scan_parquet(self.settings.served(fulltext_path(self.settings, self.run_id)))
                .filter(pl.col("paper_id") == pid).collect())

    def contexts(self) -> pl.DataFrame:
        if self._contexts is None:
            c = pl.read_parquet(self.intent_path / "contexts.parquet", columns=["citing_paper_id", "cited_paper_id", "n_mentions", "contexts"])
            self._contexts = c.with_columns(pl.col("contexts").str.split(" ||| ").list.first().str.slice(0, 600).alias("contexts"))
        return self._contexts

    def neighbors(self, pid: str, direction: str) -> list[tuple[str, float | None]]:
        """(neighbor, P(baseline) of the edge). refs: papers `pid` cites; cited_by: papers citing `pid`."""
        i = self.pidx[pid]
        if direction == "refs":
            js = self.graph.a.indices[self.graph.a.indptr[i] : self.graph.a.indptr[i + 1]]
            w = self._w  # W[i, j] = P(baseline) of i citing j
        else:
            js = self.graph.at.indices[self.graph.at.indptr[i] : self.graph.at.indptr[i + 1]]
            w = self.graph.wt if self.has_intent else None  # W^T[i, j] = P(baseline) of j citing i
        if w is None:
            return [(self.pids[j], None) for j in js]
        row = w.getrow(i)
        p = dict(zip(row.indices.tolist(), row.data.tolist()))
        return [(self.pids[j], p.get(int(j))) for j in js]


def _idle_watch(ref: "weakref.ReferenceType[Engine]", period: float = 30) -> None:
    """Release the engine's GPU models when idle; ends when the engine has been garbage-collected."""
    while True:
        time.sleep(period)
        eng = ref()
        if eng is None:
            return
        eng.idle_check()
        del eng


def _check_build(manifest: dict, build: str) -> None:
    if manifest.get("build") != build:
        raise RuntimeError(f"index {manifest.get('name')} is a {manifest.get('build')!r} build, expected {build!r}")


def _norm_key(k: str) -> str:
    k = k.strip().lower()
    k = re.sub(r"^https?://(dx\.)?doi\.org/", "", k)
    k = re.sub(r"^https?://", "", k).rstrip("/")
    k = k.replace("www.", "")
    m = re.search(r"openreview\.net/(?:forum|pdf)\?id=([\w\-]+)", k)
    if m:
        return m.group(1).lower()
    return k


def _window(text: str, a: int, b: int, width: int = 220) -> str:
    s, e = max(0, a - width), min(len(text), b + width)
    return ("…" if s > 0 else "") + text[s:e] + ("…" if e < len(text) else "")
