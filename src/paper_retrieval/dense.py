"""Dense encoders, embedding storage, and exact (brute-force, GPU) search.

Storage: embeddings/<model_key>/<run_id>/<build>/<unit>/{vectors.npy (float16, L2-normalized),
doc_ids.parquet, manifest.json}. `unit` is `papers` or a passage-chunking name.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from .config import Settings
from .manifest import code_version, utc_now, write_manifest

log = logging.getLogger(__name__)

# Query instructions (Qwen3-Embedding format). One per tool kind, not per test set.
INSTRUCT_SEARCH = "Given a description of research from a scientific paper, retrieve the papers that it refers to or that are most relevant to it"
INSTRUCT_PAPER = "Given the title and abstract of a scientific paper, retrieve papers that it builds on, compares with, or cites"

MODELS: dict[str, dict[str, Any]] = {
    "qwen3-emb-0.6b": {"hf": "Qwen/Qwen3-Embedding-0.6B", "kind": "qwen3", "batch": 128, "training_cutoff": "unknown (released 2025-06)"},
    "qwen3-emb-4b": {"hf": "Qwen/Qwen3-Embedding-4B", "kind": "qwen3", "batch": 16, "training_cutoff": "unknown (released 2025-06)"},
    "specter2": {"hf": "allenai/specter2_base", "adapter_doc": "allenai/specter2", "adapter_query": "allenai/specter2_adhoc_query",
                 "kind": "specter2", "batch": 128, "training_cutoff": "SciRepEval data, ≤ 2022"},
}


class Encoder:
    def __init__(self, model_key: str, device: str = "cuda", max_length: int = 512):
        self.key = model_key
        self.cfg = MODELS[model_key]
        self.device = device
        self.max_length = max_length
        kind = self.cfg["kind"]
        if kind == "qwen3":
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(
                self.cfg["hf"], device=device,
                model_kwargs={"dtype": torch.float16, "attn_implementation": "sdpa"},
                processor_kwargs={"padding_side": "left"},
            )
            self.model.max_seq_length = max_length
        elif kind == "specter2":
            from adapters import AutoAdapterModel
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(self.cfg["hf"])
            self.model = AutoAdapterModel.from_pretrained(self.cfg["hf"])
            self.doc_adapter = self.model.load_adapter(self.cfg["adapter_doc"], source="hf", set_active=False)
            self.query_adapter = self.model.load_adapter(self.cfg["adapter_query"], source="hf", set_active=False)
            self.model.to(device).half().eval()
        else:
            raise ValueError(kind)

    @torch.no_grad()
    def _specter(self, texts: list[str], adapter: str, batch: int) -> np.ndarray:
        self.model.set_active_adapters(adapter)
        order = np.argsort([-len(t) for t in texts])
        out = np.zeros((len(texts), 768), dtype=np.float16)
        for i in range(0, len(texts), batch):
            idx = order[i : i + batch]
            enc = self.tok([texts[j] for j in idx], padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").to(self.device)
            v = self.model(**enc).last_hidden_state[:, 0, :].float()
            v = torch.nn.functional.normalize(v, dim=-1)
            out[idx] = v.cpu().numpy().astype(np.float16)
        return out

    def encode_docs(self, texts: list[str], batch: int | None = None, show_progress: bool = False) -> np.ndarray:
        batch = batch or self.cfg["batch"]
        if self.cfg["kind"] == "specter2":
            return self._specter(texts, self.doc_adapter, batch)
        v = self.model.encode(texts, batch_size=batch, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=show_progress)
        return v.astype(np.float16)

    def encode_queries(self, texts: list[str], instruct: str = INSTRUCT_SEARCH, batch: int | None = None) -> np.ndarray:
        batch = batch or self.cfg["batch"]
        if self.cfg["kind"] == "specter2":
            # short queries use the ad-hoc query adapter; paper-like queries (title + abstract) the doc adapter
            adapter = self.doc_adapter if instruct == INSTRUCT_PAPER else self.query_adapter
            return self._specter(texts, adapter, batch)
        v = self.model.encode(texts, batch_size=batch, prompt=f"Instruct: {instruct}\nQuery:", normalize_embeddings=True, convert_to_numpy=True)
        return v.astype(np.float16)


def embedding_dir(settings: Settings, model_key: str, run_id: str, build: str, unit: str) -> Path:
    return settings.data_root / "embeddings" / model_key / run_id / build / unit


def embed_texts_resumable(
    encoder: Encoder, ids: list[str], texts: list[str], out: Path, shard_size: int = 200_000, params: dict | None = None,
    worker: int = 0, n_workers: int = 1,
) -> Path | None:
    """Encode in shards (resumable; shard i is done by worker i % n_workers), then concatenate into vectors.npy.

    Returns None when other workers' shards are still missing (that worker will concatenate).
    """
    out.mkdir(parents=True, exist_ok=True)
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    t0 = time.time()
    n = len(texts)
    n_shards = (n + shard_size - 1) // shard_size
    for si in range(n_shards):
        f = shards / f"{si:05d}.npy"
        if si % n_workers != worker or f.exists():
            continue
        ts = time.time()
        start = si * shard_size
        v = encoder.encode_docs(texts[start : start + shard_size])
        tmp = shards / f"{si:05d}.tmp.npy"
        np.save(tmp, v)
        os.replace(tmp, f)
        log.info("%s shard %d/%d (%d docs) %.0f docs/s", encoder.key, si + 1, n_shards, len(v), len(v) / (time.time() - ts))
    if not all((shards / f"{i:05d}.npy").exists() for i in range(n_shards)):
        log.info("worker %d done; waiting for other workers' shards", worker)
        return None
    try:
        fd = os.open(out / "concat.lock", os.O_CREAT | os.O_EXCL)
        os.close(fd)
    except FileExistsError:
        return None
    vecs = np.concatenate([np.load(shards / f"{i:05d}.npy") for i in range(n_shards)])
    assert vecs.shape[0] == n
    np.save(out / "vectors.npy", vecs)
    pl.DataFrame({"doc_id": ids}).write_parquet(out / "doc_ids.parquet")
    for f in shards.glob("*.npy"):
        f.unlink()
    shards.rmdir()
    write_manifest(out, (params or {}) | {"model": encoder.key, "hf": encoder.cfg["hf"], "created": utc_now(), "code": code_version(),
                                          "counts": {"documents": n, "dim": int(vecs.shape[1])}, "n_workers": n_workers,
                                          "max_length": encoder.max_length, "wall_seconds_last_session": round(time.time() - t0, 1)})
    (out / "concat.lock").unlink()
    return out


def reuse_source(settings: Settings, model_key: str, run_id: str, build: str, unit: str) -> tuple[str, str] | None:
    """Where a `full` build can take unchanged vectors from: the same snapshot's `eval` build, else the newest
    other snapshot's `full` build. Returns (run_id, build) or None."""
    if build != "full":
        return None
    if (embedding_dir(settings, model_key, run_id, "eval", unit) / "manifest.json").exists():
        return run_id, "eval"
    root = settings.data_root / "embeddings" / model_key
    others = sorted(d.name for d in root.iterdir() if d.name != run_id and (d / "full" / unit / "manifest.json").exists()) if root.exists() else []
    return (others[-1], "full") if others else None


def embed_with_reuse(model_key: str, ids: list[str], texts: list[str], out: Path, reuse: Path | None,
                     reuse_texts: dict[str, str] | None, params: dict, shard_size: int = 200_000,
                     worker: int = 0, n_workers: int = 1) -> Path | None:
    """Like embed_texts_resumable, but documents whose id and exact text appear in another build's embeddings
    (`reuse`, with that build's texts `reuse_texts`) take their vectors from there; only the rest are encoded.
    Used for the `full` build, whose papers <= 2024 have the same documents as the `eval` build."""
    if reuse is None or not (reuse / "manifest.json").exists() or reuse_texts is None:
        return embed_texts_resumable(Encoder(model_key, max_length=params.get("max_length", 512)), ids, texts, out,
                                     shard_size=shard_size, params=params, worker=worker, n_workers=n_workers)
    old_ids = pl.read_parquet(reuse / "doc_ids.parquet")["doc_id"].to_list()
    old_pos = {d: i for i, d in enumerate(old_ids)}
    src = np.full(len(ids), -1, dtype=np.int64)
    for i, (d, t) in enumerate(zip(ids, texts)):
        j = old_pos.get(d)
        if j is not None and reuse_texts.get(d) == t:
            src[i] = j
    new_idx = np.flatnonzero(src < 0)
    log.info("%s: reusing %d of %d vectors from %s; encoding %d", model_key, len(ids) - len(new_idx), len(ids), reuse, len(new_idx))
    part = out / "new"
    if len(new_idx) and not (part / "manifest.json").exists():
        enc = Encoder(model_key, max_length=params.get("max_length", 512))
        r = embed_texts_resumable(enc, [ids[i] for i in new_idx], [texts[i] for i in new_idx], part, shard_size=shard_size,
                                  params={"name": "new documents only"}, worker=worker, n_workers=n_workers)
        if r is None:
            return None
    t0 = time.time()
    old = np.load(reuse / "vectors.npy", mmap_mode="r")
    vecs = np.empty((len(ids), old.shape[1]), dtype=np.float16)
    have = src >= 0
    # Copy reused rows in blocks: old[src[have]] at once materialises a temporary as large as the whole reused
    # set (~16 GB for 7.7M chunk vectors) on top of `vecs`, which OOM-killed a rebuild next to the live server.
    block = 500_000
    for b in range(0, len(ids), block):
        sl = slice(b, b + block)
        h = have[sl]
        if h.any():
            vecs[sl][h] = old[src[sl][h]]
    if len(new_idx):  # every vector reused: nothing was encoded, there is no `new` part
        vecs[new_idx] = np.load(part / "vectors.npy")
    out.mkdir(parents=True, exist_ok=True)  # otherwise only made by encoding the `new` part
    np.save(out / "vectors.npy", vecs)
    pl.DataFrame({"doc_id": ids}).write_parquet(out / "doc_ids.parquet")
    write_manifest(out, params | {"model": model_key, "hf": MODELS[model_key]["hf"], "created": utc_now(), "code": code_version(),
                                  "counts": {"documents": len(ids), "dim": int(vecs.shape[1]), "reused": int(have.sum()),
                                             "encoded": len(new_idx)},
                                  "reused_from": str(reuse), "reuse_rule": "same doc id and identical text",
                                  "wall_seconds_assemble": round(time.time() - t0, 1)})
    if part.exists():
        shutil.rmtree(part)
    return out


class DenseIndex:
    """Exact inner-product search over float16 vectors held on the GPU (in blocks if needed)."""

    def __init__(self, path: Path, device: str = "cuda", block: int = 4_000_000):
        self.path = path
        self.manifest = json.loads((path / "manifest.json").read_text())
        vecs = np.load(path / "vectors.npy", mmap_mode="r")
        self.doc_ids = np.array(pl.read_parquet(path / "doc_ids.parquet")["doc_id"].to_list(), dtype=object)
        self.device = device
        self.blocks = [torch.from_numpy(np.ascontiguousarray(vecs[i : i + block])).to(device) for i in range(0, len(vecs), block)]
        self.offsets = np.cumsum([0] + [b.shape[0] for b in self.blocks])

    def search_vectors(self, q: np.ndarray, k: int = 100, qbatch: int = 128) -> tuple[np.ndarray, np.ndarray]:
        """Returns (indices [nq, k], scores [nq, k])."""
        all_i, all_s = [], []
        for i in range(0, len(q), qbatch):
            qt = torch.from_numpy(q[i : i + qbatch]).to(self.device, dtype=torch.float16)
            best_s, best_i = None, None
            for off, b in zip(self.offsets, self.blocks):
                s = qt @ b.T
                kk = min(k, s.shape[1])
                ts, ti = torch.topk(s.float(), kk, dim=1)
                ti = ti + int(off)
                if best_s is None:
                    best_s, best_i = ts, ti
                else:
                    cs, ci = torch.cat([best_s, ts], 1), torch.cat([best_i, ti], 1)
                    best_s, idx = torch.topk(cs, min(k, cs.shape[1]), dim=1)
                    best_i = torch.gather(ci, 1, idx)
            all_i.append(best_i.cpu().numpy())
            all_s.append(best_s.cpu().numpy())
        return np.concatenate(all_i), np.concatenate(all_s)

    def search(self, q: np.ndarray, k: int = 100) -> list[list[tuple[str, float]]]:
        idx, sc = self.search_vectors(q, k)
        return [[(self.doc_ids[j], float(s)) for j, s in zip(ri, rs)] for ri, rs in zip(idx, sc)]


def embed_papers(settings: Settings, run_id: str, build: str, model_key: str, force: bool = False) -> Path:
    from .corpus import paper_corpus, paper_text

    out = embedding_dir(settings, model_key, run_id, build, "papers")
    if (out / "manifest.json").exists() and not force:
        return out
    corpus = paper_corpus(settings, run_id, build)
    params = {"name": f"{model_key}-papers", "build": build, "snapshot": run_id, "unit": "papers", "document": "title + abstract"}
    src = reuse_source(settings, model_key, run_id, build, "papers")
    if src and MODELS[model_key]["kind"] == "qwen3":
        ec = paper_corpus(settings, src[0], src[1])
        return embed_with_reuse(model_key, corpus["paper_id"].to_list(), paper_text(corpus), out,
                                embedding_dir(settings, model_key, src[0], src[1], "papers"),
                                dict(zip(ec["paper_id"].to_list(), paper_text(ec))), params)
    enc = Encoder(model_key)
    texts = paper_text(corpus) if MODELS[model_key]["kind"] != "specter2" else [
        t + enc.tok.sep_token + a for t, a in zip(corpus["title"].to_list(), corpus["abstract"].to_list())
    ]
    return embed_texts_resumable(enc, corpus["paper_id"].to_list(), texts, out,
                                 params={"name": f"{model_key}-papers", "build": build, "snapshot": run_id, "unit": "papers",
                                         "document": "title + abstract"})
