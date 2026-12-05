"""Copies of the served build's files on a fast disk (docs/scaling.md §6 step 4).

`PR_DATA_ROOT` may sit on a hard disk. The server reads some files on every query (passage text, passage BM25, full
text: memory-mapped, so pages the page cache has dropped come back from disk with a seek each) and reads the rest once
at start or reload. `serving-copy` copies both groups to `PR_SERVING_ROOT`, under the same relative paths;
`Settings.served` makes the engine read a copy when it exists. The originals stay where they are, so builds,
evaluation and other readers of `PR_DATA_ROOT` do not change.

Each item is copied to `<name>.tmp` and renamed into place, so a copy that exists is complete. Copies of older runs
are removed by `prune`. Not copied: full-precision passage vectors (the engine scans the int8 copy), build
intermediates, `eval` builds.
"""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

from .config import Settings
from .manifest import code_version, utc_now, write_manifest

log = logging.getLogger("serving-copy")


def serving_items(settings: Settings, run_id: str, build: str) -> dict[str, list[Path]]:
    """Files and directories under data_root the engine reads for (run_id, build), by when it reads them."""
    from .corpus import index_dir
    from .dense import embedding_dir
    from .engine import fulltext_path
    from .passage_store import store_dir
    from .quant import int8_dir
    from .serving import SERVING

    chunking, unit = SERVING["chunking"], f"chunks-{SERVING['chunking']}"
    snap = settings.snapshot_dir(run_id)
    per_query = [store_dir(settings, run_id, chunking, build), index_dir(settings, f"bm25-{unit}", run_id, build),
                 fulltext_path(settings, run_id).parent]
    at_load = [snap / "papers.parquet", snap / "passages.parquet",
               embedding_dir(settings, SERVING["paper_model"], run_id, build, "papers"),
               index_dir(settings, "citation-graph", run_id, build), index_dir(settings, "citation-intent", run_id, build)]
    if SERVING["passage_vectors"] == "int8":
        at_load.append(int8_dir(settings, SERVING["chunk_model"], run_id, build, unit))
    return {"per_query": per_query, "at_load": at_load}


def _size(p: Path) -> int:
    return p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def manifest_dir(settings: Settings, run_id: str, build: str) -> Path:
    return settings.serving_root / "_manifests" / run_id / build


def copy_serving(settings: Settings, run_id: str, build: str = "full", force: bool = False) -> Path:
    """Copy `serving_items` to serving_root; existing copies are kept unless `force`. Returns the manifest directory."""
    if settings.serving_root is None:
        raise SystemExit("PR_SERVING_ROOT is not set")
    items = serving_items(settings, run_id, build)
    missing = [str(p) for ps in items.values() for p in ps if not p.exists()]
    if missing:
        raise SystemExit(f"build {run_id}/{build} is incomplete, missing: {missing}")
    need = sum(_size(p) for ps in items.values() for p in ps)
    settings.serving_root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(settings.serving_root).free
    if need > free - 50e9:
        raise SystemExit(f"{settings.serving_root}: {need / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free (keeping 50 GB)")
    t0, copied = time.time(), {}
    for group, ps in items.items():
        for src in ps:
            rel = src.relative_to(settings.data_root)
            dst = settings.serving_root / rel
            if dst.exists() and not force:
                log.info("%s exists, kept", rel)
                continue
            tmp = dst.with_name(dst.name + ".tmp")
            if tmp.is_dir():
                shutil.rmtree(tmp)
            tmp.unlink(missing_ok=True)
            tmp.parent.mkdir(parents=True, exist_ok=True)
            log.info("copy %s (%.1f GB, %s)", rel, _size(src) / 1e9, group)
            if src.is_dir():
                shutil.copytree(src, tmp)
            else:
                shutil.copy2(src, tmp)
            if dst.is_dir():
                shutil.rmtree(dst)
            tmp.replace(dst)
            copied[str(rel)] = _size(dst)
    out = manifest_dir(settings, run_id, build)
    out.mkdir(parents=True, exist_ok=True)
    write_manifest(out, {"kind": "serving-copy", "date": utc_now(), "run_id": run_id, "build": build,
                         "code": code_version(), "source_root": "PR_DATA_ROOT",
                         "items": {g: [str(p.relative_to(settings.data_root)) for p in ps] for g, ps in items.items()},
                         "copied_this_session": copied, "total_gb": round(need / 1e9, 1),
                         "wall_seconds": round(time.time() - t0, 1)})
    log.info("serving copy of %s/%s: %.1f GB in %s (%.0f s)", run_id, build, need / 1e9, settings.serving_root, time.time() - t0)
    return out


def stale_copies(settings: Settings, keep_run_id: str) -> list[Path]:
    """Copies of runs older than keep_run_id (for prune)."""
    root = settings.serving_root
    if root is None or not root.is_dir():
        return []
    out = [d for kind in ("embeddings", "indexes") for d in root.glob(f"{kind}/*/*") if d.is_dir() and d.name < keep_run_id]
    out += [d for d in root.glob("snapshots/*") if d.is_dir() and d.name < keep_run_id]
    out += [d for d in root.glob("_manifests/*") if d.is_dir() and d.name < keep_run_id]
    return sorted(out)
