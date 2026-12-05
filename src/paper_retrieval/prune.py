"""Remove superseded `full` builds after a rebuild (docs/scaling.md §6 step 6).

Every rebuild writes a complete new `full` build for its snapshot: unchanged vectors are copied from the previous build,
not referenced, so once the server has switched to the new build the previous one is read by nothing. What goes:

- `embeddings/<model>/<run>/full/` and `indexes/<name>/<run>/full/` of every run older than the kept run;
- the large files of those runs' snapshots: `chunks/*/full/`, and, when no build of the run is left (an `eval` build
  reads them), `fulltext/`, `chunks/`, `passages.parquet`, `passages_papers.parquet`.

What stays: every `eval` build (evaluation numbers are computed on it), the snapshots' manifests, `papers.parquet` and
`edges.parquet` (which papers a past run had, ~0.2 GB a run), and runs newer than the kept one (a build in progress).
A deployment extension may add paths through `prune_paths(settings, keep_run_id)` (extensions.py). Copies of older
runs under `PR_SERVING_ROOT` (serving_copy.py) go too.

Only `.../full` directories, the named snapshot files and serving copies are removed, and only below `PR_DATA_ROOT`
or `PR_SERVING_ROOT`.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from .config import Settings
from .extensions import hook
from .manifest import code_version, utc_now, write_manifest

log = logging.getLogger("prune")

SNAPSHOT_DATA = ("fulltext", "chunks", "passages.parquet", "passages_papers.parquet")


def _size(p: Path) -> int:
    if p.is_symlink():
        return 0
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())


def _label(settings: Settings, p: Path) -> str:
    """A path relative to its root: `serving:<rel>` for copies under PR_SERVING_ROOT."""
    if settings.serving_root is not None and p.is_relative_to(settings.serving_root):
        return "serving:" + str(p.relative_to(settings.serving_root))
    return str(p.relative_to(settings.data_root))


def _build_dirs(settings: Settings) -> list[Path]:
    """Every <kind>/<name>/<run>/<build> directory under embeddings/ and indexes/."""
    out = []
    for kind in ("embeddings", "indexes"):
        root = settings.data_root / kind
        if root.is_dir():
            out += [b for b in root.glob("*/*/*") if b.is_dir() and b.name in ("eval", "full")]
    return out


def prune_candidates(settings: Settings, keep_run_id: str) -> list[Path]:
    """Paths `prune` would remove, keeping `keep_run_id` (the build the server now serves)."""
    if not (settings.snapshot_dir(keep_run_id) / "manifest.json").exists():
        raise SystemExit(f"snapshot {keep_run_id} not found: refusing to prune")
    builds = _build_dirs(settings)
    paths = [b for b in builds if b.name == "full" and b.parent.name < keep_run_id]
    left = {b.parent.name for b in builds if b not in paths}  # runs that still have a build after the prune
    snaps = settings.data_root / "snapshots"
    for snap in sorted(snaps.iterdir()) if snaps.is_dir() else []:
        if not snap.is_dir() or snap.name >= keep_run_id:
            continue
        if snap.name in left:
            paths += sorted(d for d in snap.glob("chunks/*/full") if d.is_dir())
        else:
            paths += [snap / n for n in SNAPSHOT_DATA if (snap / n).exists()]
    extra = hook("prune_paths")
    if extra is not None:
        paths += list(extra(settings, keep_run_id))
    from .serving_copy import stale_copies

    paths += stale_copies(settings, keep_run_id)
    roots = [r.resolve() for r in (settings.data_root, settings.serving_root) if r is not None]
    for p in paths:
        if not any(r in p.resolve().parents for r in roots):
            raise SystemExit(f"{p} is outside {' and '.join(map(str, roots))}: refusing to prune")
    return paths


def prune(settings: Settings, keep_run_id: str, dry_run: bool = False) -> dict:
    """Remove `prune_candidates`; record what went in runs/<timestamp>-prune/manifest.json."""
    paths = prune_candidates(settings, keep_run_id)
    sizes = {_label(settings, p): _size(p) for p in paths}
    summary = {"keep_run_id": keep_run_id, "dry_run": dry_run, "paths": len(paths),
               "freed_gb": round(sum(sizes.values()) / 1e9, 1)}
    for rel, n in sizes.items():
        log.info("%s %s (%.1f GB)", "would remove" if dry_run else "remove", rel, n / 1e9)
    if dry_run or not paths:
        return summary
    for p in paths:
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink()
    out = settings.runs_dir / f"{utc_now().replace('-', '').replace(':', '')}-prune"
    out.mkdir(parents=True, exist_ok=True)
    write_manifest(out, {"kind": "prune", "date": utc_now(), "keep_run_id": keep_run_id, "code": code_version(),
                         "deleted": sizes, "freed_gb": summary["freed_gb"]})
    log.info("pruned %d paths, %.1f GB; record in %s", len(paths), summary["freed_gb"], out)
    return summary | {"record": str(out)}
