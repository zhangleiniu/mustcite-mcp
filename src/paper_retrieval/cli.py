"""Command-line entry point: `paper-retrieval <command>`."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import load_settings, set_env_value
from .extensions import hook


def _cmd_snapshot(args: argparse.Namespace) -> int:
    from .snapshot import SnapshotError, build_snapshot

    settings = load_settings()
    run_id = args.run_id or settings.snapshot_run_id
    if not run_id:
        print("error: pass --run-id or set PR_SNAPSHOT_RUN_ID", file=sys.stderr)
        return 2
    try:
        out = build_snapshot(
            settings, run_id, force=args.force, allow_raw_mismatch=args.allow_raw_mismatch
        )
    except SnapshotError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    manifest = json.loads((out / "manifest.json").read_text())
    print(json.dumps({"snapshot": str(out), "counts": manifest["counts"]}, indent=2))
    return 0


def _cmd_passages(args: argparse.Namespace) -> int:
    from .passages import PassagesError, build_passages

    settings = load_settings()
    run_id = args.run_id or settings.snapshot_run_id
    if not run_id:
        print("error: pass --run-id or set PR_SNAPSHOT_RUN_ID", file=sys.stderr)
        return 2
    try:
        out = build_passages(
            settings,
            run_id,
            workers=args.workers,
            limit_per_shard=args.limit_per_shard,
            only=args.only,
            out_name=args.out_name,
            force=args.force,
        )
    except PassagesError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    manifest = json.loads((out.parent / f"{args.out_name}_manifest.json").read_text())
    print(json.dumps({"passages": str(out), "counts": manifest["counts"]}, indent=2))
    return 0


def _cmd_testsets(args: argparse.Namespace) -> int:
    from .testsets import build_t1_t2

    settings = load_settings()
    run_id = args.run_id or settings.snapshot_run_id
    if not getattr(args, "skip_core_testsets", False):
        out = build_t1_t2(settings, run_id, args.version, force=args.force)
        manifest = json.loads((out / "manifest.json").read_text())
        print(json.dumps({"testsets": str(out), "counts": manifest["counts"]}, indent=2))
    after = hook("after_testsets")
    if after is not None:
        after(args, settings, run_id)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .channels import ChannelRunner
    from .evaluate import evaluate_specs

    settings = load_settings()
    run_id = args.run_id or settings.snapshot_run_id
    runner = ChannelRunner(settings, run_id, "eval")
    out = Path(args.out) if args.out else settings.runs_dir / "eval-results"
    rows = evaluate_specs(runner, args.version, args.tasks, args.splits, args.retrievers, out, limit=args.limit)
    for r in rows:
        print(json.dumps(r))
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    settings = load_settings()
    run_id = args.run_id or settings.snapshot_run_id
    if args.unit == "papers":
        from .dense import embed_papers

        out = embed_papers(settings, run_id, args.build, args.model, force=args.force)
    else:
        from .chunks import embed_chunks

        out = embed_chunks(settings, run_id, args.build, args.model, args.unit, force=args.force,
                           shard_size=args.shard_size, worker=args.worker, n_workers=args.n_workers)
    if out is None:
        print("this worker's shards are done; another worker concatenates")
        return 0
    print(json.loads((out / "manifest.json").read_text())["counts"])
    return 0


BUILD_STEPS = ("chunks", "passage-text", "fulltext", "bm25-paper", "bm25-chunks", "graph", "intent", "emb-papers", "emb-chunks", "emb-chunks-int8")


def build_indexes(settings, run_id: str, build: str, steps: list[str], force: bool = False, worker: int = 0,
                  n_workers: int = 1) -> dict:
    """Every index the server (and evaluation) needs for one build of one snapshot; each step is skipped when its
    manifest exists, so the command is resumable."""
    from .serving import SERVING  # the configuration the server runs

    out = {}
    for step in steps:
        logging.getLogger("build").info("step %s (%s, %s)", step, run_id, build)
        if step == "chunks":
            from .chunks import build_chunks

            out[step] = str(build_chunks(settings, run_id, SERVING["chunking"], build, force=force))
        elif step == "passage-text":
            from .passage_store import build_passage_store

            out[step] = str(build_passage_store(settings, run_id, SERVING["chunking"], build, force=force))
        elif step == "fulltext":
            from .engine import build_fulltext

            out[step] = str(build_fulltext(settings, run_id, force=force))
        elif step == "bm25-paper":
            from .bm25 import build_paper_bm25

            out[step] = str(build_paper_bm25(settings, run_id, build, force=force))
        elif step == "bm25-chunks":
            from .bm25 import build_chunk_bm25

            out[step] = str(build_chunk_bm25(settings, run_id, build, f"chunks-{SERVING['chunking']}", force=force))
        elif step == "graph":
            from .graph import build_graph

            out[step] = str(build_graph(settings, run_id, build, force=force))
        elif step == "intent":
            from .intent import edge_contexts, model_source, predict_intent

            edge_contexts(settings, run_id, build, force=force)
            train = hook("train_intent")
            if train is not None:  # a deployment that trains its own model per build
                train(settings, run_id, build, force=force)
            if model_source(settings, run_id, build) is None:
                logging.getLogger("build").warning("no citation-intent model (set PR_INTENT_MODEL): intent step skipped")
                out[step] = "skipped: no citation-intent model"
            else:
                out[step] = str(predict_intent(settings, run_id, build, force=force))
        elif step == "emb-papers":
            from .dense import embed_papers

            out[step] = str(embed_papers(settings, run_id, build, SERVING["paper_model"], force=force))
        elif step == "emb-chunks":
            from .chunks import embed_chunks

            r = embed_chunks(settings, run_id, build, SERVING["chunk_model"], SERVING["chunking"], force=force,
                             worker=worker, n_workers=n_workers)
            out[step] = str(r) if r else "this worker's shards done; another worker assembles"
        elif step == "emb-chunks-int8":
            from .quant import build_int8_vectors

            out[step] = str(build_int8_vectors(settings, SERVING["chunk_model"], run_id, build, f"chunks-{SERVING['chunking']}", force=force))
    return out


def _cmd_build(args: argparse.Namespace) -> int:
    settings = load_settings()
    run_id = args.run_id or settings.snapshot_run_id
    res = build_indexes(settings, run_id, args.build, args.steps, force=args.force, worker=args.worker, n_workers=args.n_workers)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_rebuild(args: argparse.Namespace) -> int:
    """New corpus run -> snapshot -> passages -> full build -> deployment extras -> server reload -> PR_SNAPSHOT_RUN_ID in
    .env -> prune older full builds."""
    import os
    import urllib.request

    from .passages import build_passages
    from .snapshot import build_snapshot

    settings = load_settings()
    run_id = args.run_id
    log = logging.getLogger("rebuild")
    snap = settings.snapshot_dir(run_id)
    if (snap / "manifest.json").exists():
        log.info("1/5 snapshot %s exists, skipped", run_id)
    else:
        log.info("1/5 snapshot %s", run_id)
        build_snapshot(settings, run_id)
    if (snap / "passages_manifest.json").exists():
        log.info("2/5 passages exist, skipped")
    else:
        log.info("2/5 passages")
        build_passages(settings, run_id, workers=args.workers)
    log.info("3/5 full build (resumable; unchanged papers' and passages' vectors are copied from the previous build)")
    res = build_indexes(settings, run_id, "full", list(BUILD_STEPS), worker=0, n_workers=1)
    print(json.dumps(res, indent=2))
    after = hook("after_full_build")
    if after is not None:
        after(settings, run_id)
    if settings.serving_root is not None:
        from .serving_copy import copy_serving

        log.info("serving copy on %s (the reload reads it)", settings.serving_root)
        copy_serving(settings, run_id, "full")
    if args.no_reload:
        return 0
    port = args.port or int(os.environ.get("PR_SERVER_PORT", "8790"))
    log.info("4/5 server reload on 127.0.0.1:%d", port)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/admin/reload", data=json.dumps({"run_id": run_id}).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        print(r.read().decode())
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=60) as r:
        serving = json.loads(r.read().decode()).get("snapshot")
    if serving != run_id:
        log.error("the server reports snapshot %s after the reload, not %s: .env and older builds left as they are", serving, run_id)
        return 1
    env = set_env_value("PR_SNAPSHOT_RUN_ID", run_id)
    log.info("PR_SNAPSHOT_RUN_ID=%s written to %s, so a restarted server loads the same snapshot", run_id, env)
    if args.no_prune:
        log.info("older full builds kept (--no-prune); remove them later with `paper-retrieval prune`")
        return 0
    from .prune import prune

    log.info("5/5 remove superseded full builds")
    print(json.dumps(prune(settings, run_id), indent=2))
    return 0


def _cmd_serving_copy(args: argparse.Namespace) -> int:
    from .serving_copy import copy_serving

    settings = load_settings()
    run_id = args.run_id or settings.snapshot_run_id
    print(copy_serving(settings, run_id, args.build, force=args.force))
    return 0


def _cmd_prune(args: argparse.Namespace) -> int:
    from .prune import prune

    settings = load_settings()
    keep = args.keep or settings.snapshot_run_id
    if not keep:
        print("error: give --keep or set PR_SNAPSHOT_RUN_ID", file=sys.stderr)
        return 2
    if not args.dry_run and keep != settings.snapshot_run_id:
        print(f"error: --keep {keep} differs from PR_SNAPSHOT_RUN_ID={settings.snapshot_run_id}; a restarted server "
              "would load a removed build", file=sys.stderr)
        return 2
    print(json.dumps(prune(settings, keep, dry_run=args.dry_run), indent=2))
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="paper-retrieval")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("snapshot", help="freeze a corpus run into snapshots/<run_id>/")
    p.add_argument("--run-id", help="corpus run id (default: PR_SNAPSHOT_RUN_ID)")
    p.add_argument("--force", action="store_true", help="rebuild an existing snapshot")
    p.add_argument(
        "--allow-raw-mismatch",
        action="store_true",
        help="continue when the metadata cannot be confirmed to belong to the run",
    )
    p.set_defaults(func=_cmd_snapshot)

    p = sub.add_parser("passages", help="split full text into passages: snapshots/<run_id>/passages.parquet")
    p.add_argument("--run-id", help="snapshot run id (default: PR_SNAPSHOT_RUN_ID)")
    p.add_argument("--workers", type=int, default=16, help="parser processes (default 16)")
    p.add_argument("--limit-per-shard", type=int, help="only the first N papers per venue-year (trial runs)")
    p.add_argument("--only", nargs="+", metavar="VENUE_YEAR", help="only these shards, e.g. iclr_2025")
    p.add_argument("--out-name", default="passages", help="output name (default: passages)")
    p.add_argument("--force", action="store_true", help="rebuild an existing output")
    p.set_defaults(func=_cmd_passages)

    p = sub.add_parser("testsets", help="build T1/T2 test sets into eval/<version>/")
    p.add_argument("--run-id", help="snapshot run id (default: PR_SNAPSHOT_RUN_ID)")
    p.add_argument("--version", default="v1", help="test-set version directory name (default v1)")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=_cmd_testsets)

    p = sub.add_parser("evaluate", help="run a retriever on test splits and write run + metrics")
    p.add_argument("--retrievers", nargs="+", required=True, help="retriever specs (see retrievers.py)")
    p.add_argument("--run-id", help="snapshot run id (default: PR_SNAPSHOT_RUN_ID)")
    p.add_argument("--version", default="v1", help="test-set version (default v1)")
    p.add_argument("--tasks", nargs="+", default=["t1", "t2"])
    p.add_argument("--splits", nargs="+", default=["dev"])
    p.add_argument("--limit", type=int, help="only the first N queries (smoke tests)")
    p.add_argument("--out", help="results directory (default runs/eval-results)")
    p.set_defaults(func=_cmd_evaluate)

    p = sub.add_parser("embed", help="embed papers or passage chunks into embeddings/<model>/<run>/<build>/<unit>/")
    p.add_argument("--model", required=True)
    p.add_argument("--unit", default="papers", help="papers, or a chunking name (see chunks.py)")
    p.add_argument("--build", default="eval", choices=["eval", "full"])
    p.add_argument("--run-id")
    p.add_argument("--shard-size", type=int, default=200_000)
    p.add_argument("--worker", type=int, default=0, help="this worker's index (shard i goes to worker i %% n)")
    p.add_argument("--n-workers", type=int, default=1)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=_cmd_embed)

    p = sub.add_parser("build", help="build every index of one build (eval | full) of a snapshot; resumable")
    p.add_argument("--build", default="full", choices=["eval", "full"])
    p.add_argument("--steps", nargs="+", default=list(BUILD_STEPS), choices=BUILD_STEPS)
    p.add_argument("--run-id")
    p.add_argument("--worker", type=int, default=0, help="emb-chunks: this worker's index")
    p.add_argument("--n-workers", type=int, default=1)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=_cmd_build)

    p = sub.add_parser("rebuild", help="new corpus run: snapshot -> passages -> full build -> server reload -> prune")
    p.add_argument("--run-id", required=True)
    p.add_argument("--workers", type=int, default=16, help="passage parser processes")
    p.add_argument("--port", type=int)
    p.add_argument("--no-reload", action="store_true", help="stop after the full build (nothing is pruned)")
    p.add_argument("--no-prune", action="store_true", help="keep older full builds after the reload")
    p.set_defaults(func=_cmd_rebuild)

    p = sub.add_parser("serving-copy", help="copy the served build's files to PR_SERVING_ROOT (a fast disk)")
    p.add_argument("--run-id", help="default: PR_SNAPSHOT_RUN_ID")
    p.add_argument("--build", default="full", choices=["eval", "full"])
    p.add_argument("--force", action="store_true", help="copy again over existing copies")
    p.set_defaults(func=_cmd_serving_copy)

    p = sub.add_parser("prune", help="remove full builds older than the served snapshot (eval builds stay)")
    p.add_argument("--keep", help="the snapshot to keep (default and required value: PR_SNAPSHOT_RUN_ID)")
    p.add_argument("--dry-run", action="store_true", help="list what would be removed")
    p.set_defaults(func=_cmd_prune)


    extend = hook("extend_parser")
    if extend is not None:
        for name, sp in sub.choices.items():
            extend(name, sp)
    register = hook("register_commands")
    if register is not None:
        register(sub)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    raise SystemExit(args.func(args))
