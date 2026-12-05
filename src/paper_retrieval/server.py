"""paper-retrieval-server: long-running HTTP server on 127.0.0.1 holding one build's indexes.

Endpoints (JSON):
  GET  /health                       snapshot, build, counts, LLM status
  GET  /tools                        tool definitions for the served build (tools.tools_for)
  POST /tool/<name>                  call a tool; body = arguments; header X-PR-Session = caller session id
  POST /admin/reload {"run_id": ...} load another snapshot's build, then swap (old engine serves until then)

Only binds to 127.0.0.1 (callers come through `paper-retrieval-mcp` on the same machine, or an SSH tunnel).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .config import load_settings

log = logging.getLogger("paper_retrieval.server")


class State:
    def __init__(self, settings, run_id: str, build: str, with_llm: bool, gpu_idle_seconds: float = 0):
        self.settings, self.build, self.with_llm, self.gpu_idle_seconds = settings, build, with_llm, gpu_idle_seconds
        self.reload_lock = threading.Lock()
        self.service = self._make(run_id)

    def _make(self, run_id: str):
        from .engine import Engine
        from .tools import Service

        llm = None
        if self.with_llm:
            from .judge import LLM

            llm = LLM()
            if not llm.available():
                log.warning("LLM endpoint %s not reachable; llm_judge=true returns null judgments until it is", llm.base_url)
        eng = Engine(self.settings, run_id, self.build, gpu_idle_seconds=self.gpu_idle_seconds)
        return Service(eng, log_dir=self.settings.runs_dir / "server-logs" / self.build, llm=llm,
                       profile_dir=self.settings.data_root / "cache" / "profiles")

    def reload(self, run_id: str) -> dict:
        with self.reload_lock:
            old = self.service
            # free the old engine first: two engines fit neither on one GPU nor comfortably in RAM. Requests wait on
            # the engine lock meanwhile (the service is unavailable for the ~3 minutes of loading).
            with old.engine.lock:
                old.engine.paper_vecs = old.engine.chunk_vecs = None
                old.engine.passages = old.engine.bm25_chunks = None
                old.engine.enc_paper = old.engine.enc_chunk = old.engine.reranker = None
                gc.collect()
                import torch

                torch.cuda.empty_cache()
                try:
                    self.service = self._make(run_id)
                except Exception:
                    log.exception("loading %s failed; reloading the previous snapshot %s", run_id, old.engine.run_id)
                    self.service = self._make(old.engine.run_id)
                    raise
            return self.service.engine.info()


def _json_default(o):
    """numpy scalars (e.g. a comparison of numpy ints) -> Python values; anything else is still an error."""
    if hasattr(o, "item") and getattr(o, "shape", None) == ():
        return o.item()
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def make_handler(state: State):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quieter default logging
            log.debug(fmt, *args)

        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False, default=_json_default).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                svc = state.service
                llm = svc.llm
                self._send(200, svc.engine.info() | {"llm": None if llm is None else {"model": llm.model, "up": llm.available()}})
            elif self.path == "/tools":
                from .tools import tools_for

                self._send(200, {"tools": tools_for(state.service.engine.info())})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, {"error": "body is not JSON"})
            if self.path.startswith("/tool/"):
                name = self.path[len("/tool/"):]
                meta = body.pop("_meta", None) if isinstance(body, dict) else None
                try:
                    out = state.service.call(name, body, session=self.headers.get("X-PR-Session"), meta=meta)
                except Exception as e:  # noqa: BLE001
                    log.exception("tool %s failed", name)
                    return self._send(500, {"error": f"internal error: {e!r}"})
                return self._send(200, out)
            if self.path == "/admin/reload":
                try:
                    info = state.reload(body.get("run_id") or state.settings.snapshot_run_id)
                except Exception as e:  # noqa: BLE001
                    log.exception("reload failed")
                    return self._send(500, {"error": f"reload failed: {e!r}"})
                return self._send(200, info)
            self._send(404, {"error": "not found"})

    return H


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="paper-retrieval-server")
    p.add_argument("--build", default="full", choices=["full", "eval"], help="full = serving; eval = T4 evaluation backend")
    p.add_argument("--run-id", help="snapshot (default PR_SNAPSHOT_RUN_ID)")
    p.add_argument("--port", type=int, help="default PR_SERVER_PORT")
    p.add_argument("--no-llm", action="store_true", help="no LLM judge (find_papers llm_judge=true then returns null judgments)")
    p.add_argument("--gpu-idle-seconds", type=float, default=float(os.environ.get("PR_SERVER_GPU_IDLE_SECONDS", "900")),
                   help="release the GPU after this many idle seconds, reload on the next query (0 = keep; default 900)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = load_settings()
    run_id = a.run_id or settings.snapshot_run_id
    port = a.port or int(os.environ.get("PR_SERVER_PORT", "8790"))
    # bind first, so a busy port fails at once instead of after loading the indexes
    holder: dict = {}

    class Handler(BaseHTTPRequestHandler):
        pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    holder["state"] = State(settings, run_id, a.build, with_llm=not a.no_llm, gpu_idle_seconds=a.gpu_idle_seconds)
    srv.RequestHandlerClass = make_handler(holder["state"])
    log.info("serving %s/%s on 127.0.0.1:%d", run_id, a.build, port)
    srv.serve_forever()


if __name__ == "__main__":
    main()
