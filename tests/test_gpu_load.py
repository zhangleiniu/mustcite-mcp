"""Engine GPU loading is all-or-nothing: a failed load frees what was loaded and raises GPUUnavailable."""

import pytest
import torch

from paper_retrieval import engine as eng_mod
from paper_retrieval.engine import Engine, GPUUnavailable


def _bare_engine(monkeypatch, device: str) -> Engine:
    e = object.__new__(Engine)  # skip index loading
    e.device_spec = device
    e.device = None if device == "auto" else device
    e.enc_paper = e.enc_chunk = e.reranker = e.paper_vecs = None
    e._paper_vecs_cpu = torch.zeros(4, 8)
    e.gpu_loads = 0
    monkeypatch.setattr(eng_mod, "pick_gpu", lambda need_mb=0: "cpu")
    return e


def test_failed_load_frees_partial_models(monkeypatch):
    e = _bare_engine(monkeypatch, "auto")

    def half_load():
        e.enc_paper = torch.zeros(10)
        e.enc_chunk = torch.zeros(10)
        raise RuntimeError("CUDA out of memory (simulated)")

    monkeypatch.setattr(e, "_load_models", half_load)
    with pytest.raises(GPUUnavailable, match="out of memory"):
        e._load_gpu()
    assert e.enc_paper is None and e.enc_chunk is None and e.reranker is None and e.paper_vecs is None
    assert not e.gpu_loaded() and e.gpu_loads == 0


def test_successful_load_uses_picked_device(monkeypatch):
    e = _bare_engine(monkeypatch, "auto")

    def load():
        e.enc_paper = e.enc_chunk = e.reranker = object()

    monkeypatch.setattr(e, "_load_models", load)
    e._load_gpu()
    assert e.device == "cpu" and e.gpu_loaded() and e.gpu_loads == 1 and e.paper_vecs is not None


def test_no_gpu_with_enough_memory(monkeypatch):
    monkeypatch.setattr(eng_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(eng_mod, "gpu_free_mb", lambda: {0: 500, 1: 15000})
    with pytest.raises(GPUUnavailable, match="cuda:1 15000 MB"):
        eng_mod.pick_gpu(19000)
    monkeypatch.setattr(eng_mod, "gpu_free_mb", lambda: {0: 23000, 1: 15000})
    assert eng_mod.pick_gpu(19000) == "cuda:0"


def test_idle_watcher_does_not_keep_a_replaced_engine_alive(monkeypatch):
    """/admin/reload drops the old engine; the GPU idle watcher must not hold it (it did, leaking ~35 GB per reload)."""
    import gc
    import threading
    import weakref

    e = _bare_engine(monkeypatch, "cpu")
    e.gpu_idle_seconds, e._last_used = 900, 0.0
    ref = weakref.ref(e)
    t = threading.Thread(target=eng_mod._idle_watch, args=(ref, 0.01), daemon=True)
    t.start()
    del e
    gc.collect()
    t.join(timeout=2)
    assert ref() is None and not t.is_alive()
