"""int8 passage vectors (docs/scaling.md §3.2 item 1): half the RAM of bfloat16 and a faster CPU scan.

Symmetric per-dimension quantization: scale_d = q0.999(|x_d|) / 127 over a sample of passages, x_d ≈ scale_d * c_d
with c_d = clip(round(x_d / scale_d), -127, 127). A query q is scored as sum_d (q_d * scale_d) * c_d, computed by
torch's int8-weight CPU kernel with float32 activations, so the only approximation is the quantization itself.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .config import Settings
from .corpus import index_dir
from .manifest import code_version, utc_now, write_manifest

QUANTILE = 0.999
SAMPLE = 100_000


def int8_dir(settings: Settings, model_key: str, run_id: str, build: str, unit: str) -> Path:
    return index_dir(settings, f"int8-{model_key}-{unit}", run_id, build)


def build_int8_vectors(settings: Settings, model_key: str, run_id: str, build: str, unit: str, force: bool = False) -> Path:
    """embeddings/<model>/<run>/<build>/<unit>/vectors.npy (fp16) -> vectors.npy (int8) + scale.npy (float32, per dim)."""
    from .dense import embedding_dir

    src = embedding_dir(settings, model_key, run_id, build, unit)
    out = int8_dir(settings, model_key, run_id, build, unit)
    if (out / "manifest.json").exists() and not force:
        return out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    v = np.load(src / "vectors.npy", mmap_mode="r")
    n, d = v.shape
    rows = np.linspace(0, n - 1, min(SAMPLE, n)).astype(np.int64)
    sample = np.asarray(v[rows], dtype=np.float32)
    scale = (np.quantile(np.abs(sample), QUANTILE, axis=0) / 127).astype(np.float32)
    scale = np.maximum(scale, 1e-8)
    tmp = out / "vectors.npy.tmp"
    q = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.int8, shape=(n, d))
    clipped = 0
    step = 500_000
    for i in range(0, n, step):
        x = np.asarray(v[i : i + step], dtype=np.float32) / scale
        clipped += int((np.abs(x) > 127.5).sum())
        q[i : i + step] = np.clip(np.rint(x), -127, 127).astype(np.int8)
    q.flush()
    del q
    tmp.rename(out / "vectors.npy")
    np.save(out / "scale.npy", scale)
    # reconstruction quality on the sample: cosine(original, dequantized)
    qs = np.load(out / "vectors.npy", mmap_mode="r")[rows[:20_000]].astype(np.float32) * scale
    a = sample[:20_000]
    cos = (a * qs).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(qs, axis=1))
    write_manifest(out, {
        "name": f"int8-{model_key}-{unit}", "build": build, "snapshot": run_id, "created": utc_now(), "code": code_version(),
        "source": str(src / "manifest.json"),
        "parameters": {"scheme": "symmetric per-dimension int8", "scale": f"q{QUANTILE}(|x_d|)/127", "calibration_rows": int(len(rows))},
        "counts": {"vectors": int(n), "dim": int(d), "clipped_values": clipped, "clipped_fraction": clipped / (n * d)},
        "quality": {"cosine_original_vs_dequantized": {"mean": float(cos.mean()), "min": float(cos.min()), "rows": int(len(cos))}},
        "wall_seconds": round(time.time() - t0, 1),
    })
    return out


class Int8Vectors:
    """int8 codes in RAM (anonymous memory, N x D bytes) and per-dimension scales."""

    def __init__(self, path: Path):
        self.path = path
        self.codes = torch.from_numpy(np.load(path / "vectors.npy"))  # read fully: a scan touches every row
        self.scale = torch.from_numpy(np.load(path / "scale.npy"))
        self._ones = torch.ones(self.codes.shape[0], dtype=torch.float32)  # per-row scales of the kernel: unused

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.codes.shape)

    def scores(self, q: np.ndarray, rows: slice | None = None) -> torch.Tensor:
        """(nq, n_rows) float32 scores of queries q (nq, D) against all rows or a contiguous slice of rows."""
        w = self.codes if rows is None else self.codes[rows]
        ones = self._ones[: w.shape[0]]
        if w.shape[0] == 0:
            return torch.empty((q.shape[0], 0))
        xs = torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32)) * self.scale
        return torch.ops.aten._weight_int8pack_mm(xs, w, ones)
