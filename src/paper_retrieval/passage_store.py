"""Passage text, ids and sections as a memory-mapped Arrow IPC file (docs/scaling.md §3.2 item 2).

The engine used to hold every passage's id, section and text as Python lists (~10 GB for the full build, most of it
UTF-8 text inflated into `str` objects) plus a passage-id -> row dict. The store keeps them in an uncompressed Arrow
file that is memory-mapped: the rows a query returns are read from the page cache, which the kernel can reclaim, and
nothing is decoded at load time. Row j of the store is row j of chunks.parquet, of the passage embeddings and of the
passage BM25 index (checked at engine load).
"""

from __future__ import annotations

import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import Settings
from .corpus import index_dir
from .manifest import code_version, utc_now, write_manifest

FILE = "passages.arrow"
COLUMNS = ["chunk_id", "paper_id", "section", "text"]
SCHEMA = pa.schema([("chunk_id", pa.large_string()), ("paper_id", pa.large_string()), ("section", pa.large_string()),
                    ("text", pa.large_string())])


def store_dir(settings: Settings, run_id: str, chunking: str, build: str) -> Path:
    return index_dir(settings, f"passage-text-{chunking}", run_id, build)


def build_passage_store(settings: Settings, run_id: str, chunking: str, build: str, force: bool = False) -> Path:
    """chunks.parquet -> passages.arrow (same rows, same order), written batch by batch."""
    from .chunks import build_chunks

    out = store_dir(settings, run_id, chunking, build)
    if (out / "manifest.json").exists() and not force:
        return out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    src = build_chunks(settings, run_id, chunking, build) / "chunks.parquet"
    pf = pq.ParquetFile(src)
    n = 0
    tmp = out / (FILE + ".tmp")
    with pa.OSFile(str(tmp), "wb") as sink, pa.ipc.new_file(sink, SCHEMA) as w:
        for b in pf.iter_batches(batch_size=500_000, columns=COLUMNS):
            w.write_batch(pa.RecordBatch.from_arrays([b.column(c).cast(pa.large_string()) for c in COLUMNS], schema=SCHEMA))
            n += b.num_rows
    tmp.rename(out / FILE)
    write_manifest(out, {
        "name": f"passage-text-{chunking}", "build": build, "snapshot": run_id, "created": utc_now(), "code": code_version(),
        "source": str(src), "parameters": {"format": "Arrow IPC file, uncompressed, memory-mapped by the engine",
                                           "columns": COLUMNS},
        "counts": {"passages": n, "bytes": (out / FILE).stat().st_size}, "wall_seconds": round(time.time() - t0, 1),
    })
    return out


class PassageStore:
    """Read-only, memory-mapped view of passages.arrow. Row access returns Python values (str / None)."""

    def __init__(self, path: Path):
        self.path = path
        self._mm = pa.memory_map(str(path / FILE), "r")
        self.table = pa.ipc.open_file(self._mm).read_all()  # zero-copy: buffers point into the mapping
        self._id = self.table.column("chunk_id")
        self._section = self.table.column("section")
        self._text = self.table.column("text")

    def __len__(self) -> int:
        return self.table.num_rows

    def id(self, j: int) -> str:
        return self._id[int(j)].as_py()

    def section(self, j: int) -> str | None:
        return self._section[int(j)].as_py()

    def text(self, j: int) -> str:
        return self._text[int(j)].as_py()

    def ids(self, rows) -> list[str]:
        """Ids of many rows at once (one `take` instead of a Python loop)."""
        return self._id.take(pa.array(rows, type=pa.int64())).to_pylist() if len(rows) else []

    def paper_index(self, pids: list[str]) -> pa.Array:
        """Per passage, the position of its paper_id in `pids` (null if absent), computed in Arrow."""
        return pc.index_in(self.table.column("paper_id"), value_set=pa.array(pids, type=pa.large_string()))

    def check_ids(self, parquet: Path, column: str) -> None:
        """Raise unless `column` of `parquet` lists exactly this store's passage ids in the same order (streamed in
        batches: the full build has 8.5 M ids)."""
        pf = pq.ParquetFile(parquet)
        if pf.metadata.num_rows != len(self):
            raise AssertionError(f"{parquet}: {pf.metadata.num_rows} rows, passage store has {len(self)}")
        i = 0
        for b in pf.iter_batches(batch_size=1_000_000, columns=[column]):
            a = b.column(0).cast(pa.large_string())
            if not a.equals(self._id.slice(i, len(a)).combine_chunks()):
                raise AssertionError(f"{parquet}: passage ids differ from the passage store in rows {i}..{i + len(a)}")
            i += len(a)
