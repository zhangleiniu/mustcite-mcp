"""Settings loaded from `.env` (see `.env.example`). No machine-specific values live in code."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Default from masterset-toolkit's dataframe builder; overridable there and here.
_DEFAULT_UUID_NAMESPACE = "f47ac10b-58cc-4372-a567-0d02b2c3d479"


def _require(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"setting {name} is not set; copy .env.example to .env and fill it in")
    return value


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    return Path(value) if value else None


@dataclass(frozen=True)
class CorpusInputs:
    """Where a corpus run's inputs are (read-only): masterset-toolkit's outputs and OpenPapers' metadata.

    - `parquet`: the toolkit's paper table with references (`all_papers_with_refs.parquet`); may contain `{run_id}`;
    - `fulltext_root`: the directory the parquet's `path` column is relative to (the toolkit's data directory, holding
      `grobid_output/`, `nougat_output/`, `citation_contexts/`);
    - `metadata_dir`: OpenPapers' `metadata/<venue>/<venue>_<year>.json`.

    Optional, for a pipeline that runs the toolkit and rewrites these files in place:
    - `state_dir`: holds `pipeline.lock` (while a run is in progress nothing is read) and `dataframe-ready.json`
      (the latest finished run: its id, parquet checksum, and counts are checked);
    - `raw_marker`: `raw-data-ready.json` written next to the metadata when it was last replaced (checks that the
      metadata on disk is the copy the run consumed).
    """

    parquet: str | None = None
    fulltext_root: Path | None = None
    metadata_dir: Path | None = None
    state_dir: Path | None = None
    raw_marker: Path | None = None

    def parquet_path(self, run_id: str) -> Path:
        return Path(self.require("parquet").format(run_id=run_id))

    @property
    def lock(self) -> Path | None:
        return self.state_dir / "pipeline.lock" if self.state_dir else None

    @property
    def run_marker(self) -> Path | None:
        return self.state_dir / "dataframe-ready.json" if self.state_dir else None

    def require(self, name: str):
        value = getattr(self, name)
        if value is None:
            env = {"parquet": "PR_CORPUS_PARQUET", "fulltext_root": "PR_FULLTEXT_ROOT", "metadata_dir": "PR_METADATA_DIR"}[name]
            raise SystemExit(f"setting {env} is not set (or PR_PIPELINE_ROOT); see .env.example")
        return value


def pipeline_layout(root: Path) -> CorpusInputs:
    """The layout of a pipeline root that holds `run/` (toolkit data and state) and `raw/` (OpenPapers' metadata)."""
    return CorpusInputs(
        parquet=str(root / "run" / "data" / "train_eval_set" / "pipeline_run_{run_id}" / "all_papers_with_refs.parquet"),
        fulltext_root=root / "run" / "data",
        metadata_dir=root / "raw" / "metadata",
        state_dir=root / "run" / "state",
        raw_marker=root / "raw" / "raw-data-ready.json",
    )


@dataclass(frozen=True)
class Settings:
    data_root: Path
    snapshot_run_id: str | None
    paper_uuid_namespace: str
    corpus: CorpusInputs = field(default_factory=CorpusInputs)
    pipeline_root: Path | None = None  # optional: a pipeline root (pipeline_layout); its paths fill `corpus`
    intent_model_dir: Path | None = None  # a trained citation-intent model (intent.IntentModel) used for every build
    # optional: a fast disk holding copies of the served build's files (serving_copy.py); same layout as data_root
    serving_root: Path | None = None

    # Derived locations inside a pipeline root (read-only; used by deployment extensions).
    def _pipeline(self) -> Path:
        if self.pipeline_root is None:
            raise SystemExit("setting PR_PIPELINE_ROOT is not set")
        return self.pipeline_root

    @property
    def run_state_dir(self) -> Path:
        return self._pipeline() / "run" / "state"

    @property
    def run_data_dir(self) -> Path:
        return self._pipeline() / "run" / "data"

    @property
    def raw_dir(self) -> Path:
        return self._pipeline() / "raw"

    @property
    def pipeline_lock(self) -> Path:
        return self.run_state_dir / "pipeline.lock"

    def run_parquet(self, run_id: str) -> Path:
        return pipeline_layout(self._pipeline()).parquet_path(run_id)

    # Locations in this project's own data root.
    def snapshot_dir(self, run_id: str) -> Path:
        return self.data_root / "snapshots" / run_id

    @property
    def runs_dir(self) -> Path:
        return self.data_root / "runs"

    def served(self, path: Path) -> Path:
        """Where the server reads `path` (a file or directory under data_root): its copy under serving_root when that
        copy exists (copies appear only complete: serving_copy.py renames them into place), else `path` itself."""
        if self.serving_root is None:
            return path
        try:
            rel = path.relative_to(self.data_root)
        except ValueError:
            return path
        copy = self.serving_root / rel
        return copy if copy.exists() else path


def load_settings() -> Settings:
    load_dotenv(_REPO_ROOT / ".env")
    pipeline_root = _env_path("PR_PIPELINE_ROOT")
    base = pipeline_layout(pipeline_root) if pipeline_root else CorpusInputs()
    corpus = CorpusInputs(  # explicit settings win over the pipeline layout
        parquet=os.environ.get("PR_CORPUS_PARQUET", "").strip() or base.parquet,
        fulltext_root=_env_path("PR_FULLTEXT_ROOT") or base.fulltext_root,
        metadata_dir=_env_path("PR_METADATA_DIR") or base.metadata_dir,
        state_dir=_env_path("PR_CORPUS_STATE_DIR") or base.state_dir,
        raw_marker=_env_path("PR_RAW_MARKER") or base.raw_marker,
    )
    return Settings(
        data_root=Path(_require("PR_DATA_ROOT")),
        snapshot_run_id=os.environ.get("PR_SNAPSHOT_RUN_ID", "").strip() or None,
        paper_uuid_namespace=os.environ.get("PAPER_UUID_NAMESPACE", "").strip() or _DEFAULT_UUID_NAMESPACE,
        corpus=corpus,
        pipeline_root=pipeline_root,
        intent_model_dir=_env_path("PR_INTENT_MODEL"),
        serving_root=_env_path("PR_SERVING_ROOT"),
    )


DEFAULT_CORPUS_NAME = "the paper corpus"


def _about(n: int) -> str:
    return str(n) if n < 1000 else f"about {round(n / 1000)}k"


def corpus_description(info: dict | None = None) -> str:
    """How the MCP tools name the corpus to agents.

    PR_CORPUS_DESCRIPTION, when set, is used verbatim. Otherwise: PR_CORPUS_NAME (default "the paper corpus") plus the
    size of the build being served, taken from the server's /health (`info`: `papers`, `venues`), so the text follows
    the corpus without editing. Without `info` the size is left out.
    """
    load_dotenv(_REPO_ROOT / ".env")
    fixed = os.environ.get("PR_CORPUS_DESCRIPTION", "").strip()
    if fixed:
        return fixed
    name = os.environ.get("PR_CORPUS_NAME", "").strip() or DEFAULT_CORPUS_NAME
    parts = []
    if info and info.get("papers"):
        venues = info.get("venues") or []
        parts.append(f"{_about(int(info['papers']))} papers" + (f" from {len(venues)} venues" if venues else ""))
    parts.append("with full text and an in-corpus citation graph")
    return f"{name} ({', '.join(parts)})"


def repo_root() -> Path:
    return _REPO_ROOT


def set_env_value(name: str, value: str, env: Path | None = None) -> Path:
    """Set `name=value` in the repository's .env (replacing an existing line, else appending); returns the file."""
    env = env or _REPO_ROOT / ".env"
    lines = env.read_text().splitlines() if env.exists() else []
    out, done = [], False
    for line in lines:
        if line.split("=", 1)[0].strip() == name:
            if not done:
                out.append(f"{name}={value}")
            done = True
        else:
            out.append(line)
    if not done:
        out.append(f"{name}={value}")
    tmp = env.with_name(env.name + ".tmp")
    tmp.write_text("\n".join(out) + "\n")
    if env.exists():
        tmp.chmod(env.stat().st_mode & 0o777)
    tmp.replace(env)
    os.environ[name] = value
    return env
