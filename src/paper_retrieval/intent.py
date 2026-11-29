"""Citation intent: for every citation edge, the probability that the cited paper is a baseline / direct comparison /
must-cite core reference of the citing paper.

1. `edge_contexts`: for each (citing, cited) edge of a build, the text windows around its in-text markers
   (from passages.parquet), with section labels and the number of mentions. Always built: the engine also shows
   these citing sentences in `get_citation_neighbors`.
2. A trained model (`IntentModel`: TF-IDF + logistic regression) in a portable format: `model.json` (vocabulary,
   vectorizer parameters, threshold, provenance) and `model.npz` (idf, coefficients, intercept). No pickle.
3. `predict_intent`: P(intent) for every edge of the build -> indexes/citation-intent/<run>/<build>/edge_intent.parquet.

The model comes from the build's own index directory, or else from `PR_INTENT_MODEL`. Without one, no predictions
are written and the engine runs without intent weights (relation `baseline` ranks as `any`).

Edges without any in-text marker get the prior learned from metadata features only (n_mentions = 0).
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl

from .config import Settings
from .corpus import build_max_year, index_dir
from .manifest import utc_now, write_manifest

log = logging.getLogger(__name__)
INTENT_INDEX = "citation-intent"
WIN_BEFORE, WIN_AFTER = 300, 150
MAX_CONTEXTS = 6
MODEL_FORMAT = 1
# TfidfVectorizer parameters that matter at transform time (the rest only shape the fit)
_VEC_PARAMS = ("lowercase", "ngram_range", "norm", "smooth_idf", "strip_accents", "sublinear_tf", "token_pattern", "use_idf")


class IntentModelMissing(RuntimeError):
    pass


def edge_contexts(settings: Settings, run_id: str, build: str, force: bool = False) -> Path:
    out = index_dir(settings, INTENT_INDEX, run_id, build) / "contexts.parquet"
    if out.exists() and not force:
        return out
    t0 = time.time()
    snap = settings.snapshot_dir(run_id)
    max_year = build_max_year(build)
    papers = pl.read_parquet(snap / "papers.parquet", columns=["paper_id", "year"])
    keep = papers if max_year is None else papers.filter(pl.col("year") <= max_year)
    ids = keep["paper_id"].implode()
    m = (
        pl.scan_parquet(snap / "passages.parquet")
        .filter(pl.col("paper_id").is_in(ids) & (pl.col("citations").list.len() > 0))
        .select("paper_id", "seq", "section_type", "section", "text", "citations")
        .explode("citations")
        .unnest("citations")
        .filter(pl.col("cited_paper_id").is_not_null() & pl.col("cited_paper_id").is_in(ids))
        .filter(pl.col("cited_paper_id") != pl.col("paper_id"))
        .with_columns(
            (pl.col("start") - WIN_BEFORE).clip(lower_bound=0).alias("w0"),
        )
        .with_columns(
            (pl.lit("[") + pl.col("section_type").fill_null("") + pl.lit("] ") + pl.col("section").fill_null("").str.slice(0, 60)
             + pl.lit(" :: ") + pl.col("text").str.slice(pl.col("w0"), pl.col("start") - pl.col("w0"))
             + pl.lit(" [CIT] ") + pl.col("text").str.slice(pl.col("end"), WIN_AFTER)).alias("ctx")
        )
        .group_by("paper_id", "cited_paper_id")
        .agg(
            pl.len().alias("n_mentions"),
            pl.col("section_type").unique().alias("section_types"),
            pl.col("ctx").sort_by("seq").head(MAX_CONTEXTS).str.join(" ||| ").alias("contexts"),
        )
        .rename({"paper_id": "citing_paper_id"})
        .collect(engine="streaming")
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    m.write_parquet(out)
    log.info("edge contexts: %d edges in %.0fs", m.height, time.time() - t0)
    return out


def edge_doc(contexts: str | None, section_types: list[str] | None, n_mentions: int | None) -> str:
    """Text fed to the vectorizer: contexts plus pseudo-tokens for sections and mention count."""
    st = " ".join(f"__sec_{s}" for s in (section_types or []) if s)
    n = int(n_mentions or 0)
    nb = "__m0" if n == 0 else "__m1" if n == 1 else "__m2" if n == 2 else "__m3_5" if n <= 5 else "__m6p"
    return f"{nb} {st} {contexts or ''}"


class IntentModel:
    """TF-IDF + logistic regression, stored without pickle. P = sigmoid(tfidf(doc) . coef + intercept)."""

    def __init__(self, terms: list[str], vec_params: dict, idf: np.ndarray, coef: np.ndarray, intercept: float,
                 threshold: float, info: dict | None = None):
        from sklearn.feature_extraction.text import TfidfVectorizer

        params = dict(vec_params)
        params["ngram_range"] = tuple(params["ngram_range"])
        self.vec = TfidfVectorizer(vocabulary={t: i for i, t in enumerate(terms)}, **params)
        self.vec.idf_ = np.asarray(idf, dtype=np.float64)
        self.terms, self.vec_params = terms, vec_params
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = float(intercept)
        self.threshold = float(threshold)
        self.info = info or {}

    @classmethod
    def from_sklearn(cls, vec, clf, threshold: float, info: dict | None = None) -> IntentModel:
        terms = [""] * len(vec.vocabulary_)
        for t, i in vec.vocabulary_.items():
            terms[i] = t
        params = {k: v for k, v in vec.get_params().items() if k in _VEC_PARAMS}
        return cls(terms, params, vec.idf_, clf.coef_[0], float(clf.intercept_[0]), threshold, info)

    def predict(self, docs: list[str]) -> np.ndarray:
        z = self.vec.transform(docs) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-z))

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "model.npz", idf=self.vec.idf_, coef=self.coef, intercept=np.array([self.intercept]))
        (d / "model.json").write_text(json.dumps({"format": MODEL_FORMAT, "threshold": self.threshold, "vectorizer": self.vec_params,
                                                  "info": self.info, "terms": self.terms}, ensure_ascii=False))

    @classmethod
    def load(cls, d: Path) -> IntentModel:
        meta = json.loads((d / "model.json").read_text())
        if meta.get("format") != MODEL_FORMAT:
            raise ValueError(f"{d}: intent model format {meta.get('format')!r}, expected {MODEL_FORMAT}")
        with np.load(d / "model.npz", allow_pickle=False) as z:
            return cls(meta["terms"], meta["vectorizer"], z["idf"], z["coef"], float(z["intercept"][0]), meta["threshold"],
                       meta.get("info"))

    @staticmethod
    def exists(d: Path | None) -> bool:
        return d is not None and (d / "model.json").exists() and (d / "model.npz").exists()


def model_source(settings: Settings, run_id: str, build: str) -> Path | None:
    """Where the model for this build comes from: its own index directory, else PR_INTENT_MODEL, else None."""
    own = index_dir(settings, INTENT_INDEX, run_id, build)
    if IntentModel.exists(own):
        return own
    if IntentModel.exists(settings.intent_model_dir):
        return settings.intent_model_dir
    return None


def predict_intent(settings: Settings, run_id: str, build: str = "eval", force: bool = False) -> Path:
    out_dir = index_dir(settings, INTENT_INDEX, run_id, build)
    out = out_dir / "edge_intent.parquet"
    if out.exists() and not force:
        return out
    src = model_source(settings, run_id, build)
    if src is None:
        raise IntentModelMissing(f"no citation-intent model in {out_dir} and PR_INTENT_MODEL is not set")
    model = IntentModel.load(src)
    from .graph import build_graph

    g = pl.read_parquet(build_graph(settings, run_id, build) / "ids.parquet")["paper_id"].to_list()
    import scipy.sparse as sp

    a = sp.load_npz(build_graph(settings, run_id, build) / "adjacency.npz").tocoo()
    edges = pl.DataFrame({"citing_paper_id": [g[i] for i in a.row], "cited_paper_id": [g[j] for j in a.col]})
    ctx = pl.read_parquet(edge_contexts(settings, run_id, build))
    e = edges.join(ctx, on=["citing_paper_id", "cited_paper_id"], how="left")
    probs = []
    batch: list[str] = []
    for c, s, n in e.select("contexts", "section_types", "n_mentions").iter_rows():
        batch.append(edge_doc(c, s, n))
        if len(batch) == 200_000:
            probs.append(model.predict(batch))
            batch = []
    if batch:
        probs.append(model.predict(batch))
    e = e.select("citing_paper_id", "cited_paper_id", "n_mentions").with_columns(
        pl.Series("p_baseline", np.concatenate(probs).astype(np.float32)))
    if src != out_dir:  # a shared model: keep a copy next to the predictions it produced
        for f in ("model.json", "model.npz"):
            shutil.copy2(src / f, out_dir / f)
    e.write_parquet(out)
    man_path = out_dir / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {
        "name": INTENT_INDEX, "build": build, "snapshot": run_id, "created": utc_now(), "model_source": str(src),
        "model_info": model.info, "metrics": {"threshold": model.threshold}}
    man["prediction"] = {"edges": e.height, "edges_with_context": int(e["n_mentions"].is_not_null().sum()),
                         "mean_p": round(float(e["p_baseline"].mean()), 4),
                         "share_above_threshold": round(float((e["p_baseline"] >= model.threshold).mean()), 4),
                         "created": utc_now()}
    write_manifest(out_dir, man)
    return out
