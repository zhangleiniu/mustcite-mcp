"""The MCP tools: one definition (name, description, JSON schema) shared by the MCP adapter and the T4
agent harness, and `Service`, which implements them over an Engine and logs every call.

Interface notes:
- passage ids are retrieval-chunk ids `<paper_id>:c<n>` (a chunk = one or more merged TEI paragraphs);
- `find_related_papers` takes `paper_id`, `url` (landing page / openreview / DOI), or `text` (title + abstract of
  a paper outside the corpus; the caller extracts it, since a PDF on the caller's machine is not visible here);
- `get_citation_neighbors` and `exact_search` take an optional `k`.
"""

from __future__ import annotations

import copy
import json
import logging
import threading
import time
import uuid
from pathlib import Path

from .config import corpus_description
from .engine import Engine, Filters, GPUUnavailable
from .manifest import utc_now

log = logging.getLogger(__name__)

# The venue list and the corpus size are filled in by tools_for() from what the server serves (/health), so neither is
# written here and neither needs editing when the corpus grows.
VENUES_HINT = "Lower-case venue codes as the corpus writes them, e.g. neurips, icml, acl"
RELATION_ENUM = ["any", "same_problem", "same_method", "baseline", "lineage", "contradicts"]
FILTERS_SCHEMA = {
    "type": "object",
    "description": "Optional restrictions on the returned papers.",
    "properties": {
        "venues": {"type": "array", "items": {"type": "string"},
                   "description": VENUES_HINT},
        "year_min": {"type": "integer"},
        "year_max": {"type": "integer"},
        "exclude_ids": {"type": "array", "items": {"type": "string"}, "description": "paper_ids to leave out (e.g. papers already seen)"},
        "authors": {"type": "array", "items": {"type": "string"},
                    "description": ("Full author names as printed on papers, e.g. \"Dong Lao\"; a paper matches if any listed name "
                                    "is among its authors. Case, accents and punctuation are ignored; initials do not match full "
                                    "names, and different people with the same name are not told apart. Put only the topic in "
                                    "`query`. A name with no papers is reported in `notes`, with similar names.")},
    },
}

_TEMPLATE = [
    {
        "name": "find_papers",
        "description": (
            "Search {corpus} "
            "for papers matching a research question. Runs the full pipeline: keyword and embedding search over titles, "
            "abstracts and full-text passages, citation-graph expansion, and cross-encoder reranking. This is the main entry "
            "point.\n"
            "ALWAYS pass the user's question verbatim, unchanged, as `original_query` on every call. Put your own rewrite or "
            "sub-question in `query`. On the first call pass the verbatim question as both. Results for the original question "
            "are always fused in, so a narrow rewrite cannot lose them.\n"
            "Each result has paper_id, title, venue, year, url (cite this), ranks per retrieval channel, and an evidence "
            "passage: judge relevance yourself from the title and the passage. If the results clearly miss the question, "
            "rephrase and search again."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search text: the user's question, or your sub-question / rewrite."},
                "original_query": {"type": "string", "description": "The user's question verbatim. Pass it on every call."},
                "relation_type": {"type": "string", "enum": RELATION_ENUM, "default": "any",
                                  "description": "Kind of relation sought. `baseline` uses citation-intent weighting; the others rank as `any` and are reflected in the judgment."},
                "filters": FILTERS_SCHEMA,
                "k": {"type": "integer", "default": 20, "minimum": 1, "maximum": 100},
                "llm_judge": {"type": "boolean", "default": False,
                              "description": "Also grade each result with the service's local LLM (slow, ~10 s; off by default, "
                                             "and null when that LLM is not running). Not needed when you read the evidence yourself."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "find_related_papers",
        "description": (
            "Paper-to-paper search: papers related to a given paper (what it builds on, compares with, or would cite, plus "
            "close work). Give exactly one of `paper_id` (from a previous result), `url` (landing page, openreview link, or "
            "DOI of an in-corpus paper), or `text` (title and abstract of a paper outside the corpus; read the PDF yourself "
            "and pass its title + abstract)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "paper_id": {"type": "string"},
                "url": {"type": "string"},
                "text": {"type": "string", "description": "Title and abstract of a paper not in the corpus."},
                "relation_type": {"type": "string", "enum": RELATION_ENUM, "default": "any"},
                "filters": FILTERS_SCHEMA,
                "k": {"type": "integer", "default": 20, "minimum": 1, "maximum": 100},
                "llm_judge": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "search_passages",
        "description": "Passage-level search over full text (keyword + embedding). Use it to verify a candidate or find where a "
                       "paper discusses something, optionally restricted to given papers. Returns passages with paper_id, section, text.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"},
                           "paper_ids": {"type": "array", "items": {"type": "string"}},
                           "k": {"type": "integer", "default": 20, "minimum": 1, "maximum": 100}},
            "required": ["query"],
        },
    },
    {
        "name": "exact_search",
        "description": "Exact, case-insensitive match of a term (method name, dataset name, notation) in titles, abstracts and "
                       "passages. Without paper_ids, passages are checked among the top 20,000 keyword hits; titles and abstracts in full.",
        "input_schema": {
            "type": "object",
            "properties": {"term": {"type": "string"},
                           "paper_ids": {"type": "array", "items": {"type": "string"}},
                           "k": {"type": "integer", "default": 50, "minimum": 1, "maximum": 200}},
            "required": ["term"],
        },
    },
    {
        "name": "get_paper",
        "description": "Metadata, abstract, and section list of a paper. With `section` (a heading or its number as listed), "
                       "the full text of that section.",
        "input_schema": {
            "type": "object",
            "properties": {"paper_id": {"type": "string"}, "section": {"type": "string"}},
            "required": ["paper_id"],
        },
    },
    {
        "name": "get_citation_neighbors",
        "description": "In-corpus citation neighbors of a paper: `refs` (papers it cites) or `cited_by` (papers citing it), each "
                       "with P(baseline) of the citation (a classifier of citation intent: baseline / direct comparison / core "
                       "reference) and the citing sentence. Each edge's `intent` is `baseline` or `other`, or `unknown` when the citing "
                       "paper's text has no marker for it (no citing sentence; P(baseline) is then only a prior). `intent` filter: "
                       "`baseline` keeps only edges classified as baseline, `other` the rest (including `unknown`).",
        "input_schema": {
            "type": "object",
            "properties": {"paper_id": {"type": "string"},
                           "direction": {"type": "string", "enum": ["refs", "cited_by"], "default": "refs"},
                           "intent": {"type": "string", "enum": ["baseline", "other"]},
                           "k": {"type": "integer", "default": 50, "minimum": 1, "maximum": 500}},
            "required": ["paper_id"],
        },
    },
    {
        "name": "get_research_profile",
        "description": "The passages to read for a research profile of a paper (problem, method, assumptions, findings, "
                       "limitations): its abstract, the start of the introduction, method sections, and the conclusion, in "
                       "document order with passage ids (about 14,000 characters). Summarize them yourself, citing passage ids.",
        "input_schema": {"type": "object", "properties": {"paper_id": {"type": "string"}}, "required": ["paper_id"]},
    },
]


def tools_for(info: dict | None = None) -> list[dict]:
    """The tool definitions for a served build. `info` is the server's /health (or Engine.info()): its `venues` list the
    exact filter codes, and its size goes into the corpus description (config.corpus_description). Without it: generic
    text."""
    corpus = corpus_description(info)
    venues = (info or {}).get("venues")
    out = copy.deepcopy(_TEMPLATE)
    for t in out:
        t["description"] = t["description"].replace("{corpus}", corpus)
        f = t["input_schema"]["properties"].get("filters")
        if f is not None and venues:
            f["properties"]["venues"]["description"] = "Lower-case venue codes: " + ", ".join(venues)
    return out


TOOLS = tools_for()
TOOL_NAMES = [t["name"] for t in TOOLS]


class ToolError(Exception):
    pass


def edge_intent_label(p: float | None, has_context: bool, thr: float | None) -> str | None:
    """`baseline` / `other` for a citation with an in-text marker; `unknown` without one (its P(baseline) is only the
    metadata prior, close to the threshold); None without an intent model."""
    if p is None or thr is None:
        return None
    if not has_context:
        return "unknown"
    return "baseline" if p >= thr else "other"


class Service:
    def __init__(self, engine: Engine, log_dir: Path | None = None, llm=None, profile_dir: Path | None = None):
        self.engine = engine
        self.llm = llm
        self.log_dir = log_dir
        self.profile_dir = profile_dir
        self._log_lock = threading.Lock()

    # -------------------------------------------------------------- dispatch + logging
    def call(self, name: str, args: dict, session: str | None = None, meta: dict | None = None) -> dict:
        t0 = time.time()
        err = None
        try:
            if name not in TOOL_NAMES:
                raise ToolError(f"unknown tool {name!r}")
            out = getattr(self, name)(**(args or {}))
        except (ToolError, GPUUnavailable) as e:
            err = str(e)
            out = {"error": err}
        except TypeError as e:
            err = f"bad arguments: {e}"
            out = {"error": err}
        out["snapshot"] = self.engine.run_id
        wall = round(time.time() - t0, 3)
        if self.log_dir is not None:
            rec = {"ts": utc_now(), "call_id": uuid.uuid4().hex[:12], "session": session, "tool": name, "args": args,
                   "seconds": wall, "error": err, "snapshot": self.engine.run_id, "build": self.engine.build,
                   "result_ids": [r.get("paper_id") for r in out.get("results", []) if isinstance(r, dict)][:100],
                   "timings": out.get("timings"), "llm_usage": out.get("llm_usage")} | (meta or {})
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with self._log_lock, (self.log_dir / f"{rec['ts'][:10]}.jsonl").open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out["seconds"] = wall
        return out

    # -------------------------------------------------------------- helpers
    def _records(self, ranked, ranks, query: str, k: int, kind: str = "search") -> list[dict]:
        e = self.engine
        ids = [d for d, _ in ranked[:k]]
        ev = e.best_passages(query, ids, kind=kind)
        out = []
        for d, s in ranked[:k]:
            r = e.record(d)
            r["score"] = round(float(s), 5) if s < 1e5 else None
            r["ranks"] = ranks.get(d, {})
            r["evidence"] = [x | {"text": _clip(x["text"], 700)} for x in ev.get(d, [])]
            r["snapshot"] = e.run_id
            out.append(r)
        return out

    def _judge(self, results: list[dict], question: str, relation: str) -> dict | None:
        if self.llm is None:
            for r in results:
                r["judgment"] = None
            return {"error": "LLM judge unavailable"}
        e = self.engine
        cands = [{"title": r["title"], "venue": r["venue"], "year": r["year"], "abstract": e.abstracts[e.pidx[r["paper_id"]]],
                  "section": (r["evidence"][0]["section"] if r["evidence"] else None),
                  "passage": (r["evidence"][0]["text"] if r["evidence"] else "")} for r in results]
        from .judge import judge_candidates

        js, usage = judge_candidates(self.llm, question, relation, cands)
        for r, j in zip(results, js):
            r["judgment"] = j
        return usage | {"model": self.llm.model}

    def _filter_notes(self, f: Filters) -> tuple[list[str], bool]:
        """Notes about the filters for the caller, and whether they leave no paper at all (then no search is run)."""
        notes = []
        if f.authors:
            for a, c in self.engine.author_check(f.authors).items():
                if c["papers"] == 0:
                    notes.append(f"no paper in the corpus lists the author {a!r}"
                                 + (f"; names with the same last name: {', '.join(c['suggestions'])}" if c["suggestions"] else ""))
        m = self.engine.paper_mask(f)
        empty = m is not None and not m.any()
        if empty:
            notes.append("no paper satisfies all the filters; nothing was searched")
        return notes, empty

    def _relation_notes(self, relation: str) -> list[str]:
        if relation == "baseline" and not self.engine.has_intent:
            return ["this deployment has no citation-intent model: relation_type 'baseline' ranked as 'any'"]
        return []

    # -------------------------------------------------------------- tools
    def find_papers(self, query: str, original_query: str | None = None, relation_type: str = "any", filters: dict | None = None,
                    k: int = 20, llm_judge: bool = False, _original_weight: float | None = None, _graph: bool = True) -> dict:
        # _original_weight / _graph: evaluation-only switches (not in the published schema)
        if not query or not query.strip():
            raise ToolError("query is empty")
        if relation_type not in RELATION_ENUM:
            raise ToolError(f"relation_type must be one of {RELATION_ENUM}")
        k = max(1, min(int(k), 100))
        f = Filters.from_dict(filters)
        notes, empty = self._filter_notes(f)
        notes += self._relation_notes(relation_type)
        if empty:
            return {"query": query, "original_query": original_query, "relation_type": relation_type, "results": [],
                    "notes": notes, "timings": {}, "llm_usage": None}
        res = self.engine.search(query.strip(), original_query, "search", relation_type, f, depth=max(k, 100),
                                 original_weight=_original_weight, use_graph=_graph)
        t0 = time.time()
        results = self._records(res.ranked, res.ranks, query, k)
        timings = res.timings | {"evidence": round(time.time() - t0, 3)}
        usage = None
        if llm_judge:
            t0 = time.time()
            usage = self._judge(results, original_query or query, relation_type)
            timings["judge"] = round(time.time() - t0, 3)
        out = {"query": query, "original_query": original_query, "relation_type": relation_type, "results": results,
               "timings": timings, "llm_usage": usage}
        return out | ({"notes": notes} if notes else {})

    def find_related_papers(self, paper_id: str | None = None, url: str | None = None, text: str | None = None,
                            relation_type: str = "any", filters: dict | None = None, k: int = 20, llm_judge: bool = False) -> dict:
        e = self.engine
        given = [x for x in (paper_id, url, text) if x]
        if len(given) != 1:
            raise ToolError("give exactly one of paper_id, url, text")
        self_id = None
        if text:
            qtext = text.strip()
        else:
            self_id = e.resolve(paper_id or url)
            if self_id is None:
                raise ToolError(f"paper not found in snapshot {e.run_id} ({e.build} build): {paper_id or url}")
            i = e.pidx[self_id]
            qtext = e.doc_text[i]
        k = max(1, min(int(k), 100))
        f = Filters.from_dict(filters)
        src = e.record(self_id) if self_id else {"text": qtext[:300]}
        notes, empty = self._filter_notes(f)
        notes += self._relation_notes(relation_type)
        if empty:
            return {"source": src, "relation_type": relation_type, "results": [], "notes": notes, "timings": {}, "llm_usage": None}
        res = e.search(qtext, None, "paper", relation_type, f, depth=max(k, 100), exclude_self=self_id)
        results = self._records(res.ranked, res.ranks, qtext, k, kind="paper")
        usage = self._judge(results, qtext, relation_type) if llm_judge else None
        out = {"source": src, "relation_type": relation_type, "results": results, "timings": res.timings, "llm_usage": usage}
        return out | ({"notes": notes} if notes else {})

    def search_passages(self, query: str, paper_ids: list[str] | None = None, k: int = 20) -> dict:
        e = self.engine
        hits = e.search_passages(query, paper_ids, max(1, min(int(k), 100)))
        for h in hits:
            r = e.rows[e.pidx[h["paper_id"]]]
            h |= {"title": r["title"], "venue": r["venue"], "year": r["year"], "url": r["url"]}
        return {"query": query, "results": hits}

    def exact_search(self, term: str, paper_ids: list[str] | None = None, k: int = 50) -> dict:
        if len(term.strip()) < 2:
            raise ToolError("term too short")
        e = self.engine
        hits, stats = e.exact_search(term, paper_ids, max(1, min(int(k), 200)))
        for h in hits:
            r = e.rows[e.pidx[h["paper_id"]]]
            h |= {"title": r["title"], "venue": r["venue"], "year": r["year"], "url": r["url"]}
        return {"term": term, "results": hits} | stats

    def get_paper(self, paper_id: str, section: str | None = None) -> dict:
        e = self.engine
        pid = e.resolve(paper_id)
        if pid is None:
            raise ToolError(f"paper not found in snapshot {e.run_id} ({e.build} build): {paper_id}")
        i = e.pidx[pid]
        rec = e.record(pid) | {"abstract": e.abstracts[i], "authors": e.rows[i]["authors"],
                               "n_refs_in_corpus": int(e.graph.out_deg[i]), "n_cited_by_in_corpus": int(e.graph.in_deg[i])}
        ft = e.fulltext(pid)
        body = ft.filter(ft["section_type"].is_in(["abstract", "body", "appendix"]) & (ft["kind"] == "paragraph"))
        secs = []
        for (stype, sec), g in body.group_by(["section_type", "section"], maintain_order=True):
            secs.append({"section": sec or ("Abstract" if stype == "abstract" else ""), "type": stype, "paragraphs": g.height,
                         "chars": int(g["text"].str.len_chars().sum())})
        rec["sections"] = secs
        rec["has_fulltext"] = body.height > 0
        if section:
            want = section.strip().lower()
            sel = [s for s in secs if s["section"].lower() == want] or [s for s in secs if s["section"].lower().startswith(want)] \
                or [s for s in secs if want in s["section"].lower()]
            if not sel:
                raise ToolError(f"section {section!r} not found; available: {[s['section'] for s in secs][:40]}")
            name = sel[0]["section"]
            part = body.filter(body["section"].fill_null("Abstract" if sel[0]["type"] == "abstract" else "") == name) if name != "Abstract" \
                else body.filter(body["section_type"] == "abstract")
            rec["section"] = name
            rec["text"] = "\n\n".join(part["text"].to_list())
            rec["passage_ids"] = part["passage_id"].to_list()
        return rec

    def get_citation_neighbors(self, paper_id: str, direction: str = "refs", intent: str | None = None, k: int = 50) -> dict:
        e = self.engine
        pid = e.resolve(paper_id)
        if pid is None:
            raise ToolError(f"paper not found in snapshot {e.run_id} ({e.build} build): {paper_id}")
        if direction not in ("refs", "cited_by"):
            raise ToolError("direction must be refs or cited_by")
        if intent is not None and not e.has_intent:
            raise ToolError("this deployment has no citation-intent model; call again without `intent`")
        nb = e.neighbors(pid, direction)
        thr = e.intent_threshold
        ctx = e.contexts()
        if direction == "refs":
            c = ctx.filter((ctx["citing_paper_id"] == pid) & ctx["cited_paper_id"].is_in([d for d, _ in nb]))
            cmap = dict(zip(c["cited_paper_id"].to_list(), zip(c["contexts"].to_list(), c["n_mentions"].to_list())))
        else:
            c = ctx.filter((ctx["cited_paper_id"] == pid) & ctx["citing_paper_id"].is_in([d for d, _ in nb]))
            cmap = dict(zip(c["citing_paper_id"].to_list(), zip(c["contexts"].to_list(), c["n_mentions"].to_list())))
        rows = [(d, p, edge_intent_label(p, d in cmap, thr)) for d, p in nb]
        if intent == "baseline":
            rows = [r for r in rows if r[2] == "baseline"]
        elif intent == "other":
            rows = [r for r in rows if r[2] != "baseline"]
        rows.sort(key=lambda x: -(x[1] or 0))
        total = len(rows)
        rows = rows[: max(1, min(int(k), 500))]
        results = []
        for d, p, label in rows:
            r = e.record(d)
            cx = cmap.get(d)
            r |= {"p_baseline": None if p is None else round(p, 3), "intent": label,
                  "mentions": cx[1] if cx else 0, "context": cx[0] if cx else None, "snapshot": e.run_id}
            results.append(r)
        return {"paper": e.record(pid), "direction": direction, "intent": intent, "intent_threshold": thr, "total": total,
                "results": results}

    def get_research_profile(self, paper_id: str) -> dict:
        e = self.engine
        pid = e.resolve(paper_id)
        if pid is None:
            raise ToolError(f"paper not found: {paper_id}")
        i = e.pidx[pid]
        a, b = e.chunk_range[i]
        passages = [{"passage_id": None, "section": "Abstract", "text": e.abstracts[i]}] if e.abstracts[i] else []
        passages += [{"passage_id": e.passages.id(j), "section": e.passages.section(j), "text": e.passages.text(j)} for j in range(a, b)]
        sel = _select_profile_passages(passages)
        return {"paper": e.record(pid), "passages": sel, "has_fulltext": bool(b > a),
                "note": "summarize problem, method, assumptions, findings, limitations from these passages, citing passage_id"}


def _clip(t: str, n: int) -> str:
    return t if len(t) <= n else t[: n].rsplit(" ", 1)[0] + " …"


def _select_profile_passages(ps: list[dict], budget: int = 14_000) -> list[dict]:
    """Abstract, the start of the introduction, method-like sections, and the conclusion, in document order."""
    import re as _re

    def kind(sec: str | None) -> int:
        s = (sec or "").lower()
        if s == "abstract":
            return 0
        if _re.search(r"conclu|discussion|limitation|summary", s):
            return 1
        if _re.search(r"intro", s):
            return 2
        if _re.search(r"method|approach|model|framework|propos|algorithm|setting|problem|preliminar", s):
            return 3
        if _re.search(r"experiment|result|evaluation", s):
            return 4
        return 5

    order = sorted(range(len(ps)), key=lambda j: (kind(ps[j]["section"]), j))
    chosen, used = set(), 0
    for j in order:
        n = len(ps[j]["text"])
        if used + n > budget:
            continue
        chosen.add(j)
        used += n
    return [ps[j] for j in sorted(chosen)]
