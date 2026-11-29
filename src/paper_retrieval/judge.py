"""LLM judge and research profiles.

Endpoint: OpenAI-compatible (vLLM on the LLM host over an SSH tunnel; PR_LLM_* in .env). Thinking is off and
temperature 0. Every quote the model returns is checked against the text it was given; a quote that is not a
substring (after whitespace normalization) is dropped and `quote_verified` is false.
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RELATIONS = ("same_problem", "same_method", "baseline", "lineage", "contradicts", "background", "unrelated")
RELATION_HELP = {
    "any": "any kind of relevance",
    "same_problem": "papers that address the same research problem (possibly with a different method)",
    "same_method": "papers that use or propose the same method or technique (possibly for a different problem)",
    "baseline": "papers that serve as baselines, direct comparisons, or core prior work to build on",
    "lineage": "predecessor or follow-up work in the same line of research",
    "contradicts": "papers whose findings or claims contradict or challenge the query",
}

JUDGE_PROMPT = """You are an expert in machine learning research helping a researcher find papers.

The researcher's request:
<<<{question}>>>
Requested relation: {relation} ({relation_help}).

Candidate paper:
Title: {title} ({venue} {year})
Abstract: {abstract}
Passage from the paper ({section}): {passage}

Judge the candidate against the request, using only the text above.
- relevance: 2 = directly answers the request; 1 = related but not what was asked; 0 = not relevant.
- relation: how the candidate relates to the request, one of: same_problem, same_method, baseline, lineage, contradicts, background, unrelated.
- matches: which aspects of the request the candidate shares: "problem", "method", "setup" (data / experimental setting).
- quote: one short exact quote (at most 30 words) copied verbatim from the candidate text above that supports your judgment.
- rationale: one sentence.
- confidence: 0.0 to 1.0.

Answer with JSON only:
{{"relevance": 0|1|2, "relation": "...", "matches": ["..."], "quote": "...", "rationale": "...", "confidence": 0.0}}"""

PROFILE_PROMPT = """You are an expert in machine learning research. Below are numbered passages from one paper.

Title: {title} ({venue} {year})

{passages}

Write a research profile of this paper with these fields:
- problem: the research problem and why it matters
- method: the proposed approach
- assumptions: key assumptions or requirements of the method or setting
- findings: main results and claims
- limitations: stated or evident limitations

Each field is a list of 1-4 short items. Every item must cite the passage number it comes from (the [P#] label).
Use only the passages; if a field is not supported by them, give an empty list.

Answer with JSON only:
{{"problem": [{{"text": "...", "passage": "P1"}}], "method": [...], "assumptions": [...], "findings": [...], "limitations": [...]}}"""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


class LLM:
    """OpenAI-compatible client. PR_LLM_BASE_URL may list several replicas of the same model, comma-separated:
    `json_call` spreads calls round-robin; `pinned(i)` gives a client bound to one replica (multi-turn agents, so the
    server's prefix cache is reused across turns)."""

    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None, timeout: float = 300):
        import itertools
        import threading

        from openai import OpenAI

        self.base_url = base_url or os.environ["PR_LLM_BASE_URL"]
        self.model = model or os.environ["PR_LLM_MODEL"]
        key = api_key or os.environ.get("PR_LLM_API_KEY", "EMPTY")
        # "gcloud": a Google Cloud access token from the local application-default credentials (Vertex AI's
        # OpenAI-compatible endpoint); tokens last an hour, so they are refreshed every 45 minutes
        self._gcloud = key == "gcloud"
        self._token_at = 0.0
        self.clients = [OpenAI(base_url=u.strip(), api_key=self._gcloud_token() if self._gcloud else key, timeout=timeout)
                        for u in self.base_url.split(",") if u.strip()]
        self.client = self.clients[0]
        self._rr = itertools.cycle(range(len(self.clients)))
        self._rr_lock = threading.Lock()

    def _gcloud_token(self) -> str:
        import subprocess

        self._token_at = time.time()
        return subprocess.run(["gcloud", "auth", "application-default", "print-access-token"], capture_output=True,
                              text=True, check=True).stdout.strip()

    def _refresh(self) -> None:
        if self._gcloud and time.time() - self._token_at > 45 * 60:
            tok = self._gcloud_token()
            for c in self.clients:
                c.api_key = tok

    def _next(self):
        with self._rr_lock:
            self._refresh()
            return self.clients[next(self._rr)]

    def pinned(self, i: int) -> "LLM":
        other = object.__new__(LLM)
        other.__dict__ = dict(self.__dict__)
        other.client = self.clients[i % len(self.clients)]
        other.clients = [other.client]
        import itertools
        import threading

        other._rr, other._rr_lock = itertools.cycle([0]), threading.Lock()
        return other

    def available(self) -> bool:
        try:
            for c in self.clients:
                c.models.list()
            return True
        except Exception:  # noqa: BLE001
            return False

    def json_call(self, prompt: str, max_tokens: int = 500) -> tuple[dict | None, dict]:
        """One chat call expecting a JSON object. Returns (parsed or None, usage)."""
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        err = ""
        for attempt in range(3):
            try:
                kw = {}
                budget = max_tokens
                if "qwen3" in self.model.lower():
                    kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                if "gemini" in self.model.lower():  # thinking tokens count against max_tokens: keep them low, add room
                    kw["reasoning_effort"] = "low"
                    budget = max_tokens + 2048
                r = self._next().chat.completions.create(model=self.model, messages=[{"role": "user", "content": prompt}],
                                                        temperature=0.0, max_tokens=budget, **kw)
                if r.usage:
                    usage["prompt_tokens"] += r.usage.prompt_tokens
                    usage["completion_tokens"] += r.usage.completion_tokens
                text = r.choices[0].message.content or ""
                m = re.search(r"\{.*\}", text, re.S)
                if m:
                    return json.loads(m.group(0)), usage
                err = "no JSON in answer"
            except Exception as e:  # noqa: BLE001
                err = repr(e)
                time.sleep(1 + attempt)
        return None, usage | {"error": err}


def judge_candidates(llm: LLM, question: str, relation: str, cands: list[dict], workers: int = 24) -> tuple[list[dict | None], dict]:
    """cands: dicts with title, venue, year, abstract, section, passage. Returns per-candidate judgment and usage."""

    def one(c: dict):
        prompt = JUDGE_PROMPT.format(question=question[:4000], relation=relation, relation_help=RELATION_HELP.get(relation, relation),
                                     title=c["title"], venue=c["venue"], year=c["year"], abstract=(c.get("abstract") or "")[:2500],
                                     section=c.get("section") or "n/a", passage=(c.get("passage") or "")[:1500])
        d, usage = llm.json_call(prompt, max_tokens=300)
        if d is None:
            return None, usage
        source = _norm(" ".join([c["title"], c.get("abstract") or "", c.get("passage") or ""]))
        quote = (d.get("quote") or "").strip().strip('"')
        ok = bool(quote) and _norm(quote) in source
        try:
            rel = int(d.get("relevance"))
        except (TypeError, ValueError):
            rel = None
        relation_out = d.get("relation") if d.get("relation") in RELATIONS else None
        try:
            conf = max(0.0, min(1.0, float(d.get("confidence"))))
        except (TypeError, ValueError):
            conf = None
        return {"relevance": rel, "relation": relation_out,
                "matches": [m for m in (d.get("matches") or []) if m in ("problem", "method", "setup")],
                "confidence": conf, "rationale": d.get("rationale", ""),
                "quote": quote if ok else None, "quote_verified": ok}, usage

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, cands))
    usage = {"prompt_tokens": sum(u["prompt_tokens"] for _, u in res), "completion_tokens": sum(u["completion_tokens"] for _, u in res),
             "calls": len(res), "failures": sum(1 for j, _ in res if j is None)}
    return [j for j, _ in res], usage


def research_profile(llm: LLM, record: dict, passages: list[dict], cache_dir: Path) -> dict:
    """passages: [{passage_id, section, text}] chosen by the caller. Cached per (snapshot, paper, model)."""
    key = re.sub(r"[^\w.-]", "_", llm.model)
    path = cache_dir / record["snapshot"] / key / f"{record['paper_id']}.json"
    if path.exists():
        return json.loads(path.read_text()) | {"cached": True}
    labelled, budget = [], 14_000
    for i, p in enumerate(passages):
        t = f"[P{i + 1}] ({p.get('section') or 'n/a'}) {p['text']}"
        if budget - len(t) < 0:
            break
        budget -= len(t)
        labelled.append((f"P{i + 1}", p, t))
    prompt = PROFILE_PROMPT.format(title=record["title"], venue=record["venue"], year=record["year"],
                                   passages="\n\n".join(t for _, _, t in labelled))
    d, usage = llm.json_call(prompt, max_tokens=1500)
    by_label = {lab: p for lab, p, _ in labelled}
    out = {"paper_id": record["paper_id"], "title": record["title"], "snapshot": record["snapshot"], "model": llm.model}
    for f in ("problem", "method", "assumptions", "findings", "limitations"):
        items = []
        for it in (d or {}).get(f) or []:
            if not isinstance(it, dict):
                continue
            p = by_label.get(str(it.get("passage", "")).strip("[] "))
            items.append({"text": it.get("text", ""), "passage_id": p.get("passage_id") if p else None,
                          "section": p.get("section") if p else None})
        out[f] = items
    out["passages_used"] = [{"label": lab, "passage_id": p.get("passage_id"), "section": p.get("section")} for lab, p, _ in labelled]
    out["usage"] = usage
    if d is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    else:
        out["error"] = usage.get("error", "LLM call failed")
    return out | {"cached": False}
