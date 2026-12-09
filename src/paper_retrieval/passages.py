"""`passages`: split every paper's full text into passage units with citation-marker positions.

Inputs (read-only):
- `snapshots/<run_id>/papers.parquet` and `edges.parquet` (from `snapshot`)
- the GROBID TEI (or Nougat markdown) files the snapshot points to, under the pipeline's `run/data/`

Outputs in `snapshots/<run_id>/`:
- `passages.parquet`: one row per unit (abstract paragraph, body paragraph, figure/table caption,
  footnote), in document order, with section labels and citation markers.
- `passages_papers.parquet`: one row per paper: parse status and unit counts.
- `passages_manifest.json`.

Units are TEI paragraphs, not final retrieval chunks: chunking (paragraphs vs fixed windows) is
decided in V1 by evaluation and is derived from these units, so the TEI is parsed only once.

Citation targets. The pipeline's reference targets (`edges.parquet` `ref_target`) are NOT the TEI
`xml:id`s: masterset-toolkit drops some bibliography entries and renumbers the rest `b0, b1, ...`.
Since toolkit d92018a each reference also carries its TEI id (`edges.parquet` `ref_tei_id`), and a
paper whose edges have it maps each in-text marker `#bN` straight to the in-corpus paper id
(`target_map = "tei_id"`). Older runs have no TEI id; `bibl_renumbering` reproduces the renumbering
of toolkit ef44b16 for them (`target_map = "renumbering"`). It must not be used on d92018a output,
whose filter differs (year-less entries kept, IJCAI stubs merged): markers would point at the wrong
paper. With `tei_id`, an entry the toolkit kept but did not match is indistinguishable from one it
dropped, so `n_bibl_kept` and `n_markers_dropped_bibl` are null and `ref_target` is set only for
in-corpus markers.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import polars as pl

from .config import Settings
from .manifest import code_version, sha256_file, utc_now

log = logging.getLogger(__name__)

TEI = "{http://www.tei-c.org/ns/1.0}"
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
_YEAR_RE = re.compile(r"((?:19|20)\d{2})")
_WS_RE = re.compile(r"\s+")

# Section labels (column `section_type`).
ABSTRACT, BODY, APPENDIX, CHECKLIST, BACKMATTER = (
    "abstract",
    "body",
    "appendix",
    "checklist",
    "backmatter",
)
# Unit kinds (column `kind`).
PARAGRAPH, CAPTION, FOOTNOTE = "paragraph", "caption", "footnote"

# Body heads that start an appendix. Stricter than the toolkit's `^(Appendix|A\.|...|F\.)` regex,
# which also fires on heads like "A. Smith's lemma"; a single capital letter counts only when
# it stands alone or is followed by a section number.
_APPENDIX_HEAD_RE = re.compile(r"^\s*(appendix|appendices|supplementary material)\b", re.I)
_APPENDIX_N_RE = re.compile(r"^[A-Z](?:\.\d+)*\.?$")
# Appendix letters GROBID leaves in the head text instead of `n`: "A.1 Setup", "B. Proofs" are
# unambiguous; "A Derivation ..." / "A INSTANCES ..." only once the main paper has ended (else
# "A Simple Baseline" would match).
_APPENDIX_TEXT_STRICT_RE = re.compile(r"^[A-H](?:\.\d+)+\.?\s|^[A-H]\.\s+\S")
_APPENDIX_TEXT_LOOSE_RE = re.compile(r"^[A-H]\s+[A-Z]")
_END_OF_PAPER_HEAD_RE = re.compile(
    r"(conclusion|concluding|discussion|summary|future work|acknowledg|limitation|broader impact|"
    r"impact statement|ethic|reproducibility|references)",
    re.I,
)
# Unnumbered statements after the conclusion are sections of their own, not subsections of it.
_STATEMENT_HEAD_RE = re.compile(
    r"^(impact statement|broader impacts?( statement)?|ethics( statement)?|ethical considerations|"
    r"ethics and broader impact|limitations?|reproducibility( statement)?|author contributions?|"
    r"societal impact|conclusions?|concluding remarks)\b",
    re.I,
)
_ACK_HEAD_RE = re.compile(r"^acknowledg", re.I)
_CHECKLIST_HEAD_RE = re.compile(r"\bchecklist\b", re.I)
# Checklist boilerplate (NeurIPS paper checklist and similar). GROBID scatters checklist text over
# numbered heads ("11. Safeguards") and back matter, so it is detected by content, per unit and per div.
_CHECKLIST_UNIT_RES = [
    re.compile(r"^Answer\s*:\s*\[?\s*(Yes|No|NA|N/A)\b", re.I),
    re.compile(r"^(Justification|Guidelines)\s*:"),
    re.compile(r"\bThe answer NA means\b"),
    re.compile(r"^(?:NeurIPS )?Paper Checklist$", re.I),
    # ACL Responsible NLP checklist items ("D4. Was the data collection ...") and empty answers
    re.compile(r"^[A-E]\d{1,2}\.\s*(Did you|Was the|Were the|Is the|Are the|Have you|If you)\b"),
    re.compile(r"^Left blank\.$"),
    re.compile(
        r"\bQuestion\s*:\s*(Does|Do|Is|Are|Did|Have|Has|If|For|Were)\b.{0,60}?"
        r"\b(the paper|the authors|the research|the creators|the submission|new assets)\b"
    ),
]
_CHECKLIST_ITEM_HEAD_RE = re.compile(
    r"^(?:\d+\.?\s*)?(claims|limitations|theory assumptions and proofs|experimental result reproducibility|"
    r"open access to data and code|experimental setting/details|experiment statistical significance|"
    r"experiments compute resources|code of ethics|broader impacts|safeguards|licenses for existing assets|"
    r"new assets|crowdsourcing and research with human subjects|institutional review board|"
    r"declaration of llm usage)\b",
    re.I,
)
_APPENDIX_LABEL_RE = re.compile(r"^(?:figure|fig\.|table|algorithm|listing)\s*[A-Z]\.?\d", re.I)
_BACK_SKIP_TYPES = {"references"}
_BACK_MATTER_TYPES = {"acknowledgement", "acknowledgment", "funding", "availability", "annex-statement"}

_SCHEMA_CITATION = pl.Struct(
    {
        "start": pl.Int32,
        "end": pl.Int32,
        "tei_target": pl.Utf8,  # GROBID's link (xml:id), null when GROBID left the marker unlinked
        "resolved_by": pl.Utf8,  # target | stub | number | null (see process_paper)
        "bibl_id": pl.Utf8,  # bibliography entry (xml:id) after stub / number resolution
        "ref_target": pl.Utf8,  # pipeline target (edges.parquet ref_target) of bibl_id; with
        # target_map "tei_id" only for in-corpus markers
        "cited_paper_id": pl.Utf8,
    }
)
PASSAGE_SCHEMA = {
    "passage_id": pl.Utf8,
    "paper_id": pl.Utf8,
    "seq": pl.Int32,
    "kind": pl.Utf8,
    "section_type": pl.Utf8,
    "section": pl.Utf8,
    "subsection": pl.Utf8,
    "div_seq": pl.Int32,
    "n_formulas": pl.Int16,
    "text": pl.Utf8,
    "n_chars": pl.Int32,
    "citations": pl.List(_SCHEMA_CITATION),
}
PAPER_SCHEMA = {
    "paper_id": pl.Utf8,
    "source": pl.Utf8,
    "status": pl.Utf8,
    "error": pl.Utf8,
    "n_units": pl.Int32,
    "n_bibl": pl.Int32,
    "n_bibl_kept": pl.Int32,  # null with target_map "tei_id"
    "n_markers": pl.Int32,
    "n_markers_no_target": pl.Int32,
    "n_markers_dropped_bibl": pl.Int32,  # null with target_map "tei_id"
    "n_markers_in_corpus": pl.Int32,
    "n_markers_in_corpus_by_target": pl.Int32,
    "n_markers_in_corpus_by_stub": pl.Int32,
    "n_markers_in_corpus_by_number": pl.Int32,
    "numeric_fallback": pl.Boolean,
    "target_map": pl.Utf8,  # tei_id | renumbering | null (Nougat, parse error)
    "n_edges": pl.Int32,
    "n_edges_seen_in_text": pl.Int32,
}


class PassagesError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Text with citation offsets
# ---------------------------------------------------------------------------


@dataclass
class _TextBuilder:
    """Concatenates text pieces with whitespace collapsed, recording citation spans."""

    parts: list[str] = field(default_factory=list)
    length: int = 0
    ends_with_space: bool = True  # true at start: drop leading whitespace
    citations: list[dict[str, Any]] = field(default_factory=list)
    n_formulas: int = 0

    def add(self, s: str | None) -> tuple[int, int]:
        if not s:
            return self.length, self.length
        s = _WS_RE.sub(" ", s)
        if self.ends_with_space and s.startswith(" "):
            s = s[1:]
        if not s:
            return self.length, self.length
        start = self.length
        self.parts.append(s)
        self.length += len(s)
        self.ends_with_space = s.endswith(" ")
        return start, self.length

    def add_citation(self, text: str, tei_target: str | None) -> None:
        text = _WS_RE.sub(" ", text).strip()
        if not text:
            text = "[?]"  # keep the marker position even when GROBID left the ref empty
        start, end = self.add(text)
        self.citations.append({"start": start, "end": end, "tei_target": tei_target})

    def text(self) -> tuple[str, list[dict[str, Any]]]:
        s = "".join(self.parts)
        stripped = s.rstrip()
        n = len(stripped)
        cits = [
            {**c, "start": min(c["start"], n), "end": min(c["end"], n)} for c in self.citations
        ]
        return stripped, cits


def _walk_inline(el: ET.Element, tb: _TextBuilder, *, top: bool = True) -> None:
    """Append an element's text to `tb`; `<ref type="bibr">` becomes a citation span."""
    if top:
        tb.add(el.text)
    for child in el:
        tag = child.tag
        if tag == f"{TEI}ref" and child.get("type") == "bibr":
            target = child.get("target") or ""
            tei_target = target[1:] if target.startswith("#") else None
            tb.add_citation("".join(child.itertext()), tei_target)
        else:
            if tag == f"{TEI}formula":
                tb.n_formulas += 1
            tb.add(child.text)
            _walk_inline(child, tb, top=False)
        tb.add(child.tail)


# ---------------------------------------------------------------------------
# Bibliography: TEI ids -> pipeline targets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BiblEntry:
    xml_id: str
    title: str
    year: str | None
    surnames: frozenset[str]
    has_author_text: bool  # toolkit test: `.//author/persName/surname/text()` is non-empty
    has_analytic: bool


def bibl_entries(root: ET.Element) -> list[BiblEntry]:
    """Every `listBibl/biblStruct` with an `xml:id`, in document order, parsed like the toolkit
    (`grobid_utils.parse_bibl_structs`): first `title[@type=main]` (else first title) `.text`; year
    from the first `<date>`'s `when`, else its text."""
    out: list[BiblEntry] = []
    for lb in root.iter(f"{TEI}listBibl"):
        for b in lb.findall(f"{TEI}biblStruct"):
            bid = b.get(XML_ID)
            if not bid:
                continue
            t = b.find(f".//{TEI}title[@type='main']")
            if t is None:
                t = b.find(f".//{TEI}title")
            title = t.text.strip() if (t is not None and t.text) else ""
            year = None
            d = b.find(f".//{TEI}date")
            if d is not None:
                m = _YEAR_RE.search(d.get("when", "") or "")
                if not m and d.text:
                    m = _YEAR_RE.search(d.text)
                year = m.group(1) if m else None
            sn_els = b.findall(f".//{TEI}author/{TEI}persName/{TEI}surname")
            surnames = frozenset((x.text or "").strip().lower() for x in sn_els if (x.text or "").strip())
            has_author_text = any(x.text is not None for x in sn_els)
            out.append(
                BiblEntry(bid, title, year, surnames, has_author_text, b.find(f"{TEI}analytic") is not None)
            )
    return out


def bibl_renumbering(root: ET.Element | list[BiblEntry]) -> tuple[dict[str, str], int]:
    """Map TEI `xml:id` -> pipeline target (`b0`, `b1`, ...) exactly as masterset-toolkit does.

    Kept entries: title longer than 3 characters or at least one author surname
    (`grobid_utils.get_valid_bibl_ids`), and a year (`parse_bibl_structs`); then renumbered in
    document order (`extractor._filter_null_years`).
    Returns the mapping and the total number of `biblStruct`s with an id.
    """
    entries = bibl_entries(root) if isinstance(root, ET.Element) else root
    kept = [
        e.xml_id
        for e in entries
        if ((e.title and len(e.title) > 3) or e.has_author_text) and e.year is not None
    ]
    return {bid: f"b{i}" for i, bid in enumerate(kept)}, len(entries)


def stub_aliases(entries: list[BiblEntry]) -> dict[str, str]:
    """GROBID sometimes splits one reference into a stub (no `<analytic>`, empty title, a surname
    and a year) followed by the full entry; in-text markers then point at the stub, while the
    pipeline matches the full entry to the corpus. Common in IJCAI (author-year style).
    Returns stub id -> full entry id when the next entry has a title, the same year, and all of the
    stub's surnames."""
    aliases: dict[str, str] = {}
    for a, b in zip(entries, entries[1:]):
        if (
            not a.title
            and not a.has_analytic
            and a.year
            and a.surnames
            and b.title
            and b.year == a.year
            and a.surnames <= b.surnames
        ):
            aliases[a.xml_id] = b.xml_id
    return aliases


_INT_RE = re.compile(r"(?<![\d.])\d{1,3}(?![\d.])")


def _single_number(text: str) -> int | None:
    nums = _INT_RE.findall(text)
    return int(nums[0]) if len(nums) == 1 else None


def numeric_marker_map(
    entries: list[BiblEntry], linked: list[tuple[str, str]], *, min_checks: int = 5, min_agree: float = 0.9
) -> list[str] | None:
    """For numeric citation styles, GROBID leaves many markers ("[41]", "53]") without a target.
    If this paper's linked markers show that "[k]" is the k-th bibliography entry (at least
    `min_checks` single-number markers, `min_agree` of them consistent), return the entry ids by
    position so unlinked single-number markers can be resolved; otherwise None.
    `linked` is (marker text, tei target) for markers that have a target."""
    ids = [e.xml_id for e in entries]
    checks = agree = 0
    for text, target in linked:
        k = _single_number(text)
        if k is None:
            continue
        checks += 1
        agree += 1 <= k <= len(ids) and ids[k - 1] == target
    if checks >= min_checks and agree >= min_agree * checks:
        return ids
    return None


# ---------------------------------------------------------------------------
# TEI -> units
# ---------------------------------------------------------------------------


def _head_parts(div: ET.Element) -> tuple[str, str]:
    head = div.find(f"{TEI}head")
    if head is None:
        return "", ""
    n = (head.get("n") or "").strip()
    text = _WS_RE.sub(" ", "".join(head.itertext())).strip()
    return n, text


def _is_main_n(n: str) -> bool:
    return bool(re.fullmatch(r"\d+", n.rstrip(".")))


def _join_head(n: str, text: str) -> str:
    return f"{n} {text}".strip() if n else text


@dataclass
class _Unit:
    kind: str
    section_type: str
    section: str
    subsection: str
    div_seq: int
    text: str
    citations: list[dict[str, Any]]
    n_formulas: int = 0


def _paragraph_runs(div: ET.Element) -> Iterator[tuple[_TextBuilder, ET.Element | None]]:
    """Yield one text builder per paragraph run; a display `<formula>` between two `<p>` glues
    them into one unit (as the toolkit does). Also yields non-paragraph children separately."""
    tb: _TextBuilder | None = None
    last = ""
    for child in div:
        tag = child.tag
        if tag == f"{TEI}p":
            if tb is not None and last == "p":
                yield tb, None  # two consecutive paragraphs are two units
                tb = None
            if tb is None:
                tb = _TextBuilder()
            else:
                tb.add(" ")
            _walk_inline(child, tb)
            last = "p"
        elif tag == f"{TEI}formula":
            if tb is None:
                tb = _TextBuilder()
            else:
                tb.add(" ")
            tb.n_formulas += 1
            _walk_inline(child, tb)
            last = "formula"
        elif tag == f"{TEI}head":
            continue
        else:
            if tb is not None:
                yield tb, None
                tb = None
            last = ""
            yield _TextBuilder(), child  # figure / note inside a div: handled by caller
    if tb is not None:
        yield tb, None


def _caption_unit(fig: ET.Element) -> _TextBuilder:
    tb = _TextBuilder()
    for part in (fig.find(f"{TEI}head"), fig.find(f"{TEI}label"), fig.find(f"{TEI}figDesc")):
        if part is not None:
            tb.add(" ")
            _walk_inline(part, tb)
    return tb


def _is_checklist_text(text: str) -> bool:
    return any(r.search(text) for r in _CHECKLIST_UNIT_RES)


def _mark_checklist(units: list[_Unit], div_heads: dict[int, str]) -> None:
    """Relabel checklist boilerplate: every matching paragraph, and every paragraph of a div whose
    head is a checklist item name (with at least one matching paragraph) or whose paragraphs match
    at least 30% (and at least two)."""
    hits: dict[int, list[int]] = {}
    for u in units:
        if u.kind == PARAGRAPH and u.div_seq >= 0:
            h = hits.setdefault(u.div_seq, [0, 0])
            h[1] += 1
            if _is_checklist_text(u.text):
                h[0] += 1
                u.section_type = CHECKLIST
    for d, (k, n) in hits.items():
        if k and (_CHECKLIST_ITEM_HEAD_RE.match(div_heads.get(d, "")) or (k >= 2 and k >= 0.3 * n)):
            for u in units:
                if u.div_seq == d and u.kind == PARAGRAPH:
                    u.section_type = CHECKLIST


def parse_tei(root: ET.Element) -> tuple[list[_Unit], dict[str, Any]]:
    """Split one TEI document into units. Pure function of the XML tree (unit-tested)."""
    units: list[_Unit] = []
    div_heads: dict[int, str] = {}

    def emit(tb: _TextBuilder, kind: str, stype: str, section: str, sub: str, div_seq: int) -> None:
        text, cits = tb.text()
        if text:
            units.append(_Unit(kind, stype, section, sub, div_seq, text, cits, tb.n_formulas))

    # Abstract (teiHeader/profileDesc/abstract), possibly with its own divs.
    abstract = root.find(f".//{TEI}profileDesc/{TEI}abstract")
    if abstract is not None:
        ps = list(abstract.iter(f"{TEI}p"))
        for p in ps:
            tb = _TextBuilder()
            _walk_inline(p, tb)
            emit(tb, PARAGRAPH, ABSTRACT, "Abstract", "", -1)

    div_seq = 0
    body = root.find(f".//{TEI}text/{TEI}body")
    if body is not None:
        # Main-section tracking follows the toolkit: numbered top-level heads ("3", "3.") start a
        # main section; "3.1" or unnumbered heads are subsections of the current one. Papers with
        # no numbered head at all (e.g. AAAI) use each head as its own section.
        divs = [c for c in body if c.tag == f"{TEI}div"]
        any_numbered = any(_is_main_n(_head_parts(d)[0]) for d in divs)
        current_main, current_major = "", ""
        stype = BODY
        past_end = False  # a conclusion / acknowledgements / limitations head has been seen
        for child in body:
            if child.tag == f"{TEI}div":
                n, text = _head_parts(child)
                full = _join_head(n, text)
                div_heads[div_seq] = text
                major = n.split(".")[0] if n else ""
                appendix_head = bool(
                    _APPENDIX_HEAD_RE.match(text)
                    or (n and _APPENDIX_N_RE.match(n))
                    or (not n and _APPENDIX_TEXT_STRICT_RE.match(text))
                    or (not n and past_end and _APPENDIX_TEXT_LOOSE_RE.match(text))
                )
                div_type = stype
                # Checklist and appendix are sticky: every later body div stays in them.
                if stype != CHECKLIST and _CHECKLIST_HEAD_RE.search(text):
                    stype, current_main = CHECKLIST, full
                    div_type = stype
                elif stype != CHECKLIST and appendix_head:
                    # "Appendix ...", "A", "B." start an appendix main section; "A.1" is a sub.
                    sub_letter = re.match(r"^[A-H]\.\d", n or text)
                    if stype != APPENDIX or _APPENDIX_HEAD_RE.match(text) or not sub_letter:
                        current_main = full
                    stype = div_type = APPENDIX
                elif stype == BODY and _ACK_HEAD_RE.match(text):
                    current_main, div_type = full, BACKMATTER  # numbered acknowledgements in body
                elif stype == BODY and not n and _STATEMENT_HEAD_RE.match(text):
                    current_main = full
                elif stype == BODY and (
                    _is_main_n(n)
                    or not any_numbered
                    or not current_main
                    # "2.1" after "1 Introduction": GROBID lost the "2" head; do not file it under 1.
                    or (major.isdigit() and current_major and major != current_major)
                ):
                    current_main = full or current_main or ("Introduction" if div_seq == 0 else "")
                    current_major = major if major.isdigit() else current_major
                elif stype != BODY and _is_main_n(n):
                    current_main = full
                if _is_main_n(n):
                    current_major = major
                if _END_OF_PAPER_HEAD_RE.search(text) and (_is_main_n(n) or not n):
                    past_end = True
                sub = full if full != current_main else ""
                for tb, other in _paragraph_runs(child):
                    if other is None:
                        emit(tb, PARAGRAPH, div_type, current_main, sub, div_seq)
                    elif other.tag == f"{TEI}figure":
                        emit(_caption_unit(other), CAPTION, div_type, current_main, sub, div_seq)
                    elif other.tag == f"{TEI}note":
                        tb2 = _TextBuilder()
                        _walk_inline(other, tb2)
                        emit(tb2, FOOTNOTE, div_type, current_main, sub, div_seq)
                div_seq += 1
            # GROBID collects figures, tables and footnotes at the end of <body>, so their section is
            # unknown (empty, div_seq -1); a label like "Figure A1" / "Table B.2" marks the appendix.
            elif child.tag == f"{TEI}figure":
                tb = _caption_unit(child)
                label = "".join(tb.parts).strip()
                emit(tb, CAPTION, APPENDIX if _APPENDIX_LABEL_RE.match(label) else BODY, "", "", -1)
            elif child.tag == f"{TEI}note":
                tb = _TextBuilder()
                _walk_inline(child, tb)
                emit(tb, FOOTNOTE, BODY, "", "", -1)

    back = root.find(f".//{TEI}text/{TEI}back")
    if back is not None:
        # GROBID wraps back matter as <div type="annex|acknowledgement|references|..."> around
        # leaf divs; the type is on the outer div.
        leaves: list[tuple[str, ET.Element]] = []
        for top in back.findall(f"{TEI}div"):
            ttype = (top.get("type") or "").lower()
            for div in top.iter(f"{TEI}div"):
                if not any(c.tag == f"{TEI}div" for c in div):
                    leaves.append(((div.get("type") or ttype).lower(), div))
        for dtype, div in leaves:
            if dtype in _BACK_SKIP_TYPES or div.find(f".//{TEI}listBibl") is not None:
                continue
            n, text = _head_parts(div)
            div_heads[div_seq] = text
            stype = BACKMATTER if dtype in _BACK_MATTER_TYPES else APPENDIX
            if stype == APPENDIX and _CHECKLIST_HEAD_RE.search(text):
                stype = CHECKLIST
            section = _join_head(n, text) or {"acknowledgement": "Acknowledgments"}.get(dtype, "Appendix")
            for tb, other in _paragraph_runs(div):
                if other is None:
                    emit(tb, PARAGRAPH, stype, section, "", div_seq)
                elif other.tag == f"{TEI}figure":
                    emit(_caption_unit(other), CAPTION, stype, section, "", div_seq)
                elif other.tag == f"{TEI}note":
                    tb2 = _TextBuilder()
                    _walk_inline(other, tb2)
                    emit(tb2, FOOTNOTE, stype, section, "", div_seq)
            div_seq += 1

    _mark_checklist(units, div_heads)
    return units, {}


# ---------------------------------------------------------------------------
# Nougat markdown -> units (74 papers without TEI; no citation markers)
# ---------------------------------------------------------------------------

_MD_HEAD_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_MD_REFS_RE = re.compile(r"^(references|bibliography|reference)\s*$", re.I)


def parse_nougat(text: str) -> list[_Unit]:
    units: list[_Unit] = []
    section, stype, skip, div_seq, seen_head = "", BODY, False, -1, False
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        m = _MD_HEAD_RE.match(block.splitlines()[0])
        if m:
            head = m.group(2).strip().strip("*").strip()
            rest = "\n".join(block.splitlines()[1:]).strip()
            if not seen_head and not units and m.group(1) == "#":
                continue  # paper title; the author block after it is front matter too
            seen_head = True
            skip = bool(_MD_REFS_RE.match(head))
            if re.match(r"^abstract$", head, re.I):
                stype, section = ABSTRACT, "Abstract"
            elif _CHECKLIST_HEAD_RE.search(head):
                stype, section = CHECKLIST, head
            elif _APPENDIX_HEAD_RE.match(head) or re.match(r"^[A-Z](\.\d+)*\.?\s", head):
                stype, section = APPENDIX, head
            elif re.match(r"^acknowledg", head, re.I):
                stype, section = BACKMATTER, head
            else:
                stype = BODY if stype in (BODY, ABSTRACT) else stype
                section = head
            div_seq += 1
            if not rest:
                continue
            block = rest
        if skip or not seen_head:
            continue  # front matter before the first head (title, authors) or the references
        tb = _TextBuilder()
        tb.add(block)
        t, _ = tb.text()
        if t:
            units.append(_Unit(PARAGRAPH, stype, section, "", max(div_seq, 0), t, []))
    return units


# ---------------------------------------------------------------------------
# One paper
# ---------------------------------------------------------------------------


def process_paper(
    paper_id: str,
    path: str,
    source: str,
    edges: dict[str, str],
    edges_by_tei: dict[str, tuple[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse one paper; `edges` maps pipeline target -> cited paper id for this paper,
    `edges_by_tei` TEI id -> (pipeline target, cited paper id) for its edges that carry one.
    A non-empty `edges_by_tei` is used instead of `bibl_renumbering` (module docstring)."""
    stats: dict[str, Any] = {k: 0 for k in PAPER_SCHEMA if k.startswith("n_")}
    stats.update(paper_id=paper_id, source=source, status="ok", error=None, n_edges=len(edges))
    stats["target_map"] = None
    try:
        if source == "grobid":
            root = ET.parse(path).getroot()
            units, _ = parse_tei(root)
            entries = bibl_entries(root)
            if edges_by_tei:
                renum, n_bibl = {}, len(entries)
                stats["n_bibl"], stats["n_bibl_kept"] = n_bibl, None
                stats["n_markers_dropped_bibl"] = None
                stats["target_map"] = "tei_id"
            else:
                renum, n_bibl = bibl_renumbering(entries)
                stats["n_bibl"], stats["n_bibl_kept"] = n_bibl, len(renum)
                stats["target_map"] = "renumbering"
        else:
            units = parse_nougat(Path(path).read_text(encoding="utf-8", errors="replace"))
            entries, renum = [], {}
    except (ET.ParseError, OSError, UnicodeDecodeError) as e:
        stats.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
        return [], stats

    # How each marker's bibliography entry is found (`resolved_by`):
    #   target: GROBID's own link; stub: link to a split stub entry, moved to the full entry;
    #   number: no link, but a single "[k]" in a paper whose linked markers confirm "[k]" = entry k.
    aliases = stub_aliases(entries)
    by_number = numeric_marker_map(
        entries,
        [(u.text[c["start"] : c["end"]], c["tei_target"]) for u in units for c in u.citations if c["tei_target"]],
    )
    stats["numeric_fallback"] = by_number is not None

    rows: list[dict[str, Any]] = []
    seen_targets: set[str] = set()
    for seq, u in enumerate(units):
        cits = []
        for c in u.citations:
            tei_t, how = c["tei_target"], None
            if tei_t is not None:
                how = "target"
                if tei_t in aliases:
                    tei_t, how = aliases[tei_t], "stub"
            elif by_number is not None:
                k = _single_number(u.text[c["start"] : c["end"]])
                if k is not None and 1 <= k <= len(by_number):
                    tei_t, how = by_number[k - 1], "number"
            if edges_by_tei:
                ref_t, cited = edges_by_tei.get(tei_t, (None, None)) if tei_t else (None, None)
            else:
                ref_t = renum.get(tei_t) if tei_t else None
                cited = edges.get(ref_t) if ref_t else None
            stats["n_markers"] += 1
            if c["tei_target"] is None:
                stats["n_markers_no_target"] += 1
            elif ref_t is None and not edges_by_tei:
                stats["n_markers_dropped_bibl"] += 1
            if cited:
                stats["n_markers_in_corpus"] += 1
                stats[f"n_markers_in_corpus_by_{how}"] += 1
                seen_targets.add(ref_t)
            cits.append(
                {
                    "start": c["start"],
                    "end": c["end"],
                    "tei_target": c["tei_target"],
                    "resolved_by": how,
                    "bibl_id": tei_t,
                    "ref_target": ref_t,
                    "cited_paper_id": cited,
                }
            )
        rows.append(
            {
                "passage_id": f"{paper_id}:{seq:04d}",
                "paper_id": paper_id,
                "seq": seq,
                "kind": u.kind,
                "section_type": u.section_type,
                "section": u.section,
                "subsection": u.subsection,
                "div_seq": u.div_seq,
                "n_formulas": min(u.n_formulas, 32767),
                "text": u.text,
                "n_chars": len(u.text),
                "citations": cits,
            }
        )
    stats["n_units"] = len(rows)
    stats["n_edges_seen_in_text"] = len(seen_targets)
    if not rows:
        stats["status"] = "empty"
    return rows, stats


def _process_batch(
    batch: list[tuple[str, str, str, dict[str, str], dict[str, tuple[str, str]]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    stats: list[dict[str, Any]] = []
    for paper_id, path, source, edges, edges_by_tei in batch:
        r, s = process_paper(paper_id, path, source, edges, edges_by_tei)
        rows.extend(r)
        stats.append(s)
    return rows, stats


# ---------------------------------------------------------------------------
# Whole snapshot (resumable, one part file per venue-year)
# ---------------------------------------------------------------------------


def _check_inputs(settings: Settings, run_id: str) -> dict[str, Any] | None:
    """With a pipeline (config.CorpusInputs.state_dir): no run in progress, and run_id is still its latest run.
    Without one, the toolkit's output files are taken to be the snapshot's."""
    lock, marker_path = settings.corpus.lock, settings.corpus.run_marker
    if lock is not None and lock.exists():
        raise PassagesError(f"{lock} exists; a pipeline run is in progress")
    if marker_path is None:
        return None
    marker = json.loads(marker_path.read_text()) if marker_path.exists() else None
    if not marker or marker.get("run_id") != run_id:
        # Full-text files are rewritten in place by later runs; they belong to run_id only while
        # it is still the latest finished run.
        raise PassagesError(
            f"latest pipeline run is {marker and marker.get('run_id')}, not {run_id}; "
            "the full-text files no longer match this snapshot"
        )
    return marker


def build_passages(
    settings: Settings,
    run_id: str,
    *,
    workers: int = 16,
    limit_per_shard: int | None = None,
    only: list[str] | None = None,
    out_name: str = "passages",
    force: bool = False,
) -> Path:
    """Build `passages.parquet` for one snapshot. Re-running resumes from finished shards."""
    t0 = time.monotonic()
    snap = settings.snapshot_dir(run_id)
    if not (snap / "papers.parquet").exists():
        raise PassagesError(f"no snapshot at {snap}; run `snapshot` first")
    out_path = snap / f"{out_name}.parquet"
    if out_path.exists() and not force:
        raise PassagesError(f"{out_path} exists; pass --force to rebuild it")
    marker = _check_inputs(settings, run_id)
    snap_manifest = json.loads((snap / "manifest.json").read_text())

    papers = pl.read_parquet(
        snap / "papers.parquet",
        columns=["paper_id", "venue", "year", "fulltext_path", "fulltext_source"],
    ).sort("fulltext_path")
    if only:
        papers = papers.filter(
            pl.concat_str("venue", pl.lit("_"), pl.col("year").cast(pl.Utf8)).is_in(only)
        )
    edge_cols = ["citing_paper_id", "ref_target", "ref_tei_id", "cited_paper_id"]
    if "ref_tei_id" not in pl.read_parquet_schema(snap / "edges.parquet"):  # snapshot before toolkit d92018a support
        edge_cols.remove("ref_tei_id")
    edges = pl.read_parquet(snap / "edges.parquet", columns=edge_cols)
    if "ref_tei_id" not in edges.columns:
        edges = edges.with_columns(ref_tei_id=pl.lit(None, dtype=pl.Utf8))
    edge_map: dict[str, dict[str, str]] = {}
    tei_map: dict[str, dict[str, tuple[str, str]]] = {}
    for citing, target, tei_id, cited in edges.select(
        "citing_paper_id", "ref_target", "ref_tei_id", "cited_paper_id"
    ).iter_rows():
        edge_map.setdefault(citing, {})[target] = cited
        if tei_id is not None:
            tei_map.setdefault(citing, {})[tei_id] = (target, cited)
    del edges

    parts_dir = snap / f"_{out_name}_parts"
    parts_dir.mkdir(exist_ok=True)
    root = settings.corpus.require("fulltext_root")
    shards = papers.partition_by(["venue", "year"], as_dict=True, maintain_order=True)
    log.info("%d papers in %d venue-year shards; workers=%d", papers.height, len(shards), workers)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (venue, year), shard in sorted(shards.items()):
            name = f"{venue}_{year}"
            part = parts_dir / f"{name}.parquet"
            part_stats = parts_dir / f"{name}.papers.parquet"
            if part.exists() and part_stats.exists():
                continue
            if limit_per_shard:
                shard = shard.head(limit_per_shard)
            tasks = [
                (pid, str(root / p), src, edge_map.get(pid, {}), tei_map.get(pid, {}))
                for pid, p, src in shard.select("paper_id", "fulltext_path", "fulltext_source").iter_rows()
            ]
            batches = [tasks[i : i + 64] for i in range(0, len(tasks), 64)]
            rows: list[dict[str, Any]] = []
            stats: list[dict[str, Any]] = []
            t1 = time.monotonic()
            for r, s in pool.map(_process_batch, batches):
                rows.extend(r)
                stats.extend(s)
            tmp = part.with_suffix(".tmp")
            pl.DataFrame(rows, schema=PASSAGE_SCHEMA).write_parquet(tmp, compression="zstd")
            tmp.rename(part)
            tmp = part_stats.with_suffix(".tmp")
            pl.DataFrame(stats, schema=PAPER_SCHEMA).write_parquet(tmp, compression="zstd")
            tmp.rename(part_stats)
            log.info("%s: %d papers, %d units, %.0fs", name, len(stats), len(rows), time.monotonic() - t1)

    _check_inputs(settings, run_id)  # the files read must still belong to run_id

    # --- combine ----------------------------------------------------------------
    part_files = sorted(p for p in parts_dir.glob("*.parquet") if not p.name.endswith(".papers.parquet"))
    stat_files = sorted(parts_dir.glob("*.papers.parquet"))
    tmp_out = out_path.with_suffix(".parquet.tmp")
    # n_papers_same_text: in how many papers this exact unit text occurs (1 = unique). Flags
    # template text no rule catches (watermarks, impact-statement templates, checklist guidelines);
    # the filtering threshold is chosen in V1 by evaluation.
    # Counted over hashes only, then joined one shard at a time to keep memory bounded.
    dup = (
        pl.scan_parquet(part_files)
        .select(_h=pl.col("text").hash(seed=0), paper_id="paper_id")
        .unique()
        .group_by("_h")
        .agg(n_papers_same_text=pl.len().cast(pl.Int32))
        .collect()
    )
    final_dir = parts_dir / "final"
    final_dir.mkdir(exist_ok=True)
    final_files = []
    for f in part_files:
        g = final_dir / f.name
        (
            pl.read_parquet(f)
            .with_columns(_h=pl.col("text").hash(seed=0))
            .join(dup, on="_h", how="left", maintain_order="left")
            .drop("_h")
            .write_parquet(g, compression="zstd")
        )
        final_files.append(g)
    del dup
    pl.scan_parquet(final_files).sink_parquet(tmp_out, compression="zstd", row_group_size=200_000)
    paper_stats = pl.read_parquet(stat_files)
    tmp_stats = snap / f"{out_name}_papers.parquet.tmp"
    paper_stats.write_parquet(tmp_stats, compression="zstd")

    lf = pl.scan_parquet(tmp_out)
    counts = lf.select(
        units=pl.len(),
        chars=pl.col("n_chars").cast(pl.Int64).sum(),
        papers_with_units=pl.col("paper_id").n_unique(),
    ).collect().to_dicts()[0]
    by_kind = dict(lf.group_by("kind").len().collect().iter_rows())
    by_type = dict(lf.group_by("section_type").len().collect().iter_rows())
    dup_bins = dict(
        lf.select(
            b=pl.when(pl.col("n_papers_same_text") == 1).then(pl.lit("1"))
            .when(pl.col("n_papers_same_text") < 10).then(pl.lit("2-9"))
            .when(pl.col("n_papers_same_text") < 50).then(pl.lit("10-49"))
            .otherwise(pl.lit(">=50"))
        ).group_by("b").len().collect().iter_rows()
    )
    status = dict(paper_stats.group_by("status").len().iter_rows())
    sums = paper_stats.select(pl.col(c).cast(pl.Int64).sum() for c in PAPER_SCHEMA if c.startswith("n_")).to_dicts()[0]

    manifest = {
        "kind": "passages",
        "run_id": run_id,
        "created_at": utc_now(),
        "code": code_version(),
        "parameters": {
            "unit": "TEI paragraph run (display formulas glue adjacent <p>), caption, footnote",
            "limit_per_shard": limit_per_shard,
            "only": only,
            "workers": workers,
        },
        "inputs": {
            "snapshot_manifest_created_at": snap_manifest.get("created_at"),
            "papers_parquet_sha256": sha256_file(snap / "papers.parquet"),
            "edges_parquet_sha256": sha256_file(snap / "edges.parquet"),
            "fulltext_root": str(root),
            "dataframe_ready": marker,
        },
        "counts": {
            **counts,
            "papers_in_snapshot": papers.height,
            "paper_status": status,
            "papers_numeric_fallback": int(paper_stats["numeric_fallback"].sum()),
            "papers_by_target_map": {
                str(k): v for k, v in paper_stats.group_by("target_map").len().iter_rows()
            },
            "units_by_kind": by_kind,
            "units_by_section_type": by_type,
            "units_by_n_papers_same_text": dup_bins,
            **{f"sum_{k}": v for k, v in sums.items()},
        },
        "outputs": {f"{out_name}.parquet": {"rows": counts["units"]}, f"{out_name}_papers.parquet": {"rows": paper_stats.height}},
        "wall_time_seconds": round(time.monotonic() - t0, 1),
    }
    tmp_out.rename(out_path)
    tmp_stats.rename(snap / f"{out_name}_papers.parquet")
    write_manifest_named(snap, f"{out_name}_manifest.json", manifest)
    shutil.rmtree(parts_dir)
    log.info("wrote %s (%d units) in %.0fs", out_path, counts["units"], manifest["wall_time_seconds"])
    return out_path


def write_manifest_named(directory: Path, name: str, manifest: dict[str, Any]) -> Path:
    path = directory / name
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
