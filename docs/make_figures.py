"""Render the README's figures: how the tools fit together, the search pipeline, and an example session.

Same dark style as paperlevelup's figures. Edit the boxes or the conversation below, then run
`python3 docs/make_figures.py`. The example session is a real `find_papers` call (top results, sections, and
evidence as returned); the agent's closing remark follows agent/SKILL.md.
"""
import sys
from html import escape
from pathlib import Path

FONT = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace"
SIZE = 13.5
CHAR_W = SIZE * 0.602
LINE_H = 21
PAD_X = 26

COLORS = {
    "bg": "#1d1e22", "bar": "#2a2c31", "border": "#3a3c42",
    "text": "#d4d6db", "dim": "#8b9099", "user": "#f3f4f6", "userbg": "#30333a",
    "bullet": "#e0915e", "head": "#9db4f0", "plus": "#7cc994", "minus": "#e27d7d",
    "title": "#a3a7af", "accent": "#e0915e",
}


def tspan(text, color=None, weight=None):
    attrs = f' fill="{COLORS[color]}"' if color else ""
    if weight:
        attrs += f' font-weight="{weight}"'
    return f"<tspan{attrs}>{escape(text)}</tspan>"


def frame(w, h, label, inner, title=None):
    bar = ""
    if title is not None:
        bar = (f'<path d="M10.5 0.5 H{w - 10.5} A10 10 0 0 1 {w - 0.5} 10.5 V34.5 H0.5 V10.5 A10 10 0 0 1 10.5 0.5 Z" '
               f'fill="{COLORS["bar"]}"/>\n<circle cx="22" cy="18" r="6" fill="#ff5f57"/><circle cx="42" cy="18" r="6" '
               f'fill="#febc2e"/><circle cx="62" cy="18" r="6" fill="#28c840"/>\n<text x="{w / 2}" y="22.5" '
               f'text-anchor="middle" font-family="{FONT}" font-size="12.5" fill="{COLORS["title"]}">{escape(title)}</text>')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}">
<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0 1 L9 5 L0 9 Z" fill="{COLORS["dim"]}"/></marker></defs>
<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{COLORS["bg"]}" stroke="{COLORS["border"]}"/>
{bar}
<g font-family="{FONT}" font-size="{SIZE}" fill="{COLORS["text"]}">
{inner}
</g>
</svg>
'''


def chat(title, turns, out, width=820):
    body, y = [], 52 + 16
    for role, lines in turns:
        if role == "user":
            w = (len(lines) + 2) * CHAR_W + 22
            body.append(f'<rect x="{PAD_X - 8}" y="{y - 15}" width="{w:.0f}" height="{LINE_H + 2}" rx="5" fill="{COLORS["userbg"]}"/>')
            body.append(f'<text x="{PAD_X}" y="{y}" xml:space="preserve">{tspan("> ", "dim")}{tspan(lines, "user", "600")}</text>')
            y += LINE_H + 14
        else:
            for i, segs in enumerate(lines):
                if isinstance(segs, str):
                    segs = [(segs, None)]
                prefix = tspan("● ", "bullet") if i == 0 else tspan("  ")
                body.append(f'<text x="{PAD_X}" y="{y}" xml:space="preserve">{prefix}{"".join(tspan(t, c) for t, c in segs)}</text>')
                y += LINE_H
            y += 14
    Path(out).write_text(frame(width, y - 2, title, "\n".join(body), title=title), encoding="utf-8")


def diagram(w, h, label, boxes, edges, out, notes=()):
    """boxes: name -> (x, y, w, h, title, sub lines, style) with style in {"", "dashed", "accent"};
    edges: (x1, y1, x2, y2, label, label_x, label_y, both_ends, dashed); notes: (x, y, text, anchor)."""
    parts = []
    for x, y, bw, bh, title, sub, style in boxes.values():
        dash = ' stroke-dasharray="5 4"' if style == "dashed" else ""
        stroke = COLORS["accent"] if style == "accent" else COLORS["border"]
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="8" fill="{COLORS["bar"]}" stroke="{stroke}" stroke-width="1.5"{dash}/>')
        lines = [(title, "user", 14, "600")] + [(t, "dim", 12, None) for t in sub]
        ty = y + (bh - 17 * len(lines)) / 2 + 13
        for text, color, size, weight in lines:
            wt = f' font-weight="{weight}"' if weight else ""
            parts.append(f'<text x="{x + bw / 2}" y="{ty:.1f}" text-anchor="middle" font-size="{size}" fill="{COLORS[color]}"{wt}>{escape(text)}</text>')
            ty += 17
    for x1, y1, x2, y2, lab, lx, ly, both, dashed in edges:
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        start = ' marker-start="url(#arrow)"' if both else ""
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{COLORS["dim"]}" stroke-width="1.5"{dash}{start} marker-end="url(#arrow)"/>')
        if lab:
            parts.append(f'<text x="{lx}" y="{ly}" text-anchor="middle" font-size="11.5" fill="{COLORS["head"]}">{escape(lab)}</text>')
    for x, y, text, anchor in notes:
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="11.5" fill="{COLORS["dim"]}">{escape(text)}</text>')
    Path(out).write_text(frame(w, h, label, "\n".join(parts)), encoding="utf-8")


def ecosystem(out):
    boxes = {
        "openpapers": (20, 40, 180, 90, "OpenPapers", ["collects PDFs and", "metadata, 15 venues"], ""),
        "toolkit": (250, 40, 190, 90, "masterset-toolkit", ["full text, citation", "contexts, paper table"], ""),
        "mcp": (490, 40, 190, 90, "mustcite-mcp", ["indexes, search", "engine, MCP tools"], "accent"),
        "agent": (730, 40, 190, 90, "Coding agent", ["Claude Code, Codex,", "any MCP client"], ""),
        "site": (250, 190, 190, 70, "mustcite.com", ["search for people"], "dashed"),
        "skill": (730, 190, 190, 70, "paperlevelup", ["agent skill: topic", "folders, missing papers"], ""),
        "you": (540, 200, 90, 50, "You", [], ""),
    }
    edges = [
        (200, 85, 250, 85, "", 0, 0, False, False),
        (440, 85, 490, 85, "", 0, 0, False, False),
        (680, 85, 730, 85, "MCP", 705, 74, True, False),
        (345, 130, 345, 190, "same corpus", 392, 165, False, True),
        (825, 190, 825, 130, "guides", 856, 165, False, False),
        (630, 225, 730, 225, "talk", 680, 217, True, False),
    ]
    notes = [(585, 152, "this repository", "middle")]
    diagram(940, 285, "OpenPapers collects papers, masterset-toolkit extracts full text and citations, mustcite-mcp indexes "
            "them and serves MCP tools to a coding agent, which paperlevelup guides; mustcite.com serves the same corpus to people",
            boxes, edges, out, notes)


def pipeline(out):
    boxes = {
        "q": (20, 120, 150, 90, "query", ["+ the user's", "verbatim question"], ""),
        "bm25": (215, 30, 190, 62, "BM25", ["full-text passages"], ""),
        "dp": (215, 134, 190, 62, "dense, papers", ["Qwen3-Embedding-4B"], ""),
        "dc": (215, 238, 190, 62, "dense, passages", ["Qwen3-Embedding-0.6B"], ""),
        "rr": (450, 120, 170, 90, "fuse + rerank", ["RRF, then top 50 by", "Qwen3-Reranker-4B"], ""),
        "graph": (665, 30, 170, 80, "citation graph", ["PPR and co-citation", "seeded by the top"], ""),
        "final": (665, 200, 170, 100, "fuse", ["text + graph,", "then query and", "question merged"], ""),
        "out": (880, 120, 170, 90, "results", ["each with an", "evidence passage"], "accent"),
    }
    edges = [
        (170, 150, 215, 61, "", 0, 0, False, False), (170, 165, 215, 165, "", 0, 0, False, False),
        (170, 180, 215, 269, "", 0, 0, False, False),
        (405, 61, 450, 140, "", 0, 0, False, False), (405, 165, 450, 165, "", 0, 0, False, False),
        (405, 269, 450, 190, "", 0, 0, False, False),
        (620, 140, 665, 80, "seeds", 628, 100, False, False), (620, 190, 665, 235, "", 0, 0, False, False),
        (750, 110, 750, 200, "", 0, 0, False, False), (835, 235, 880, 190, "", 0, 0, False, False),
    ]
    notes = [(535, 320, "The query and the verbatim question each run the whole pipeline; filters apply in every channel.", "middle")]
    diagram(1070, 340, "Search pipeline: BM25 and dense retrieval over papers and passages, fused and reranked, expanded "
            "through the citation graph, fused again, returned with evidence passages", boxes, edges, out, notes)


def paper(n, title, venue):
    return [(f"{n:>2}  ", "dim"), (title.ljust(62), None), (venue, "dim")]


def quote(text):
    return [("    “" + text + "”", "dim")]


find = [
    ("user", "local citation recommendation using the full text context of the citing paper"),
    ("agent", [
        [("find_papers", "head"), (" → 20 papers, each with its passage and official URL", "dim")],
        paper(1, "CiteBART: Learning to Generate Citations for Local Citat…", "EMNLP 2025"),
        quote("achieves superior performance without relying on a pre-fetch and re-rank pipeline"),
        paper(2, "A Neural Probabilistic Model for Context Based Citation …", "AAAI 2015"),
        paper(3, "Automatic Generation of Citation Texts in Scholarly Pape…", "ACL 2020"),
        paper(4, "DisenCite: Graph-Based Disentangled Representation Learn…", "AAAI 2022"),
        paper(5, "Content-Based Citation Recommendation", "NAACL 2018"),
        quote("A local citation recommendation system takes a few sentences … as input"),
        paper(6, "Automatic classification of citation function", "EMNLP 2006"),
        paper(7, "Citation Resolution: A method for evaluating context-bas…", "ACL 2014"),
        [("    … 13 more", "dim")],
        "Closest to your question: 1, 2, 5 and 7 recommend citations from the",
        "local context. 3 and 4 generate citation text instead, and 6 classifies",
        "why a paper is cited.",
    ]),
]

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
ecosystem(out / "ecosystem.svg")
pipeline(out / "search-pipeline.svg")
chat("any directory", find, out / "chat-find.svg")
