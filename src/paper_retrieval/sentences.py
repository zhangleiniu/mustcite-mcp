"""Sentence splitting and citation-sentence cleaning for T1 queries.

Offsets are preserved: citation-marker spans are masked before boundary detection so that periods
inside markers ("et al. 2022") never end a sentence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_ABBREV = {
    "al", "e.g", "i.e", "eg", "ie", "fig", "figs", "eq", "eqs", "sec", "secs", "tab", "vs", "cf",
    "resp", "approx", "no", "nos", "ref", "refs", "thm", "def", "prop", "lem", "cor", "alg", "ch",
    "app", "appx", "dr", "mr", "ms", "prof", "st", "etc", "viz", "w.r.t", "wrt", "i.i.d", "iid",
    "et", "ca", "p", "pp", "vol", "ed", "eds", "inc", "ltd", "co", "jr", "sr", "u.s", "e.t.c",
}
_BOUNDARY_RE = re.compile(r"[.!?](?=[\"'”’)\]]*\s+[\"'“‘(\[]*[A-Z0-9])|\s(?=[•●▪◦]\s)")
_TOKEN_BEFORE_RE = re.compile(r"([A-Za-z.]+)$")


@dataclass
class Sentence:
    start: int
    end: int
    text: str


def split_sentences(text: str, masked_spans: list[tuple[int, int]] = ()) -> list[Sentence]:
    """Split `text` into sentences; boundaries never fall inside `masked_spans`."""
    chars = list(text)
    for s, e in masked_spans:
        for i in range(max(0, s), min(len(chars), e)):
            if chars[i] in ".!?":
                chars[i] = "_"
    masked = "".join(chars)
    cuts = []
    for m in _BOUNDARY_RE.finditer(masked):
        i = m.start()
        if masked[i].isspace():
            cuts.append(i)
            continue
        if masked[i] == ".":
            tok = _TOKEN_BEFORE_RE.search(masked[:i])
            word = tok.group(1).lower().rstrip(".") if tok else ""
            if word in _ABBREV:
                continue
            if len(word) == 1 and word.isalpha() and masked[i - 1].isupper():
                continue  # initials "J. Smith", "A. B"
        cuts.append(i + 1)
    out, start = [], 0
    for c in cuts + [len(text)]:
        seg = text[start:c]
        lead = len(seg) - len(seg.lstrip())
        if seg.strip():
            out.append(Sentence(start + lead, start + lead + len(seg.strip()), seg.strip()))
        start = c
    return out


# ---------------------------------------------------------------- query cleaning

_ETAL_RE = re.compile(
    r"(?:\b(?:[A-Z][\w'’\-]+\s+){0,2}[A-Z][\w'’\-]+\s+(?:and|&)\s+)?\b(?:[A-Z][\w'’\-]+\s+){0,2}[A-Z][\w'’\-]+\s+et\s*al\.?(?:'s|’s)?"
)
_BRACKET_NUM_RE = re.compile(r"\[\s*\d+(?:\s*[,;–\-]\s*\d+)*\s*\]")
_PAREN_YEAR_RE = re.compile(r"\(\s*(?:19|20)\d{2}[a-z]?\s*(?:[,;]\s*(?:19|20)\d{2}[a-z]?\s*)*\)")
_EMPTY_BRACKETS_RE = re.compile(r"[\(\[]\s*(?:[,;:]|and|&|e\.g\.,?|see|cf\.)?\s*(?:[,;]\s*)*[\)\]]")
_SPACE_PUNCT_RE = re.compile(r"\s+([,.;:!?)\]])")
_OPEN_SPACE_RE = re.compile(r"([(\[])\s+")
_MULTI_PUNCT_RE = re.compile(r"([,;])\s*([,;.])")
_WS_RE = re.compile(r"\s+")


def clean_citation_sentence(
    text: str, marker_spans: list[tuple[int, int]], author_surnames: set[str] = frozenset()
) -> str:
    """Remove citation markers, author names, and the debris they leave behind."""
    keep = list(text)
    for s, e in marker_spans:
        for i in range(max(0, s), min(len(keep), e)):
            keep[i] = "\x00"
    t = "".join(keep)
    t = re.sub(r"\x00+", " ", t)
    t = _ETAL_RE.sub(" ", t)
    for name in sorted(author_surnames, key=len, reverse=True):
        if len(name) < 3:
            continue
        # whole word, case-sensitive; possessive too ("Smith's"); never the sentence's first word
        t = re.sub(rf"(?<=\S\s)\b{re.escape(name)}(?:'s|’s)?\b", " ", t)
    t = _BRACKET_NUM_RE.sub(" ", t)
    t = re.sub(r"\(?\?\?+\)?", " ", t)  # GROBID's unresolved-reference placeholders
    t = _PAREN_YEAR_RE.sub(" ", t)
    for _ in range(3):
        t = _EMPTY_BRACKETS_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t)
    t = _SPACE_PUNCT_RE.sub(r"\1", t)
    t = _OPEN_SPACE_RE.sub(r"\1", t)
    t = _MULTI_PUNCT_RE.sub(r"\2", t)
    t = re.sub(r"\(\s*\)|\[\s*\]", " ", t)
    t = _drop_unbalanced(t)
    t = t.lstrip("•●▪◦ ")
    t = _WS_RE.sub(" ", t).strip(" ,;:")
    return t


def _drop_unbalanced(t: str) -> str:
    """Remove closing brackets without an opener and openers never closed (marker spans often
    take one bracket of a pair)."""
    out, stack = list(t), []
    pairs = {")": "(", "]": "["}
    for i, ch in enumerate(t):
        if ch in "([":
            stack.append(i)
        elif ch in ")]":
            if stack and t[stack[-1]] == pairs[ch]:
                stack.pop()
            else:
                out[i] = ""
    for i in stack:
        out[i] = ""
    return _SPACE_PUNCT_RE.sub(r"\1", _WS_RE.sub(" ", "".join(out))).strip()


# ---------------------------------------------------------------- names (T1 `named` tier)

GENERIC_ACRONYMS = {
    "AI", "ML", "NLP", "LLM", "LLMs", "RL", "CNN", "CNNs", "RNN", "RNNs", "GNN", "GNNs", "DNN", "DNNs",
    "2D", "3D", "4D", "ASR", "QA", "NER", "MT", "NMT", "SGD", "MDP", "MDPs", "POMDP", "POMDPs", "PAC",
    "II", "III", "IV", "VAE", "VAEs", "GAN", "GANs", "LSTM", "LSTMs", "MCMC", "SVM", "SVMs", "PCA",
    "KL", "ODE", "ODEs", "PDE", "PDEs", "CV", "IR", "VQA", "OOD", "ViT", "ViTs", "API", "APIs", "GPU",
    "GPUs", "CPU", "SAT", "MIP", "TSP", "VRP", "NP", "MLP", "MLPs", "RGB", "RGB-D", "LiDAR", "AUC",
    "ROC", "BLEU", "F1", "US", "UK", "EU", "NeRF", "NeRFs", "LMs", "LM", "VLM", "VLMs", "MLLM", "MLLMs",
    "MoE", "SNN", "SNNs", "KG", "KGs", "QA:", "DRL", "MARL", "IL", "SSL", "FL", "HMM", "CRF", "CRFs",
    "ReLU", "SDE", "SDEs", "ADMM", "EM", "MAP", "MLE", "OCR", "TTS", "SLAM", "AR", "VR", "IoT",
}
_NAMEY_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-+]*[A-Za-z0-9+]")
_ABSTRACT_PAREN_RE = re.compile(r"\(([A-Za-z][A-Za-z0-9\-+]{1,20})\)")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-+]*")


def _is_namey(tok: str) -> bool:
    """Acronym- or brand-like: an uppercase letter after the first character of some hyphen part
    ("LoRA", "BERT-base", "word2vec" no; "Re-Ranking", "Self-Supervised" no), or letters mixed with digits ("GPT-3")."""
    if tok in GENERIC_ACRONYMS or len(tok) < 2:
        return False
    upper_inside = any(any(c.isupper() for c in part[1:]) for part in tok.split("-"))
    mixed_digit = any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok)
    return upper_inside or (mixed_digit and tok[0].isupper())


def paper_names(title: str, abstract: str) -> tuple[set[str], set[str]]:
    """Names a sentence could use for this paper.

    Returns (case-sensitive tokens, lowercase phrases): acronym-like tokens from the title and acronyms
    defined in parentheses in the abstract; the title's prefix before a colon (≤ 5 words) and the full title.
    """
    tokens: set[str] = set()
    phrases: set[str] = set()
    title = title or ""
    for tok in _NAMEY_TOKEN_RE.findall(title):
        if _is_namey(tok):
            tokens.add(tok)
    if ":" in title:
        prefix = title.split(":", 1)[0].strip()
        if 0 < len(prefix.split()) <= 5:
            if len(prefix.split()) == 1:
                if len(prefix) >= 3 and prefix not in GENERIC_ACRONYMS:
                    tokens.add(prefix)
            else:
                phrases.add(prefix.lower())
    if len(title.split()) >= 3:
        phrases.add(re.sub(r"\s+", " ", title.lower()).strip(" ."))
    for tok in _ABSTRACT_PAREN_RE.findall(abstract or "")[:6]:
        if _is_namey(tok) or (tok.isupper() and len(tok) >= 3 and tok not in GENERIC_ACRONYMS):
            tokens.add(tok)
    return tokens, phrases


def sentence_names_paper(sentence: str, tokens: set[str], phrases: set[str]) -> str | None:
    """The first name of the paper that occurs in the sentence, or None."""
    if tokens:
        words = set(_WORD_RE.findall(sentence))
        # also strip plural / possessive forms: "LoRAs", "BERT's"
        for tok in tokens:
            if tok in words or f"{tok}s" in words or re.search(rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])", sentence):
                return tok
    low = sentence.lower()
    for ph in phrases:
        if ph in low:
            return ph
    return None
