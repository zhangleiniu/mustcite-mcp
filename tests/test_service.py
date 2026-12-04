from paper_retrieval.engine import Filters, _norm_key, _window, norm_author
from paper_retrieval.judge import _norm
from paper_retrieval.tools import TOOLS, VENUES_HINT, _select_profile_passages, tools_for


def test_norm_key_variants_agree():
    assert _norm_key("https://openreview.net/forum?id=AbC_12-x") == _norm_key("abc_12-x")
    assert _norm_key("https://doi.org/10.1609/AAAI.v38i1.1") == _norm_key("10.1609/aaai.v38i1.1")
    assert _norm_key("https://www.aclanthology.org/2024.acl-long.1/") == _norm_key("aclanthology.org/2024.acl-long.1")


def test_filters_from_dict():
    f = Filters.from_dict({"venues": ["ICLR"], "year_min": 2020})
    assert f.venues == ["iclr"] and f.year_min == 2020 and f.active()
    assert not Filters.from_dict(None).active()
    a = Filters.from_dict({"authors": ["Dong Lao", " ", None]})
    assert a.authors == ["Dong Lao"] and a.active()
    assert Filters.from_dict({"authors": []}).authors is None


def test_norm_author():
    assert norm_author("José-Luis  Pérez") == norm_author("jose luis perez") == "jose luis perez"
    assert norm_author("J. Pérez") == "j perez" != norm_author("José Pérez")
    assert norm_author("O'Neil, Ann") == "o neil ann"


def test_window_marks_cuts():
    t = "a" * 500 + "TERM" + "b" * 500
    w = _window(t, 500, 504, width=10)
    assert w.startswith("…") and w.endswith("…") and "TERM" in w


def test_quote_normalization():
    assert _norm("  A  quote\nwith   spaces ") == "a quote with spaces"


def test_tools_have_schemas():
    names = [t["name"] for t in TOOLS]
    assert names == ["find_papers", "find_related_papers", "search_passages", "exact_search", "get_paper",
                     "get_citation_neighbors", "get_research_profile"]
    fp = TOOLS[0]
    assert "original_query" in fp["input_schema"]["properties"] and "verbatim" in fp["description"]


def test_tools_for_fills_venues_and_size_from_health(monkeypatch):
    monkeypatch.setenv("PR_CORPUS_DESCRIPTION", "")
    monkeypatch.setenv("PR_CORPUS_NAME", "the test corpus")
    fp = tools_for({"papers": 204072, "venues": ["acl", "icml"]})[0]
    assert fp["description"].startswith("Search the test corpus (about 204k papers from 2 venues, with full text")
    assert fp["input_schema"]["properties"]["filters"]["properties"]["venues"]["description"] == "Lower-case venue codes: acl, icml"
    generic = tools_for(None)[0]
    assert generic["description"].startswith("Search the test corpus (with full text")
    assert generic["input_schema"]["properties"]["filters"]["properties"]["venues"]["description"] == VENUES_HINT
    assert TOOLS[0]["input_schema"]["properties"]["filters"]["properties"]["venues"]["description"] == VENUES_HINT
    monkeypatch.setenv("PR_CORPUS_DESCRIPTION", "a fixed corpus")
    assert tools_for({"papers": 5, "venues": ["acl"]})[0]["description"].startswith("Search a fixed corpus for papers")


def test_profile_passage_selection_order_and_budget():
    ps = [{"section": "Abstract", "text": "a" * 100}, {"section": "1 Introduction", "text": "i" * 100},
          {"section": "Related Work", "text": "r" * 100}, {"section": "3 Method", "text": "m" * 100},
          {"section": "6 Conclusion", "text": "c" * 100}]
    sel = _select_profile_passages(ps, budget=400)
    assert [p["section"] for p in sel] == ["Abstract", "1 Introduction", "3 Method", "6 Conclusion"]


def test_server_json_handles_numpy_scalars():
    import json

    import numpy as np
    import pytest

    from paper_retrieval.server import _json_default

    a, b = np.int64(3), np.int64(5)
    assert json.loads(json.dumps({"x": b > a, "n": a, "f": np.float32(0.5)}, default=_json_default)) == {"x": True, "n": 3, "f": 0.5}
    with pytest.raises(TypeError):
        json.dumps({"x": object()}, default=_json_default)
