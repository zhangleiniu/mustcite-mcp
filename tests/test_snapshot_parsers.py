import uuid

from paper_retrieval.snapshot import (
    doi_from_bibtex,
    file_stem,
    live_paper_id,
    normalize_doi,
    openreview_id_from,
    run_start_utc,
)

NS = uuid.UUID("f47ac10b-58cc-4372-a567-0d02b2c3d479")


def test_live_paper_id_strips_and_lowercases():
    a = live_paper_id(NS, " Syntactic Processing ", "ACL", 1979, "P79-1001")
    b = live_paper_id(NS, "syntactic processing", "acl", "1979", "p79-1001")
    assert a == b == "aa5f80a9-47e9-5b7d-9fbf-aa5202735a17"


def test_doi_from_bibtex():
    bib = "@inproceedings{x,\n  title={T},\n  doi={10.3115/982163.982165},\n  year={1979}\n}"
    assert doi_from_bibtex(bib) == "10.3115/982163.982165"
    assert doi_from_bibtex('@article{x, DOI = "https://doi.org/10.1609/AAAI.v40i1.1"}') == "10.1609/aaai.v40i1.1"
    assert doi_from_bibtex("@inproceedings{x, title={No doi}}") is None
    assert doi_from_bibtex(None) is None


def test_normalize_doi_rejects_non_doi():
    assert normalize_doi("doi: 10.1/abc") == "10.1/abc"
    assert normalize_doi("n/a") is None
    assert normalize_doi("") is None


def test_openreview_id():
    assert openreview_id_from(None, "https://openreview.net/forum?id=6T3wJQhvc3") == "6T3wJQhvc3"
    assert openreview_id_from("https://openreview.net/pdf?id=a-b_C") == "a-b_C"
    assert openreview_id_from("https://proceedings.mlr.press/v300/rao26a.html") is None


def test_file_stem():
    assert file_stem("grobid_output/acl/1979/P79-1001_Syntactic Processing.grobid.tei.xml") == "P79-1001_Syntactic Processing"
    assert file_stem("papers/acl/1979/P79-1001_Syntactic Processing.pdf") == "P79-1001_Syntactic Processing"
    assert file_stem("nougat_output/acl/2000/P00-1010_X.md") == "P00-1010_X"


def test_run_start_is_utc():
    assert run_start_utc("20261103-152800").isoformat() == "2026-11-03T15:28:00+00:00"
