import xml.etree.ElementTree as ET

from paper_retrieval.passages import bibl_renumbering, parse_nougat, parse_tei, process_paper

TEI_DOC = """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0" xmlns:xml="http://www.w3.org/XML/1998/namespace">
<teiHeader><profileDesc><abstract><div><p>We study   things <ref type="bibr" target="#b1">[2]</ref>.</p></div></abstract></profileDesc></teiHeader>
<text><body>
<div><head n="1">Introduction</head>
  <p>LoRA <ref type="bibr" target="#b0">[1]</ref> and adapters <ref type="bibr" target="#b2">[3,</ref><ref type="bibr" target="#b3">4]</ref> work.</p>
  <p>Unresolved <ref type="bibr">[9]</ref> marker.</p>
</div>
<div><head n="1.1">Setup</head>
  <p>Before</p><formula xml:id="f0">x = y</formula><p>after <ref type="figure" target="#fig1">Fig. 1</ref>.</p>
</div>
<figure xml:id="fig1"><head>Figure 1</head><figDesc>A plot of <ref type="bibr" target="#b0">[1]</ref>.</figDesc></figure>
<note place="foot" n="1">Code at example.org.</note>
<div><head n="2">Method</head><p>Main method.</p></div>
<div><head n="A">Proofs</head><p>Proof text.</p></div>
<div><head n="A.1">Lemma</head><p>Lemma text.</p></div>
<div><head>NeurIPS Paper Checklist</head><p>Question: yes.</p></div>
<div><head>Answer:</head><p>[Yes]</p></div>
</body>
<back>
<div type="acknowledgement"><div><head>Acknowledgements</head><p>Thanks.</p></div></div>
<div type="annex"><div><head n="B">More results</head><p>Extra.</p></div></div>
<div type="references"><listBibl>
  <biblStruct xml:id="b0"><analytic><title type="main">LoRA: low-rank adaptation</title></analytic><monogr><imprint><date when="2021"/></imprint></monogr></biblStruct>
  <biblStruct xml:id="b1"><analytic><title type="main">No year here</title></analytic><monogr><imprint/></monogr></biblStruct>
  <biblStruct xml:id="b2"><analytic><title type="main">Adapters</title></analytic><monogr><imprint><date>2019</date></imprint></monogr></biblStruct>
  <biblStruct xml:id="b3"><analytic><title type="main">ab</title></analytic><monogr><imprint><date when="2020"/></imprint></monogr></biblStruct>
</listBibl></div>
</back></text></TEI>
"""


def _units():
    return parse_tei(ET.fromstring(TEI_DOC))[0]


def test_bibl_renumbering_matches_toolkit_rules():
    renum, total = bibl_renumbering(ET.fromstring(TEI_DOC))
    # b1 has no year, b3 has a too-short title and no author: both dropped, rest renumbered.
    assert total == 4
    assert renum == {"b0": "b0", "b2": "b1"}


def test_citation_offsets_point_at_marker_text():
    units = _units()
    intro = next(u for u in units if u.text.startswith("LoRA"))
    assert intro.text == "LoRA [1] and adapters [3,4] work."
    spans = [(intro.text[c["start"] : c["end"]], c["tei_target"]) for c in intro.citations]
    assert spans == [("[1]", "b0"), ("[3,", "b2"), ("4]", "b3")]
    unresolved = next(u for u in units if u.text.startswith("Unresolved"))
    assert unresolved.citations[0]["tei_target"] is None


def test_abstract_whitespace_and_sections():
    units = _units()
    assert units[0].section_type == "abstract"
    assert units[0].text == "We study things [2]."
    setup = next(u for u in units if u.text.startswith("Before"))
    assert setup.text == "Before x = y after Fig. 1."  # display formula glues the two <p>
    assert setup.n_formulas == 1
    assert (setup.section, setup.subsection) == ("1 Introduction", "1.1 Setup")


def test_captions_footnotes_appendix_checklist_back():
    units = _units()
    by_text = {u.text: u for u in units}
    cap = by_text["Figure 1 A plot of [1]."]
    # body-level figures sit at the end of <body> in GROBID output: section unknown
    assert (cap.kind, cap.section_type, cap.section, cap.div_seq) == ("caption", "body", "", -1)
    assert by_text["Code at example.org."].kind == "footnote"
    assert by_text["Main method."].section_type == "body"
    assert (by_text["Proof text."].section_type, by_text["Proof text."].section) == ("appendix", "A Proofs")
    lemma = by_text["Lemma text."]
    assert (lemma.section_type, lemma.section, lemma.subsection) == ("appendix", "A Proofs", "A.1 Lemma")
    assert by_text["Question: yes."].section_type == "checklist"
    assert by_text["[Yes]"].section_type == "checklist"
    assert by_text["Thanks."].section_type == "backmatter"
    assert by_text["Extra."].section_type == "appendix"
    assert not any("LoRA: low-rank" in u.text for u in units)  # bibliography is not a passage


def test_process_paper_resolves_in_corpus_citations(tmp_path):
    f = tmp_path / "x.grobid.tei.xml"
    f.write_text(TEI_DOC, encoding="utf-8")
    rows, stats = process_paper("P", str(f), "grobid", {"b0": "CITED-LORA"})
    intro = next(r for r in rows if r["text"].startswith("LoRA"))
    assert [(c["ref_target"], c["cited_paper_id"]) for c in intro["citations"]] == [
        ("b0", "CITED-LORA"),
        ("b1", None),
        (None, None),
    ]
    assert stats["status"] == "ok"
    assert stats["n_markers_in_corpus"] == 2  # intro + figure caption
    assert stats["n_markers_no_target"] == 1
    assert stats["n_markers_dropped_bibl"] == 2  # abstract's b1 (no year) and intro's b3
    assert stats["n_edges_seen_in_text"] == 1
    assert stats["target_map"] == "renumbering"
    assert [r["seq"] for r in rows] == list(range(len(rows)))


def test_process_paper_uses_tei_id_when_edges_carry_it(tmp_path):
    # masterset-toolkit d92018a keeps the year-less b1, so its targets are b0, b1, b2 for TEI b0, b1, b2
    # (b3 still dropped). ef44b16's renumbering would send TEI b2 to target "b1", i.e. the wrong paper.
    f = tmp_path / "x.grobid.tei.xml"
    f.write_text(TEI_DOC, encoding="utf-8")
    edges = {"b0": "CITED-LORA", "b1": "CITED-NOYEAR", "b2": "CITED-ADAPTERS"}
    by_tei = {"b0": ("b0", "CITED-LORA"), "b1": ("b1", "CITED-NOYEAR"), "b2": ("b2", "CITED-ADAPTERS")}
    rows, stats = process_paper("P", str(f), "grobid", edges, by_tei)
    intro = next(r for r in rows if r["text"].startswith("LoRA"))
    assert [(c["bibl_id"], c["ref_target"], c["cited_paper_id"]) for c in intro["citations"]] == [
        ("b0", "b0", "CITED-LORA"),
        ("b2", "b2", "CITED-ADAPTERS"),
        ("b3", None, None),
    ]
    abstract = rows[0]
    assert [(c["bibl_id"], c["cited_paper_id"]) for c in abstract["citations"]] == [("b1", "CITED-NOYEAR")]
    assert stats["target_map"] == "tei_id"
    assert stats["n_markers_in_corpus"] == 4  # abstract b1, intro b0 + b2, caption b0
    assert stats["n_bibl"] == 4
    assert stats["n_bibl_kept"] is None and stats["n_markers_dropped_bibl"] is None
    assert stats["n_edges_seen_in_text"] == 3

    # the same edges without tei ids fall back to the renumbering, which misroutes b2 on d92018a output
    rows, stats = process_paper("P", str(f), "grobid", edges, {})
    intro = next(r for r in rows if r["text"].startswith("LoRA"))
    assert intro["citations"][1]["cited_paper_id"] == "CITED-NOYEAR"
    assert stats["target_map"] == "renumbering"


def test_process_paper_reports_parse_errors(tmp_path):
    f = tmp_path / "bad.grobid.tei.xml"
    f.write_text("<TEI><text>", encoding="utf-8")
    rows, stats = process_paper("P", str(f), "grobid", {})
    assert rows == [] and stats["status"] == "error"


def test_parse_nougat_sections_and_references():
    md = (
        "# A Title\n\nAuthor Names\n\n###### Abstract\n\nShort abstract.\n\n"
        "## 1 Introduction\n\nIntro text.\n\n## References\n\n* [1] Some ref 2020.\n\n"
        "## Appendix A Proofs\n\nProof.\n"
    )
    units = parse_nougat(md)
    assert [(u.section_type, u.section, u.text) for u in units] == [
        ("abstract", "Abstract", "Short abstract."),
        ("body", "1 Introduction", "Intro text."),
        ("appendix", "Appendix A Proofs", "Proof."),
    ]


STUB_DOC = """<TEI xmlns="http://www.tei-c.org/ns/1.0" xmlns:xml="http://www.w3.org/XML/1998/namespace">
<text><body><div><head n="1">Intro</head>
<p>Dropout <ref type="bibr" target="#b0">[Choe and Shim, 2019]</ref> helps.</p></div></body>
<back><div type="references"><listBibl>
<biblStruct xml:id="b0"><monogr><title/><author><persName><surname>Choe</surname></persName></author><imprint><date when="2019"/></imprint></monogr></biblStruct>
<biblStruct xml:id="b1"><analytic><title type="main">Attention-based dropout layer</title><author><persName><surname>Choe</surname></persName></author><author><persName><surname>Shim</surname></persName></author></analytic><monogr><imprint><date when="2019"/></imprint></monogr></biblStruct>
</listBibl></div></back></text></TEI>"""


def test_stub_entry_resolves_to_following_full_entry(tmp_path):
    f = tmp_path / "s.grobid.tei.xml"
    f.write_text(STUB_DOC, encoding="utf-8")
    # Toolkit keeps both entries (stub has an author and a year): b0 stub, b1 full; edge is on b1.
    rows, stats = process_paper("P", str(f), "grobid", {"b1": "CITED"})
    c = rows[0]["citations"][0]
    assert (c["tei_target"], c["resolved_by"], c["bibl_id"], c["ref_target"], c["cited_paper_id"]) == (
        "b0", "stub", "b1", "b1", "CITED",
    )
    assert stats["n_markers_in_corpus_by_stub"] == 1

    # d92018a merges the stub: one entry, target b0, tei_id b1 (the full entry's)
    rows, stats = process_paper("P", str(f), "grobid", {"b0": "CITED"}, {"b1": ("b0", "CITED")})
    c = rows[0]["citations"][0]
    assert (c["tei_target"], c["resolved_by"], c["bibl_id"], c["ref_target"], c["cited_paper_id"]) == (
        "b0", "stub", "b1", "b0", "CITED",
    )


def _numeric_doc(n_linked_ok: int, wrong: bool = False) -> str:
    bibl = "".join(
        f'<biblStruct xml:id="b{i}"><analytic><title type="main">Paper number {i}</title></analytic>'
        f'<monogr><imprint><date when="2020"/></imprint></monogr></biblStruct>'
        for i in range(10)
    )
    linked = "".join(
        f'<ref type="bibr" target="#b{(i + 1) if wrong else i}">[{i + 1}]</ref> ' for i in range(n_linked_ok)
    )
    return (
        '<TEI xmlns="http://www.tei-c.org/ns/1.0" xmlns:xml="http://www.w3.org/XML/1998/namespace">'
        f'<text><body><div><head n="1">Intro</head><p>Linked {linked} and unlinked <ref type="bibr">[8]</ref> '
        f'and <ref type="bibr">[3, 4]</ref>.</p></div></body>'
        f'<back><div type="references"><listBibl>{bibl}</listBibl></div></back></text></TEI>'
    )


def test_numeric_fallback_only_when_linked_markers_confirm(tmp_path):
    edges = {"b7": "CITED-8"}
    f = tmp_path / "n.grobid.tei.xml"
    f.write_text(_numeric_doc(5), encoding="utf-8")
    rows, stats = process_paper("P", str(f), "grobid", edges)
    cits = rows[0]["citations"]
    unlinked = [c for c in cits if c["tei_target"] is None]
    assert [(c["resolved_by"], c["bibl_id"], c["cited_paper_id"]) for c in unlinked] == [
        ("number", "b7", "CITED-8"),
        (None, None, None),  # "[3, 4]" has two numbers: not resolved
    ]
    assert stats["numeric_fallback"] is True

    f.write_text(_numeric_doc(4), encoding="utf-8")  # too few confirmations
    assert process_paper("P", str(f), "grobid", edges)[1]["numeric_fallback"] is False
    f.write_text(_numeric_doc(6, wrong=True), encoding="utf-8")  # "[k]" is not entry k here
    assert process_paper("P", str(f), "grobid", edges)[1]["numeric_fallback"] is False


CHECKLIST_DOC = """<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>
<div><head n="1">Introduction</head><p>Real intro.</p><p>Question: Does the model answer correctly? We test QA.</p></div>
<div><head n="2.1">Lost parent head</head><p>Sub text.</p></div>
<div><head n="6">Limitations</head><p>Our method is slow.</p></div>
<div><head n="11.">Safeguards</head><p>Question: Does the paper describe safeguards?</p><p>Answer: [NA]</p>
<p>• Released models that have a high risk should be described.</p></div>
<div><head n="12">Other</head><p>Normal text.</p><p>Normal text 2.</p><p>Normal text 3.</p><p>Guidelines:</p></div>
<figure><head>Figure A1</head><figDesc>Appendix plot.</figDesc></figure>
</body></text></TEI>"""


def test_checklist_by_content_and_lost_parent_head():
    units = {u.text: u for u in parse_tei(ET.fromstring(CHECKLIST_DOC))[0]}
    # a QA example sentence and a real "Limitations" section are not checklist
    assert units["Question: Does the model answer correctly? We test QA."].section_type == "body"
    assert units["Our method is slow."].section_type == "body"
    # checklist item head + boilerplate: the whole div, including the guideline bullet
    for t in ("Question: Does the paper describe safeguards?", "Answer: [NA]",
              "• Released models that have a high risk should be described."):
        assert units[t].section_type == "checklist", t
    # one boilerplate paragraph of four in a non-item div: only that paragraph
    assert units["Guidelines:"].section_type == "checklist"
    assert units["Normal text."].section_type == "body"
    # "2.1" after "1 Introduction" is not filed under the introduction
    assert units["Sub text."].section == "2.1 Lost parent head"
    assert units["Figure A1 Appendix plot."].section_type == "appendix"


ENDMATTER_DOC = """<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>
<div><head n="1">Introduction</head><p>Intro.</p></div>
<div><head>A Simple Baseline</head><p>Not an appendix.</p></div>
<div><head n="5">Conclusion</head><p>Concl.</p></div>
<div><head>Impact Statement</head><p>Impact.</p></div>
<div><head n="6">Acknowledgements</head><p>Thanks.</p></div>
<div><head>A INSTANCES WHERE IT FAILS</head><p>App A.</p></div>
<div><head>A.1 Details</head><p>App A1.</p></div>
<div><head>B. Proofs</head><p>App B.</p></div>
</body></text></TEI>"""


def test_appendix_letters_in_head_text_and_end_matter():
    u = {x.text: x for x in parse_tei(ET.fromstring(ENDMATTER_DOC))[0]}
    assert (u["Not an appendix."].section_type, u["Not an appendix."].section) == ("body", "1 Introduction")
    assert (u["Impact."].section_type, u["Impact."].section) == ("body", "Impact Statement")
    assert u["Thanks."].section_type == "backmatter"
    assert (u["App A."].section_type, u["App A."].section) == ("appendix", "A INSTANCES WHERE IT FAILS")
    assert (u["App A1."].section, u["App A1."].subsection) == ("A INSTANCES WHERE IT FAILS", "A.1 Details")
    assert (u["App B."].section_type, u["App B."].section) == ("appendix", "B. Proofs")


def test_single_checklist_title_does_not_swallow_its_div():
    doc = """<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>
    <div><head n="5">Conclusion</head><p>We conclude things.</p><p>NeurIPS Paper Checklist</p></div>
    </body></text></TEI>"""
    u = {x.text: x for x in parse_tei(ET.fromstring(doc))[0]}
    assert u["We conclude things."].section_type == "body"
    assert u["NeurIPS Paper Checklist"].section_type == "checklist"
