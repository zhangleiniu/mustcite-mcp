from paper_retrieval.channels import aggregate, rrf
from paper_retrieval.evaluate import query_metrics
from paper_retrieval.sentences import clean_citation_sentence, paper_names, sentence_names_paper, split_sentences


def test_split_sentences_masks_markers_and_abbreviations():
    t = "We use LoRA (Hu et al. 2021). See Fig. 3 for e.g. results. J. Smith agrees. • A bullet. • Another."
    marker = t.index("(Hu")
    sents = [s.text for s in split_sentences(t, [(marker, marker + len("(Hu et al. 2021)"))])]
    assert sents == ["We use LoRA (Hu et al. 2021).", "See Fig. 3 for e.g. results.", "J. Smith agrees.", "• A bullet.", "• Another."]


def test_clean_removes_markers_names_and_debris():
    s = "Zhu et al. (2017) propose CycleGAN [12] for translation (see [3, 4])."
    spans = [(s.index("(2017)"), s.index("(2017)") + 6), (s.index("[12]"), s.index("[12]") + 4)]
    assert clean_citation_sentence(s, spans) == "propose CycleGAN for translation."
    s = "Prior work studied this (Bao et al. 2022."
    i = s.index("(Bao")
    assert clean_citation_sentence(s, [(i + 1, len(s) - 1)]) == "Prior work studied this."
    s = "The method of Vaswani is strong [7]."
    assert clean_citation_sentence(s, [(s.index("[7]"), s.index("[7]") + 3)], {"Vaswani"}) == "The method of is strong."


def test_names():
    toks, phrases = paper_names("LoRA: Low-Rank Adaptation of Large Language Models", "We propose Low-Rank Adaptation (LoRA), which ...")
    assert "LoRA" in toks
    assert sentence_names_paper("We fine-tune with LoRA adapters.", toks, phrases) == "LoRA"
    assert sentence_names_paper("We fine-tune with low-rank adapters.", toks, phrases) is None
    toks, phrases = paper_names("Attention is all you need", "")
    assert sentence_names_paper("as argued in attention is all you need, ...", toks, phrases)


def test_metrics_and_fusion():
    m = query_metrics(["a", "x", "b"], {"a", "b"})
    assert m["R@10"] == 1.0 and m["MRR@100"] == 1.0
    assert 0.9 < m["nDCG@10"] < 1.0
    agg = aggregate([[("p1:c0", 0.9), ("p2:c1", 0.8), ("p1:c3", 0.7)]], "sum3")
    assert agg[0][0][0] == "p1"
    fused = rrf([[[("a", 1), ("b", 0.5)]], [[("b", 1), ("c", 0.5)]]])
    assert fused[0][0][0] == "b"


def test_hyphenated_words_are_not_names():
    from paper_retrieval.sentences import _is_namey

    assert not _is_namey("Re-Ranking") and not _is_namey("Self-Supervised")
    assert _is_namey("BERT-base") and _is_namey("GPT-3") and _is_namey("LoRA")
