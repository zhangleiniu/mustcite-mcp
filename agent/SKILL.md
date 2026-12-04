---
name: paper-retrieval
description: Find AI/ML papers in an OpenPapers corpus (papers from major AI/ML conferences and journals such as NeurIPS, ICML, ICLR, ACL, CVPR and AAAI, with full text and citation graph) through the paper-retrieval MCP tools. Use when the user asks for papers on a topic, related work for a paper, baselines to compare with, or where a paper discusses something.
---


# Finding papers with paper-retrieval

The `paper-retrieval` MCP server searches a local corpus of AI/ML conference and journal papers. One call already
runs keyword and embedding search over full text, citation-graph expansion, and reranking, and returns an evidence
passage for every result. It covers only the venues it indexes (the `venues` filter lists them); papers elsewhere (arXiv-only, other journals, other fields)
are not in it.

## Procedure

1. **Call `find_papers` with the user's question verbatim**, as both `query` and `original_query`: copy the user's
   words exactly, without shortening, rephrasing, or splitting the question. Keep `k=20` unless the user asks for
   more (up to 100; use more for broad topic surveys).
   - Paper-to-paper requests ("work related to <paper>"): `find_related_papers` with `paper_id`, `url`, or, for a
     paper outside the corpus, `text` = its title and abstract.
   - Baselines / direct comparisons: add `relation_type="baseline"`.
   - Venue or year limits: `filters` (`venues`, `year_min`, `year_max`).
   - The first call after a quiet period can take ~20 s (the service reloads its models); later calls take ~2 s.
2. **Judge the results yourself** from each title and `evidence` passage.
3. **If the results clearly miss the question** (you misread it, or the wording sent the search to another field),
   rephrase and call again, keeping `original_query` = the user's question verbatim and putting your rephrasing in
   `query`. Do not otherwise split the question into facets and search each one: in evaluation
   such follow-up rounds found no more of the right papers than one call asked for as many results (`k`). For broader
   coverage, raise `k` instead.
4. **Report every result, in the order returned.** Do not drop results you consider weak: the ranking is evaluated,
   and leaving results out lost recall in evaluation. For each give title, venue, year, the `url` (cite this; never an
   internal id or path), and the line from its evidence passage that fits the question. Mark the ones you judge the
   strongest matches, and group them if that helps the user. Search again only when the user asks for more or for a
   different angle; then pass the papers already shown in `filters.exclude_ids`.
5. **Verification tools** — `search_passages` (optionally within given `paper_ids`), `get_paper(section=...)`,
   `exact_search`, `get_citation_neighbors`, `get_research_profile` (returns the key passages; you write the profile)
   — are for checking a specific claim about a candidate when the user asks (does it use dataset X? what is its
   method? who cites it?), not for finding more papers.

## Notes

- `original_query` matters: the service fuses results for the verbatim question into every call, so a narrowed
  `query` cannot lose them. Calls without it treat `query` as the original question.
- `relation_type` values: `any` (default), `baseline` (citation-intent weighted graph; evaluated), and
  `same_problem`, `same_method`, `lineage`, `contradicts` (ranked as `any`; judge the relation yourself).
- A result's `ranks` show which retrieval channels found it (`bm25`, `dense`, `passages`, `graph`, `rerank`,
  `original`). Papers found only by `graph` are citation neighbours of the top hits, often well-known work in the area.
  The first result is pinned (the reranker's top paper) and has `score: null`.
- Every record has `snapshot` (the corpus run the index was built from). New papers appear only after the service
  is rebuilt from a new corpus run.
