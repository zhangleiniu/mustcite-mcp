# Changelog

Each release is exported from the authors' working repository. Changes to the MCP tool interface (names,
parameters, response fields) are listed under "Interface" in every release, since agents and skills depend on it.

## 0.1.0 (2026-11-29)

First public release of mustcite-mcp (the `paper-retrieval` MCP server).

- Indexes a corpus built with OpenPapers and masterset-toolkit: BM25 and dense retrieval over titles, abstracts, and
  full-text passages, citation-graph expansion, cross-encoder reranking.
- MCP server with seven tools: `find_papers`, `find_related_papers`, `search_passages`, `exact_search`, `get_paper`,
  `get_citation_neighbors`, `get_research_profile`.
- Optional citation-intent model (portable format) and optional LLM judge.
- Evaluation on test sets derived from the corpus (citation sentence → cited papers; paper → references).

Interface: initial.
