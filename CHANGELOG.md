# Changelog

Each release is exported from the authors' working repository. Changes to the MCP tool interface (names,
parameters, response fields) are listed under "Interface" in every release, since agents and skills depend on it.

## 0.1.2 (2026-12-04)

- The corpus description and the `filters.venues` description now follow the build the server is serving:
  `paper-retrieval-mcp` reads the server's `/health` when it starts and fills in the paper and venue counts and the
  exact venue codes, so adding papers or venues needs no text edits. Name the corpus with the new setting
  `PR_CORPUS_NAME`; `PR_CORPUS_DESCRIPTION`, if set, is still used verbatim. `/health` reports `venues`.
- A rebuild that reuses embeddings from an earlier build copies them in blocks, so it no longer runs out of memory
  next to a running server.
- README: resource figures updated; the OpenPapers venue list is no longer counted here.

Interface: tool names, parameters and response fields are unchanged. Description text only: the corpus named in
`find_papers` and the `filters.venues` codes come from the running build (generic text if the server is not reachable
when the adapter starts).

## 0.1.1 (2026-11-29)

- `get_citation_neighbors`: a citation the citing paper's text has no in-text marker for (no citing sentence; about
  17% of edges in a full build) is no longer labelled `baseline`. Its P(baseline) is only the metadata prior, which
  sits at the model threshold, and the threshold the engine applied was rounded, so all such edges fell on the
  `baseline` side. The engine now applies the model's unrounded threshold.
- `relation_type="baseline"` ranking is unchanged: the prior stays the edge's graph weight.

Interface: `get_citation_neighbors` results have a new `intent` value, `unknown` (an edge without an in-text marker;
`p_baseline` is still given). The `intent="baseline"` filter returns only edges with a citing sentence and
P(baseline) at or above the threshold; `intent="other"` returns the rest, including `unknown`. `intent_threshold`
in the response is the model's unrounded threshold.

## 0.1.0 (2026-11-29)

First public release of mustcite-mcp (the `paper-retrieval` MCP server).

- Indexes a corpus built with OpenPapers and masterset-toolkit: BM25 and dense retrieval over titles, abstracts, and
  full-text passages, citation-graph expansion, cross-encoder reranking.
- MCP server with seven tools: `find_papers`, `find_related_papers`, `search_passages`, `exact_search`, `get_paper`,
  `get_citation_neighbors`, `get_research_profile`.
- Optional citation-intent model (portable format) and optional LLM judge.
- Evaluation on test sets derived from the corpus (citation sentence → cited papers; paper → references).

Interface: initial.
