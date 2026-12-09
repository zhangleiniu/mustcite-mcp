# Changelog

Each release is exported from the authors' working repository. Changes to the MCP tool interface (names,
parameters, response fields) are listed under "Interface" in every release, since agents and skills depend on it.

## 0.1.4 (2026-12-09)

- Citation markers in passages are resolved through masterset-toolkit's `tei_id` when the corpus has it (toolkit
  d92018a and later; snapshots keep it as `edges.parquet` `ref_tei_id`). Older corpora fall back to the previous
  renumbering. Building passages from d92018a output with 0.1.3 links some markers to the wrong cited paper
  (mostly IJCAI), so rebuild with 0.1.4 if your toolkit is at d92018a or later. `passages_papers` has a new
  `target_map` column (`tei_id` / `renumbering`).
- `exact_search` without `paper_ids` is about 7× faster (2.48 → 0.37 s per call on ~200k papers), with identical results.
- Fixed: a build that reuses every dense vector from the previous build no longer fails.
- GitHub releases are now created by a workflow when a version tag is pushed.

Interface: tool names, parameters and response fields are unchanged.

## 0.1.3 (2026-12-05)

- Server memory: passage texts and the passage BM25 index are memory-mapped, and passage vectors are searched as int8
  (rankings on the authors' development queries change by at most ±0.001). For ~200k papers the server's own memory
  drops from about 42 GB to about 15–18 GB; the mapped files live in the page cache, so a fast disk helps, and the first
  queries after a start are slower (2–4 s) while that cache warms up.
- Builds from 0.1.2 still load: the first start builds the new passage file and int8 vectors next to the build
  (for ~200k papers: about 2.5 minutes and about 15 GB of disk).
- Reloading after a rebuild no longer leaks memory: the server used to keep every engine it had ever loaded.
- `rebuild` finishes the switch itself: after the server reports the new run it writes `PR_SNAPSHOT_RUN_ID` to `.env`
  and deletes superseded `full` builds (new command `paper-retrieval prune [--dry-run]`; `rebuild --no-prune` skips
  it; `--no-reload` touches neither). Each prune records what it removed in `runs/<timestamp>-prune/manifest.json`.
- Optional serving copy for a data root on a hard disk: set `PR_SERVING_ROOT` to a directory on an SSD/NVMe and the
  server reads the files it needs per query (and at start) from copies there (~29 GB for ~200k papers); everything
  else stays in `PR_DATA_ROOT`. `rebuild` makes the copy before the reload, `paper-retrieval serving-copy` makes it by
  hand, `prune` removes copies of older runs. Without a copy the server reads `PR_DATA_ROOT` as before. On the
  authors' machine (data root on a hard disk) cold per-query disk reads fell from 0.52 s to 0.06 s (median), with
  identical answers. `/health` lists the index paths the server loaded under `indexes`.

Interface: tool names, parameters and response fields are unchanged.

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
