"""The configuration the service runs.

Kept as data so the build command, the server, and evaluation all use the same values. Evaluated spec strings
(retrievers.py) are given for traceability:

  any:      pin:1:(F)+(rrf:(F)+(graph:ppr-a0.2:5:F)+(graph:cocite:10:F))
  baseline: pin:1:(F)+(rrf:(F)+(graph:ppr-a0.2:5:F)+(graph:bcocite:10:F))
  F = rerank:qwen3-rr-4b:50:rrf:dense-papers-qwen3-emb-4b*2+bm25-chunks-para-sum3+dense-chunks-para-qwen3-emb-0.6b
"""

from __future__ import annotations

SERVING = {
    "chunking": "para",
    "paper_model": "qwen3-emb-4b",
    "chunk_model": "qwen3-emb-0.6b",
    # passage vectors as searched by the engine: "int8" (quant.py) or "bf16"
    "passage_vectors": "int8",
    "reranker": "qwen3-rr-4b",
    # text fusion F: (channel, weight); chunk channels aggregate passages to papers
    "text_channels": [("dense-papers", 2.0), ("bm25-chunks-sum3", 1.0), ("dense-chunks-max", 1.0)],
    "rrf_k": 60,
    "channel_depth": 200,
    "chunk_depth": 2000,
    "rerank_top": 50,
    # graph channels seeded from F: (method, seeds, options)
    "graph": {
        "any": [("ppr", 5, {"alpha": 0.2}), ("cocite", 10, {})],
        "baseline": [("ppr", 5, {"alpha": 0.2}), ("bcocite", 10, {})],
    },
    "pin": 1,
    "spec": {
        "any": "pin:1:(F)+(rrf:(F)+(graph:ppr-a0.2:5:F)+(graph:cocite:10:F))",
        "baseline": "pin:1:(F)+(rrf:(F)+(graph:ppr-a0.2:5:F)+(graph:bcocite:10:F))",
        "F": "rerank:qwen3-rr-4b:50:rrf:dense-papers-qwen3-emb-4b*2+bm25-chunks-para-sum3+dense-chunks-para-qwen3-emb-0.6b",
    },
}

# relation types -> graph configuration. Only `any` and `baseline` have evaluation data (V2);
# the others use `any` for recall and rely on the LLM judge's relation label.
RELATION_GRAPH = {"any": "any", "baseline": "baseline", "same_problem": "any", "same_method": "any",
                  "lineage": "any", "contradicts": "any"}


def expanded_spec(relation: str) -> str:
    """The full retriever spec string as evaluated (its sha1[:12] names the V2 run files)."""
    f = SERVING["spec"]["F"]
    return SERVING["spec"][RELATION_GRAPH.get(relation, "any")].replace("(F)", f"({f})").replace(":F)", f":{f})")
