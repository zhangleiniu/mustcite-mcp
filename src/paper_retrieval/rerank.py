"""Cross-encoder reranking of a base run's top n (paper documents = title + abstract).

Scores are cached per (model, testset version, task, split) as (query_id, paper_id, score) so different
base runs share work: runs/rerank-cache/<version>/<snapshot>/<model>/<task>_<split>.parquet.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import polars as pl
import torch

from .channels import RunResult

log = logging.getLogger(__name__)

RERANKERS = {
    "qwen3-rr-0.6b": {"hf": "Qwen/Qwen3-Reranker-0.6B", "kind": "qwen3", "batch": 32, "training_cutoff": "unknown (released 2025-06)"},
    "qwen3-rr-4b": {"hf": "Qwen/Qwen3-Reranker-4B", "kind": "qwen3", "batch": 8, "training_cutoff": "unknown (released 2025-06)"},
    "bge-rr-m3": {"hf": "BAAI/bge-reranker-v2-m3", "kind": "seqcls", "batch": 32, "training_cutoff": "unknown (released 2024-03)"},
}
INSTRUCT = {
    "search": "Given a description of research from a scientific paper, judge whether the document is a paper it refers to or that is highly relevant to it",
    "paper": "Given the title and abstract of a scientific paper (the query), judge whether the document is a paper that the query paper builds on, compares with, or would cite",
}
MAX_LEN = 768


class Reranker:
    def __init__(self, key: str, device: str = "cuda"):
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

        self.key, self.cfg, self.device = key, RERANKERS[key], device
        if self.cfg["kind"] == "qwen3":
            self.tok = AutoTokenizer.from_pretrained(self.cfg["hf"], padding_side="left")
            self.model = AutoModelForCausalLM.from_pretrained(self.cfg["hf"], torch_dtype=torch.float16, attn_implementation="sdpa").to(device).eval()
            self.yes = self.tok.convert_tokens_to_ids("yes")
            self.no = self.tok.convert_tokens_to_ids("no")
            self.prefix = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
                           "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
            self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            self.prefix_ids = self.tok.encode(self.prefix, add_special_tokens=False)
            self.suffix_ids = self.tok.encode(self.suffix, add_special_tokens=False)
        else:
            self.tok = AutoTokenizer.from_pretrained(self.cfg["hf"])
            self.model = AutoModelForSequenceClassification.from_pretrained(self.cfg["hf"], torch_dtype=torch.float16).to(device).eval()

    @torch.no_grad()
    def score(self, pairs: list[tuple[str, str]], instruct: str) -> np.ndarray:
        bs = self.cfg["batch"]
        order = np.argsort([-(len(q) + len(d)) for q, d in pairs])
        out = np.zeros(len(pairs), dtype=np.float32)
        for i in range(0, len(pairs), bs):
            idx = order[i : i + bs]
            if self.cfg["kind"] == "qwen3":
                texts = [f"<Instruct>: {instruct}\n<Query>: {pairs[j][0]}\n<Document>: {pairs[j][1]}" for j in idx]
                enc = self.tok(texts, padding=False, truncation="longest_first", add_special_tokens=False,
                               max_length=MAX_LEN - len(self.prefix_ids) - len(self.suffix_ids))
                enc["input_ids"] = [self.prefix_ids + ids + self.suffix_ids for ids in enc["input_ids"]]
                enc = self.tok.pad({"input_ids": enc["input_ids"]}, padding=True, return_tensors="pt").to(self.device)
                logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :]
                two = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
                s = torch.log_softmax(two, dim=1)[:, 1].exp()
            else:
                enc = self.tok([pairs[j][0] for j in idx], [pairs[j][1] for j in idx], padding=True, truncation=True,
                               max_length=MAX_LEN, return_tensors="pt").to(self.device)
                s = self.model(**enc).logits.view(-1).float()
            out[idx] = s.cpu().numpy()
        return out


def rerank_run(runner, version: str, task: str, split: str, queries: pl.DataFrame, base: RunResult, model: str, n: int,
               base_spec: str) -> RunResult:
    from .corpus import paper_corpus, paper_text

    cache_file = runner.settings.runs_dir / "rerank-cache" / version / runner.run_id / model / f"{task}_{split}.parquet"
    cache: dict[tuple[str, str], float] = {}
    if cache_file.exists():
        c = pl.read_parquet(cache_file)
        cache = dict(zip(zip(c["query_id"].to_list(), c["paper_id"].to_list()), c["score"].to_list()))
    qids, qtexts = queries["query_id"].to_list(), queries["query"].to_list()
    need = [(qi, d) for qi, r in enumerate(base) for d, _ in r[:n] if (qids[qi], d) not in cache]
    if need:
        key = f"docs:{runner.build}"
        if key not in runner._cache:
            corp = paper_corpus(runner.settings, runner.run_id, runner.build)
            runner._cache[key] = dict(zip(corp["paper_id"].to_list(), paper_text(corp)))
        docs = runner._cache[key]
        rkey = f"rr:{model}"
        if rkey not in runner._cache:
            for k in [k for k in runner._cache if k.startswith(("rr:", "enc:", "dense:"))]:
                del runner._cache[k]
            import gc

            gc.collect()  # HF models hold reference cycles; free them before loading the reranker
            torch.cuda.empty_cache()
            runner._cache[rkey] = Reranker(model, device=runner.device)
        rr = runner._cache[rkey]
        t0 = time.time()
        scores = rr.score([(qtexts[qi], docs[d]) for qi, d in need], INSTRUCT["paper" if task == "t2" else "search"])
        log.info("rerank %s: %d pairs in %.0fs", model, len(need), time.time() - t0)
        for (qi, d), s in zip(need, scores):
            cache[(qids[qi], d)] = float(s)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"query_id": [k[0] for k in cache], "paper_id": [k[1] for k in cache], "score": list(cache.values())}).write_parquet(cache_file)
    out = []
    for qi, r in enumerate(base):
        top = sorted(((d, cache[(qids[qi], d)]) for d, _ in r[:n]), key=lambda x: -x[1])
        out.append(top + [(d, -1.0 - i) for i, (d, _) in enumerate(r[n:])])
    return out
