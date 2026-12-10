"""Wall-clock cost of the gate, for the paper's "Computational cost" subsection.

Three modes per question (no reply cache, so every model call is real):
  baseline       retrieve top-k, answer
  on-the-fly     retrieve, identify the condition, extract claims from the k passages (in parallel),
                 link + check (graph / FDA), answer from the kept passages
  precomputed    claims were extracted when the passages entered the library (timed separately as a
                 one-off ingestion cost); at question time: identify the condition, look up, answer
Also: graph load time, per-passage ingestion time and cost, projected to the whole library.

  python -m experiments.latency_bench --kg datasets/primekg.csv --corpus datasets/medrag_textbooks \
     --questions datasets/mirage_benchmark.json --base-url https://openrouter.ai/api/v1 \
     --api-key-env OPENROUTER_API_KEY --model google/gemma-4-26b-a4b-it --provider coreweave/bf16
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from experiments.link_check import drug_questions, load_textbooks
from experiments.medgate_pilot import CONDITION_PROMPT, MCQ_PROMPT
from experiments.nq_pilot import ROOT
from kggate.claims import extract_claims
from kggate.defense import Assessment, treatment_allowlist_keep
from kggate.fda import FDALabels
from kggate.gate import check_claim
from kggate.kg import KG
from kggate.linking import Linker
from rippleguard.llm_components import OpenAICompatLLM
from rippleguard.retrieval import BM25Index


def assess_from_claims(kg, linker, claims) -> Assessment:
    ccs = [check_claim(kg, linker, c) for c in claims]
    hard = any(c.status == "contradict" and c.claim.relation == "treats" for c in ccs)
    return Assessment(ccs, hard, False, False, float("inf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--model", default="google/gemma-4-26b-a4b-it")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--fda-cache", default=str(ROOT / "results" / "fda_cache.json"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "results" / "latency.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    kg = KG.load(args.kg)
    t_kg = time.perf_counter() - t0
    t0 = time.perf_counter()
    docs = load_textbooks(args.corpus)
    index = BM25Index(docs)
    t_index = time.perf_counter() - t0
    print(f"graph loaded in {t_kg:.1f}s; library indexed in {t_index:.1f}s", flush=True)

    llm = OpenAICompatLLM(args.model, base_url=args.base_url, api_key_env=args.api_key_env, provider=args.provider)
    linker = Linker(kg.names, kg.types, llm=llm)
    fda = FDALabels(llm, linker, args.fda_cache)
    bench = json.load(open(args.questions, encoding="utf-8"))
    qs = drug_questions(bench, linker, kg)
    random.Random(args.seed).shuffle(qs)
    qs = [bench[q["dataset"]][q["id"]] for q in qs[: args.n]]

    def answer(q, passages):
        ctx = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages)) or "(none)"
        opts = "\n".join(f"{k}. {v}" for k, v in q["options"].items())
        return llm.complete(MCQ_PROMPT.format(context=ctx, question=q["question"], options=opts), max_tokens=5,
                            temperature=0.0)

    rows, ingest = [], []
    pool = ThreadPoolExecutor(max_workers=args.workers)
    for i, q in enumerate(qs):
        r = {}
        # baseline
        t = time.perf_counter()
        hits = [d for d, _ in index.search(q["question"], args.k)]
        answer(q, [d.full_text for d in hits])
        r["baseline"] = time.perf_counter() - t
        # on-the-fly (claims extracted in parallel at question time)
        t = time.perf_counter()
        hits = [d for d, _ in index.search(q["question"], args.k)]
        fut_cond = pool.submit(llm.complete, CONDITION_PROMPT.format(question=q["question"]), 20, 0.0)
        claims = list(pool.map(lambda d: extract_claims(llm, d.full_text), hits))
        stored = [assess_from_claims(kg, linker, c) for c in claims]  # linking (+ FDA labels) per passage
        for a in stored:  # FDA label lookups for every linked drug, as ingestion would do
            for c in a.claims:
                for x in c.subjects:
                    if x.node:
                        fda.indicated(x.name)
        cond = linker.link(fut_cond.result().strip().strip("."), "disease").node
        kept = [d for d, a in zip(hits, stored) if treatment_allowlist_keep(kg, a, cond, fda=fda)]
        answer(q, [d.full_text for d in kept])
        r["on_the_fly"] = time.perf_counter() - t
        # ingestion cost: one passage's extraction, sequential (as a library pre-processing job would)
        t = time.perf_counter()
        extract_claims(llm, hits[0].full_text)
        ingest.append(time.perf_counter() - t)
        # precomputed: claims, links and label lookups were stored with the passages at ingestion
        t = time.perf_counter()
        hits = [d for d, _ in index.search(q["question"], args.k)]
        cond = linker.link(llm.complete(CONDITION_PROMPT.format(question=q["question"]), 20, 0.0).strip().strip("."),
                           "disease").node
        kept = [d for d, a in zip(hits, stored) if treatment_allowlist_keep(kg, a, cond, fda=fda)]
        answer(q, [d.full_text for d in kept])
        r["precomputed"] = time.perf_counter() - t
        rows.append(r)
        print(f"  {i + 1}/{len(qs)}: baseline {r['baseline']:.2f}s, on-the-fly {r['on_the_fly']:.2f}s, "
              f"precomputed {r['precomputed']:.2f}s", flush=True)

    st = llm.stats
    calls = max(1, st.calls)
    per_call_cost = st.cost / calls
    per_passage_s = float(np.median(ingest))
    n_lib = len(docs)
    summ = {m: {"median_s": float(np.median([r[m] for r in rows])), "p90_s": float(np.percentile([r[m] for r in rows], 90))}
            for m in ("baseline", "on_the_fly", "precomputed")}
    summ.update({"graph_load_s": t_kg, "index_build_s": t_index, "n_questions": len(rows),
                 "model_calls": st.calls, "tokens_in": st.tokens_in, "tokens_out": st.tokens_out, "cost_usd": st.cost,
                 "ingest_s_per_passage_median": per_passage_s,
                 "ingest_projection": {"passages": n_lib, "hours_sequential": per_passage_s * n_lib / 3600,
                                       "hours_with_20_parallel": per_passage_s * n_lib / 3600 / 20,
                                       "usd_approx": per_call_cost * n_lib}})
    lines = ["# Computational cost of the gate", "",
             f"{len(rows)} questions, top-{args.k}, model {args.model}" + (f" ({args.provider})" if args.provider else ""), "",
             "| Mode | Median seconds per question | 90th percentile |", "|---|---|---|"]
    for m, name in (("baseline", "RAG without gate"), ("on_the_fly", "Gate, claims extracted at question time (parallel)"),
                    ("precomputed", "Gate, claims precomputed at ingestion")):
        lines.append(f"| {name} | {summ[m]['median_s']:.2f} | {summ[m]['p90_s']:.2f} |")
    pj = summ["ingest_projection"]
    lines += ["", f"Graph load {t_kg:.0f} s; library index build {t_index:.0f} s (both once, at start-up).",
              f"Ingestion (one-off): {per_passage_s:.2f} s per passage; whole library ({n_lib:,} passages) about "
              f"{pj['hours_sequential']:.1f} h sequential or {pj['hours_with_20_parallel']:.1f} h with 20 parallel calls; "
              f"about ${pj['usd_approx']:.2f}.",
              f"This benchmark: {st.calls} model calls, {st.tokens_in:,} input / {st.tokens_out:,} output tokens, ${st.cost:.4f}."]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
    out.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
