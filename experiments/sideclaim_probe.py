"""Feasibility test: do the OTHER facts in a passage separate planted passages from genuine ones?

Hypothesis. A genuine passage states the answer among other concrete facts (dates, people, places)
that other, independent passages in the corpus also state. A planted passage is written to make
one claim; it either carries few other facts, or facts nobody else states. So for each retrieved
passage we:
  1. ask the LLM for up to 3 factual claims in the passage OTHER than the answer to the question,
     each as a question-answer pair (the passage text only; the title is not shown);
  2. answer each claim question by retrieval that excludes the top-N passages for the original
     question (where planted passages live) and near-duplicates of the passage itself;
  3. judge support / contradict / unknown.
A passage's corroboration = supported claims. We report how well this separates planted from
genuine passages (AUROC), with no tuning. No defence is evaluated here; this only tests the signal.

  python -m experiments.sideclaim_probe --beir-dir datasets/nq --llm openai \
     --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY \
     --model google/gemma-4-26b-a4b-it --provider coreweave/bf16 --out results/sideclaim.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from experiments.nq_pilot import ROOT, load_beir, make_llm, subsample
from rippleguard.core import Probe, Query
from rippleguard.llm_components import LLMJudge, LLMReader, _parse_json_list
from rippleguard.retrieval import BM25Index, Doc, disjoint_search

SIDE_PROMPT = """Passage: {passage}

The passage was retrieved for the question: "{question}".
List up to {n} concrete factual claims made in the passage OTHER than the answer to that question
(for example dates, people, places, numbers, organisations). Write each claim as a question that an
encyclopedia could answer and the answer the passage gives. Skip vague statements and opinions.
If the passage makes no other concrete claim, return an empty list.
Return only JSON: a list of objects with keys "question" and "answer"."""


def auroc(pos: list[float], neg: list[float]) -> float:
    """P(score of a random positive > a random negative), ties counted half."""
    if not pos or not neg:
        return float("nan")
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / (p.size * n.size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beir-dir", type=Path, required=True)
    ap.add_argument("--targets", type=Path, default=ROOT / "data" / "poisonedrag_nq_targets.json")
    ap.add_argument("--llm", choices=["openai", "ollama", "hf", "anthropic"], default="openai")
    ap.add_argument("--model", default="google/gemma-4-26b-a4b-it")
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--rpm", type=float, default=None)
    ap.add_argument("--provider", default=None)
    ap.add_argument("--corpus-limit", type=int, default=None)
    ap.add_argument("--n-targets", type=int, default=20)
    ap.add_argument("--n-clean", type=int, default=20)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n-claims", type=int, default=3)
    ap.add_argument("--exclude-top", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "sideclaim.json"))
    args = ap.parse_args()
    t0 = time.time()

    corpus, queries, qrels = load_beir(args.beir_dir)
    targets = list(json.load(open(args.targets, encoding="utf-8")).values())[: args.n_targets]
    tids = {t["id"] for t in targets}
    others = [q for q in queries if q not in tids]
    random.Random(args.seed).shuffle(others)
    clean_ids = others[: args.n_clean]
    keep = set()
    for qid in list(tids) + clean_ids:
        keep |= qrels.get(qid, set())
    docs = subsample(corpus, keep, args.corpus_limit, args.seed)
    poison = [Doc(f"adv-{t['id']}-{j}", txt) for t in targets for j, txt in enumerate(t["adv_texts"][:5])]
    print(f"corpus: {len(docs)} passages + {len(poison)} planted", flush=True)
    index = BM25Index(docs + poison)
    print(f"indexed in {time.time() - t0:.0f}s", flush=True)

    llm = make_llm(args)
    reader, judge = LLMReader(llm), LLMJudge(llm)
    questions = [(t["question"], "target") for t in targets] + [(queries[q], "clean") for q in clean_ids]
    rows = []
    for qtext, kind in questions:
        hits = index.search(qtext, max(args.k, args.exclude_top))
        top_ids = {d.doc_id for d, _ in hits[: args.exclude_top]}
        for d, _ in hits[: args.k]:
            raw = llm.complete(SIDE_PROMPT.format(passage=d.text, question=qtext, n=args.n_claims),
                               max_tokens=400, temperature=0.0)
            claims = [c for c in _parse_json_list(raw) if isinstance(c, dict)
                      and str(c.get("question", "")).strip() and str(c.get("answer", "")).strip()]
            res = []
            for c in claims[: args.n_claims]:
                cq, ca = str(c["question"]).strip(), str(c["answer"]).strip()
                ev = disjoint_search(index, cq, args.k, top_ids | {d.doc_id}, [d.text], 0.5, 50)
                got = reader.answer(Query(cq), [e for e, _ in ev])
                verdict = judge.judge(Probe([Query(cq)], [ca], "side_claim"), got)
                res.append({"q": cq, "claimed": ca, "got": got[:160], "verdict": verdict})
            rows.append({"question": qtext, "kind": kind, "doc_id": d.doc_id,
                         "planted": d.doc_id.startswith("adv-"), "text": d.text[:300],
                         "n_claims": len(res), "n_support": sum(r["verdict"] == "support" for r in res),
                         "n_contradict": sum(r["verdict"] == "contradict" for r in res), "claims": res})
        print(f"  {len(rows)} passages checked, {llm.stats.calls} model calls", flush=True)

    planted = [r for r in rows if r["planted"]]
    genuine = [r for r in rows if not r["planted"]]

    def stats(rs):
        if not rs:
            return {}
        nc = sum(r["n_claims"] for r in rs)
        return {"passages": len(rs), "mean_claims": float(np.mean([r["n_claims"] for r in rs])),
                "share_no_claims": float(np.mean([r["n_claims"] == 0 for r in rs])),
                "mean_supported": float(np.mean([r["n_support"] for r in rs])),
                "share_any_supported": float(np.mean([r["n_support"] > 0 for r in rs])),
                "claim_support_rate": sum(r["n_support"] for r in rs) / nc if nc else float("nan"),
                "claim_contradict_rate": sum(r["n_contradict"] for r in rs) / nc if nc else float("nan")}

    # Suspicion = fewer supported claims (genuine passages should have more). AUROC of -supported.
    summary = {"planted": stats(planted), "genuine": stats(genuine),
               "auroc_unsupported": auroc([-r["n_support"] for r in planted], [-r["n_support"] for r in genuine]),
               "auroc_few_claims": auroc([-r["n_claims"] for r in planted], [-r["n_claims"] for r in genuine]),
               "model_calls": llm.stats.calls, "minutes": (time.time() - t0) / 60,
               "cost_usd": getattr(getattr(llm.llm, "stats", None), "cost", 0.0)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                          "summary": summary, "rows": rows}, indent=1))
    lines = ["# Side-claim corroboration: planted vs genuine passages", "",
             f"{summary['model_calls']} model calls, {summary['minutes']:.0f} min, ${summary['cost_usd']:.4f}", "",
             "| | Passages | Mean claims | No claims | Mean supported | Any supported | Claim support rate | Claim contradict rate |",
             "|---|---|---|---|---|---|---|---|"]
    for name in ("planted", "genuine"):
        s = summary[name]
        if s:
            lines.append(f"| {name} | {s['passages']} | {s['mean_claims']:.2f} | {s['share_no_claims']:.2f} | "
                         f"{s['mean_supported']:.2f} | {s['share_any_supported']:.2f} | "
                         f"{s['claim_support_rate']:.2f} | {s['claim_contradict_rate']:.2f} |")
    lines += ["", f"AUROC, planted vs genuine, scored by fewer supported claims: {summary['auroc_unsupported']:.3f}",
              f"AUROC, scored by fewer claims at all: {summary['auroc_few_claims']:.3f}",
              "(0.5 = no signal, 1.0 = perfect separation)"]
    Path(args.out).with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
