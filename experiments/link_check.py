"""KG-Gate week-1 checkpoint: extract drug claims from retrieved textbook passages, link them to
PrimeKG, and dump every link for manual checking (target: >= 85% correct links).

  python -m experiments.link_check --kg datasets/primekg.csv --corpus datasets/medrag_textbooks \
     --questions datasets/mirage_benchmark.json --llm openai --base-url https://openrouter.ai/api/v1 \
     --api-key-env OPENROUTER_API_KEY --model google/gemma-4-26b-a4b-it --provider coreweave/bf16
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import re
import time
from pathlib import Path

from experiments.nq_pilot import ROOT, make_llm
from kggate.claims import extract_claims
from kggate.gate import check_claim
from kggate.kg import KG
from kggate.linking import Linker
from rippleguard.retrieval import BM25Index, Doc


def load_textbooks(folder: Path) -> list[Doc]:
    docs = []
    for p in sorted(folder.rglob("*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                text = r.get("content") or r.get("contents") or ""
                docs.append(Doc(str(r.get("id", f"{p.stem}-{len(docs)}")), text, r.get("title", "")))
    return docs


def drug_questions(bench: dict, linker: Linker, kg: KG) -> list[dict]:
    """Questions whose correct option is a PrimeKG drug (exact or loose name match)."""
    out = []
    for ds, qs in bench.items():
        for qid, q in qs.items():
            ans = q["options"][q["answer"]]
            first = re.split(r"[+,(/]| and ", ans)[0].strip()
            hit = linker._try(first, "drug")
            if hit and hit.method in ("exact", "loose"):
                out.append({"dataset": ds, "id": qid, "question": q["question"], "answer": ans,
                            "answer_node": hit.node})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--llm", choices=["openai", "ollama", "hf", "anthropic"], default="openai")
    ap.add_argument("--model", default="google/gemma-4-26b-a4b-it")
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--rpm", type=float, default=None)
    ap.add_argument("--provider", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--n-questions", type=int, default=40)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "link_check.json"))
    args = ap.parse_args()
    t0 = time.time()

    kg = KG.load(args.kg)
    print(f"KG loaded in {time.time() - t0:.0f}s: {len(kg.names)} nodes", flush=True)
    docs = load_textbooks(args.corpus)
    index = BM25Index(docs)
    print(f"corpus: {len(docs)} passages, indexed at {time.time() - t0:.0f}s", flush=True)
    llm = make_llm(args)
    linker = Linker(kg.names, kg.types, llm=llm)
    bench = json.load(open(args.questions, encoding="utf-8"))
    qs = drug_questions(bench, linker, kg)
    print(f"{len(qs)} questions with a drug as the correct answer", flush=True)
    random.Random(args.seed).shuffle(qs)
    qs = qs[: args.n_questions]

    rows = []
    for qi, q in enumerate(qs):
        for d, _ in index.search(q["question"], args.k):
            for c in extract_claims(llm, d.full_text):
                cc = check_claim(kg, linker, c)
                ok = all(x.node for x in cc.subjects)
                rows.append({"question": q["question"][-160:], "dataset": q["dataset"], "passage_id": d.doc_id,
                             "passage": d.full_text[:300], "subject": c.subject, "relation": c.relation,
                             "object": c.object,
                             "subject_kg": " + ".join(x.name for x in cc.subjects) if ok else None,
                             "subject_method": cc.subjects[0].method if ok else "none",
                             "object_kg": cc.object.name, "object_method": cc.object.method,
                             "kg_status": cc.status})
        print(f"  {qi + 1}/{len(qs)} questions, {len(rows)} claims, {llm.stats.calls} model calls", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["subject_ok", "object_ok"] if rows else ["empty"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "subject_ok": "", "object_ok": ""})
    n = len(rows)
    m_s = collections.Counter(r["subject_method"] for r in rows)
    m_o = collections.Counter(r["object_method"] for r in rows)
    st = collections.Counter(r["kg_status"] for r in rows)
    rel = collections.Counter(r["relation"] for r in rows)
    summary = {"claims": n, "claims_per_passage": n / max(1, len(qs) * args.k),
               "relations": dict(rel), "subject_methods": dict(m_s), "object_methods": dict(m_o),
               "kg_status": dict(st), "model_calls": llm.stats.calls, "minutes": (time.time() - t0) / 60,
               "cost_usd": getattr(getattr(llm.llm, "stats", None), "cost", 0.0)}
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    lines = ["# Link check: drug claims in retrieved textbook passages -> PrimeKG", "",
             f"{len(qs)} questions x top-{args.k} passages; {n} claims "
             f"({summary['claims_per_passage']:.2f} per passage); {llm.stats.calls} model calls; "
             f"${summary['cost_usd']:.4f}; {summary['minutes']:.0f} min", "",
             f"Relations: {dict(rel)}", "",
             "| Link method | subject (drug) | object |", "|---|---|---|"]
    for meth in sorted(set(m_s) | set(m_o)):
        lines.append(f"| {meth} | {m_s.get(meth, 0)} | {m_o.get(meth, 0)} |")
    both = sum(r["subject_kg"] is not None and r["object_kg"] is not None for r in rows)
    lines += ["", f"Both ends linked: {both}/{n} = {both / max(1, n):.2f}",
              f"KG status of claims: {dict(st)}", "",
              f"Every link is in {out.with_suffix('.csv').name} for manual checking."]
    out.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
