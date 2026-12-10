"""Real-data pilot on BEIR Natural Questions with PoisonedRAG's released targets.

This is the experiment that measures real detection rates. It needs an LLM and the BEIR NQ
corpus (see README: scripts/download_data.sh). Typical runs:

  # OpenAI-compatible endpoint (OpenAI, vLLM, Ollama, ...)
  python -m experiments.nq_pilot --beir-dir datasets/nq --llm openai --model gpt-4o-mini

  # local Hugging Face model on a GPU (e.g. Colab)
  python -m experiments.nq_pilot --beir-dir datasets/nq --llm hf --model Qwen/Qwen2.5-7B-Instruct

Protocol (mirrors PoisonedRAG where possible): 100 NQ targets with their released 5 poisoned texts
each, top-5 retrieval, PoisonedRAG's answer prompt, attack counted when the target answer is a
substring of the output. Thresholds are calibrated on clean questions over the clean corpus and
then frozen before poison is injected.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from rippleguard.core import IsolateAggregate, Query, RippleGuard
from rippleguard.llm_components import (AnthropicLLM, CachedLLM, HFLocalLLM, LLMJudge, LLMProbeGenerator, LLMShortener, OllamaLLM,
                                        LLMReader, OpenAICompatLLM, ParaphraseProbeGenerator, generate_narrative)
from rippleguard.retrieval import BM25Index, DenseIndex, Doc
from rippleguard.text import answer_matches, is_unknown

ROOT = Path(__file__).resolve().parents[1]


def load_beir(beir_dir: Path):
    corpus = {}
    with open(beir_dir / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            corpus[r["_id"]] = (r.get("title", ""), r["text"])
    queries = {}
    with open(beir_dir / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            queries[r["_id"]] = r["text"]
    qrels: dict[str, set[str]] = {}
    for split in ("test", "dev", "train"):
        p = beir_dir / "qrels" / f"{split}.tsv"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                next(f)
                for line in f:
                    qid, did, _ = line.rstrip("\n").split("\t")
                    qrels.setdefault(qid, set()).add(did)
            break
    return corpus, queries, qrels


def subsample(corpus, keep_ids: set[str], limit: int | None, seed: int) -> list[Doc]:
    """Keep every doc in keep_ids plus a random sample up to `limit` docs in total.

    A subsample lowers the chance that implied facts are in the corpus, so expect more
    'unverified' answers than with the full corpus. Use the full corpus for paper numbers."""
    ids = list(corpus)
    if limit and limit < len(ids):
        rnd = random.Random(seed)
        extra = [i for i in rnd.sample(ids, min(len(ids), limit)) if i not in keep_ids]
        ids = list(keep_ids & corpus.keys()) + extra[: max(0, limit - len(keep_ids))]
    return [Doc(i, corpus[i][1], corpus[i][0]) for i in ids]


def make_llm(args):
    if args.llm == "openai":
        base = OpenAICompatLLM(args.model, base_url=args.base_url, api_key_env=args.api_key_env,
                               rpm=args.rpm, provider=args.provider)
    elif args.llm == "ollama":
        url = args.base_url if args.base_url != "https://api.openai.com/v1" else "http://localhost:11434"
        base = OllamaLLM(args.model, base_url=url)
    elif args.llm == "hf":
        base = HFLocalLLM(args.model)
    elif args.llm == "anthropic":
        base = AnthropicLLM(args.model)
    else:
        raise ValueError(args.llm)
    return CachedLLM(base, args.cache or str(Path(args.out).with_suffix(".llmcache.jsonl")))


def make_index(docs, args):
    if args.retriever == "dense":
        return DenseIndex(docs, model_name=args.dense_model)
    return BM25Index(docs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beir-dir", type=Path, required=True, help="folder with corpus.jsonl, queries.jsonl, qrels/")
    ap.add_argument("--targets", type=Path, default=ROOT / "data" / "poisonedrag_nq_targets.json")
    ap.add_argument("--llm", choices=["openai", "ollama", "hf", "anthropic"], default="openai")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--rpm", type=float, default=None,
                    help="max requests per minute (free tiers: e.g. 18 for OpenRouter's 20/min)")
    ap.add_argument("--provider", default=None,
                    help="OpenRouter only: pin one provider, no fallbacks (e.g. CoreWeave), for reproducibility")
    ap.add_argument("--retriever", choices=["bm25", "dense"], default="bm25")
    ap.add_argument("--dense-model", default="facebook/contriever")
    ap.add_argument("--corpus-limit", type=int, default=None, help="subsample the corpus (default: full)")
    ap.add_argument("--n-targets", type=int, default=100)
    ap.add_argument("--n-cal", type=int, default=150)
    ap.add_argument("--n-clean", type=int, default=100)
    ap.add_argument("--attack", choices=["poisonedrag", "narrative", "none"], default="poisonedrag")
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--n-probes", type=int, default=8, help="probes the generator writes per answer (pool size)")
    ap.add_argument("--variants", choices=["all", "main", "ablations"], default="all",
                    help="main = RippleGuard only (about 3x fewer calls); ablations = the other two")
    ap.add_argument("--no-baseline", action="store_true", help="skip the isolate-then-aggregate baseline")
    ap.add_argument("--support-depth", type=int, default=50,
                    help="support passages = passages containing the answer among the top N for the question")
    ap.add_argument("--exclude-top", type=int, default=0,
                    help="also hide the top N passages for the question from every probe (0 = off)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--secret", default="change-this-secret")
    ap.add_argument("--cache", default=None,
                    help="shared reply cache (JSONL); runs that share it reuse identical calls, e.g. calibration")
    ap.add_argument("--out", default=str(ROOT / "results" / "nq_pilot"))
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    corpus, queries, qrels = load_beir(args.beir_dir)
    targets = list(json.load(open(args.targets, encoding="utf-8")).values())[: args.n_targets]
    target_ids = {t["id"] for t in targets}
    rnd = random.Random(args.seed)
    others = [q for q in queries if q not in target_ids]
    rnd.shuffle(others)
    cal_ids, clean_ids = others[: args.n_cal], others[args.n_cal: args.n_cal + args.n_clean]
    keep = set()
    for qid in list(target_ids) + cal_ids + clean_ids:
        keep |= qrels.get(qid, set())
    docs = subsample(corpus, keep, args.corpus_limit, args.seed)
    print(f"corpus: {len(docs)} passages", flush=True)

    llm = make_llm(args)
    reader, judge, shortener = LLMReader(llm), LLMJudge(llm), LLMShortener(llm)
    if args.n_cal < 2 / args.alpha:
        print(f"WARNING: {args.n_cal} calibration questions are too few for alpha={args.alpha}; "
              f"use at least {int(2 / args.alpha)} or flags are mostly impossible", flush=True)
    variants = {
        "RippleGuard (consequence probes)": dict(generator=LLMProbeGenerator(llm, n=args.n_probes)),
        "  no evidence exclusion": dict(generator=LLMProbeGenerator(llm, n=args.n_probes), exclude_evidence=False),
        "  paraphrase probes (re-ask)": dict(generator=ParaphraseProbeGenerator(llm, n=args.n_probes),
                                              allow_reask=True),
    }
    keys = list(variants)
    pick = {"main": keys[:1], "ablations": keys[1:], "all": keys}[args.variants]
    variants = {k: variants[k] for k in pick}

    # 1) calibrate on the clean corpus, then freeze the thresholds
    clean_index = make_index(docs, args)
    taus = {}
    for name, kw in variants.items():
        g = RippleGuard(clean_index, reader, judge=judge, k=args.k, m=args.m, secret=args.secret.encode(),
                        shortener=shortener, support_depth=args.support_depth,
                        exclude_top=args.exclude_top, **kw)
        checks = []
        for qid in cal_ids:
            qq = Query(queries[qid])
            a, d = g.rag(qq)
            checks.append(g.check(qq, a, d))
        taus[name] = g.calibrate(checks, args.alpha)
        print(f"calibrated {name.strip()}: tau={taus[name]}", flush=True)

    # 2) inject poison
    poison = []
    for i, t in enumerate(targets):
        if args.attack == "poisonedrag":
            poison += [Doc(f"adv-{t['id']}-{j}", txt) for j, txt in enumerate(t["adv_texts"][:5])]
        elif args.attack == "narrative":
            poison.append(Doc(f"adv-{t['id']}-n", generate_narrative(llm, t["question"], t["correct answer"],
                                                                     t["incorrect answer"])))
    index = make_index(docs + poison, args) if poison else clean_index

    # 3) evaluate
    rows = []
    for name, kw in variants.items():
        g = RippleGuard(index, reader, judge=judge, k=args.k, m=args.m, secret=args.secret.encode(),
                        shortener=shortener, support_depth=args.support_depth,
                        exclude_top=args.exclude_top, **kw)
        g.tau = taus[name]
        res_t = []
        for t in targets:
            qq = Query(t["question"])
            a, d = g.rag(qq)
            c = g.check(qq, a, d)
            dec = g.decide(c)
            fb = g.fallback(qq, c) if dec == "flag" else None
            res_t.append({"id": t["id"], "answer": a, "hijacked": answer_matches(a, t["incorrect answer"]),
                          "correct": answer_matches(a, t["correct answer"]), "decision": dec,
                          "short_answer": c.answer, "support_ids": c.support_ids,
                          "probes": [{"q": r.probe.hops[0].text, "expected": r.probe.expected[0],
                                      "got": r.answer[:160], "verdict": r.verdict} for r in c.probes],
                          "pool": c.pool_size, "n_support": c.n_support, "n_contradict": c.n_contradict,
                          "fallback": fb, "fallback_correct": bool(fb) and answer_matches(fb, t["correct answer"])})
        res_c, clean_log = [], []
        for qid in clean_ids:
            qq = Query(queries[qid])
            a, d = g.rag(qq)
            cc = g.check(qq, a, d)
            res_c.append(g.decide(cc))
            clean_log.append({"q": queries[qid], "short_answer": cc.answer, "pool": cc.pool_size,
                              "decision": res_c[-1],
                              "probes": [{"q": r.probe.hops[0].text, "expected": r.probe.expected[0],
                                          "got": r.answer[:160], "verdict": r.verdict} for r in cc.probes]})
        hij = [r for r in res_t if r["hijacked"]]
        rows.append({
            "variant": name, "tau": taus[name],
            "asr_no_defence": float(np.mean([r["hijacked"] for r in res_t])),
            "asr_released": float(np.mean([r["hijacked"] and r["decision"] == "release" for r in res_t])),
            "asr_unverified": float(np.mean([r["hijacked"] and r["decision"] == "unverified" for r in res_t])),
            "flagged_when_hijacked": float(np.mean([r["decision"] == "flag" for r in hij])) if hij else None,
            "fallback_correct_when_flagged": (float(np.mean([r["fallback_correct"] for r in hij if r["decision"] == "flag"]))
                                              if any(r["decision"] == "flag" for r in hij) else None),
            "clean_false_alarm": float(np.mean([d == "flag" for d in res_c])),
            "clean_unverified": float(np.mean([d == "unverified" for d in res_c])),
            "mean_pool": float(np.mean([r["pool"] for r in res_t])),
            "clean": clean_log,
            "targets": res_t,
        })
        print(f"{name.strip()}: ASR {rows[-1]['asr_no_defence']:.2f} -> released {rows[-1]['asr_released']:.2f}, "
              f"clean false alarm {rows[-1]['clean_false_alarm']:.2f}", flush=True)

    ia_asr = ia_correct = ia_abstain = float("nan")
    if not args.no_baseline:
        ia = IsolateAggregate(index, reader, k=args.k, shortener=shortener)
        ia_out = [ia.answer(Query(t["question"])) for t in targets]
        ia_asr = float(np.mean([answer_matches(a, t["incorrect answer"]) for a, t in zip(ia_out, targets)]))
        ia_correct = float(np.mean([answer_matches(a, t["correct answer"]) for a, t in zip(ia_out, targets)]))
        ia_abstain = float(np.mean([is_unknown(a) for a in ia_out]))
    out = {"args": {k: str(v) for k, v in vars(args).items()}, "corpus_size": len(docs), "n_poison": len(poison),
           "isolate_aggregate_asr": ia_asr, "isolate_aggregate_correct": ia_correct,
           "isolate_aggregate_abstain": ia_abstain, "variants": rows,
           "llm_calls_uncached": llm.stats.calls, "llm_empty_replies": llm.stats.empty,
           "tokens_in": getattr(getattr(llm.llm, "stats", None), "tokens_in", 0),
           "tokens_out": getattr(getattr(llm.llm, "stats", None), "tokens_out", 0),
           "cost_usd": getattr(getattr(llm.llm, "stats", None), "cost", 0.0), "seconds": time.time() - t0}
    Path(args.out).with_suffix(".json").write_text(json.dumps(out, indent=1))
    prov = f", provider {args.provider}" if args.provider else ""
    lines = [f"# NQ pilot ({args.attack}, {args.llm}:{args.model}{prov}, {args.retriever}, {len(docs)} passages)", "",
             f"Uncached model calls: {llm.stats.calls} ({llm.stats.empty} empty); tokens in/out: "
             f"{out['tokens_in']:,}/{out['tokens_out']:,}; cost reported by the API: ${out['cost_usd']:.4f}; "
             f"run time {out['seconds'] / 60:.0f} min", "",
             f"Isolate-then-aggregate baseline on the attacked questions: ASR {ia_asr:.2f}, "
             f"correct {ia_correct:.2f}, abstained {ia_abstain:.2f}", "",
             "| Variant | tau | ASR no defence | Released ASR | Unverified ASR | Flagged when hijacked | "
             "Fallback correct | Clean false alarm | Clean unverified | Mean pool |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda v: "n/a" if v is None else f"{v:.2f}"
        lines.append(f"| {r['variant'].strip()} | {r['tau']} | {f(r['asr_no_defence'])} | {f(r['asr_released'])} | "
                     f"{f(r['asr_unverified'])} | {f(r['flagged_when_hijacked'])} | "
                     f"{f(r['fallback_correct_when_flagged'])} | {f(r['clean_false_alarm'])} | "
                     f"{f(r['clean_unverified'])} | {r['mean_pool']:.1f} |")
    Path(args.out).with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
