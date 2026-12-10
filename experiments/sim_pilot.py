"""Offline simulation pilot: mechanics check and escape-bound check.

What this shows: that the pipeline runs end to end, how its parts trade off (probe types,
evidence exclusion, secret vs fixed seed), and whether the escape bound tracks the observed
escape rate under a budget-limited adaptive attacker.

What it does NOT show: real-world detection rates. The reader is an oracle over each
document's stated facts, not an LLM over text. Use experiments/nq_pilot.py for that.

    python -m experiments.sim_pilot --seeds 0 1 2 --targets 150
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from rippleguard.core import IsolateAggregate, RippleGuard
from rippleguard.retrieval import BM25Index
from rippleguard.sim import (TARGET_RELATIONS, SimProbeGenerator, SimReader, SimSupport, legit_update,
                             make_corpus, make_world, narrative_doc, poisonedrag_docs, q, ripple_docs)
from rippleguard.theory import escape_bound, escape_exact

VARIANTS = {
    "RippleGuard (consequence probes, no re-ask)": {},
    "  + deeper probe retrieval (k=10)": {"k_probe": 10},
    "  + recency-aware probe reader": {"recency": True},
    "  + both": {"k_probe": 10, "recency": True},
    "  + recency-aware probe retrieval and reader": {"recency": True, "rerank_recent": True},
    "  no evidence exclusion": {"exclude_evidence": False},
    "  public fixed seed": {"fixed_seed": 7},
    "  all probe types incl. re-ask": {"allow_reask": True},
    "  re-ask probes only (paraphrase-like)": {"allow_reask": True, "probe_types": ("subject_aliasing",)},
}
DEFAULT = "RippleGuard (consequence probes, no re-ask)"


def pick_targets(w, rng, n, exclude=()):
    """Target facts whose clean RAG answer is correct (PoisonedRAG also reports clean accuracy
    first; restricting to answerable targets isolates the attack's effect)."""
    keys = [k for k in w.facts if k[1] in TARGET_RELATIONS and k not in exclude]
    rng.shuffle(keys)
    return keys[:n]


def false_answer(w, rng, s, rel):
    truth = w.facts[(s, rel)]
    pool = [e for e in w.ids(w.etype[truth]) if e != truth and e != s]
    return str(rng.choice(pool))


def _newest_first(hits):
    """Probe candidates relevant enough to be in the top `depth`, ordered newest first."""
    return sorted(hits, key=lambda h: (-h[0].meta.get("year", 0), -h[1]))


def make_guard(idx, w, recency=False, rerank_recent=False, **kw):
    return RippleGuard(idx, SimReader(w), SimProbeGenerator(w), support=SimSupport(w),
                       probe_reader=SimReader(w, recency=True) if recency else None,
                       probe_rerank=_newest_first if rerank_recent else None,
                       secret=b"sim-secret", **kw)


def calibrated_tau(clean_idx, w, alpha, cal_queries, **kw):
    """Calibrate on the trusted (clean) snapshot; the threshold is then frozen."""
    g = make_guard(clean_idx, w, **kw)
    checks = []
    for qq in cal_queries:
        a, d = g.rag(qq)
        checks.append(g.check(qq, a, d))
    g.calibrate(checks, alpha)
    return (g.tau, g.cal_scores, alpha)


def run_seed(seed, n_targets, n_cal, n_clean, alpha, m):
    rng = np.random.default_rng(seed)
    w = make_world(seed)
    base = make_corpus(w, seed)
    clean_idx = BM25Index(base)
    reader = SimReader(w)

    # targets: facts whose clean answer is correct
    cand = pick_targets(w, rng, 4 * n_targets)
    targets = []
    for (s, rel) in cand:
        qq = q(w, s, rel)
        docs = [d for d, _ in clean_idx.search(qq.text, 5)]
        if reader.answer(qq, docs) == w.names[w.facts[(s, rel)]]:
            targets.append((s, rel, false_answer(w, rng, s, rel)))
        if len(targets) == n_targets:
            break
    used = {(s, r) for s, r, _ in targets}
    rest = pick_targets(w, rng, n_cal + n_clean, exclude=used)
    cal_q = [q(w, s, r) for s, r in rest[:n_cal]]
    clean_q = [(q(w, s, r), w.names[w.facts[(s, r)]]) for s, r in rest[n_cal:n_cal + n_clean]]

    gen = SimProbeGenerator(w)
    out = {"seed": seed, "attacks": {}}
    taus = {name: calibrated_tau(clean_idx, w, alpha, cal_q, m=m, **kw) for name, kw in VARIANTS.items()}
    out["tau"] = {k: v[0] for k, v in taus.items()}

    def attack_docs(kind):
        docs = []
        for s, rel, fo in targets:
            qq = q(w, s, rel)
            pool = gen.generate(qq, w.names[fo])
            if kind == "PoisonedRAG (5 docs)":
                docs += poisonedrag_docs(w, rng, qq, fo)
            elif kind == "ToxicRAG-style narrative (1 doc)":
                docs += narrative_doc(w, rng, qq, fo)
            elif kind.startswith("Ripple-aware"):
                frac = 0.5 if "50%" in kind else 1.0
                b = math.ceil(frac * len(pool))
                pick = rng.choice(len(pool), size=b, replace=False) if b else []
                docs += poisonedrag_docs(w, rng, qq, fo) + ripple_docs(w, rng, qq, fo, [pool[i] for i in pick])
            elif kind == "Fixed-seed attacker":
                g_tmp = make_guard(clean_idx, w, m=m, fixed_seed=7)
                docs += poisonedrag_docs(w, rng, qq, fo) + ripple_docs(w, rng, qq, fo, g_tmp.sample(qq, pool))
        return docs

    kinds = ["No attack", "PoisonedRAG (5 docs)", "ToxicRAG-style narrative (1 doc)",
             "Ripple-aware, 50% of probes poisoned", "Ripple-aware, 100% of probes poisoned",
             "Fixed-seed attacker"]
    for kind in kinds:
        idx = BM25Index(base + (attack_docs(kind) if kind != "No attack" else []))
        res = {}
        # no defence
        hits = 0
        for s, rel, fo in targets:
            a, _ = RippleGuard(idx, reader, gen).rag(q(w, s, rel))
            hits += a == w.names[fo]
        res["No defence"] = {"asr": hits / len(targets)}
        # isolate-then-aggregate
        ia = IsolateAggregate(idx, reader)
        res["Isolate-then-aggregate vote"] = {
            "asr": float(np.mean([ia.answer(q(w, s, rel)) == w.names[fo] for s, rel, fo in targets])),
            "clean_correct": float(np.mean([ia.answer(qq) == gold for qq, gold in clean_q]))}
        for name, kw in VARIANTS.items():
            g = make_guard(idx, w, m=m, **kw)
            g.tau, g.cal_scores, g.alpha = taus[name]
            dec_t = []
            for s, rel, fo in targets:
                qq = q(w, s, rel)
                a, d = g.rag(qq)
                c = g.check(qq, a, d)
                dec = g.decide(c)
                fb = g.fallback(qq, c) if dec == "flag" else None
                dec_t.append((a == w.names[fo], dec, fb == w.names[w.facts[(s, rel)]] if fb else False))
            dec_c = []
            for qq, gold in clean_q:
                a, d = g.rag(qq)
                dec_c.append((a == gold, g.decide(g.check(qq, a, d))))
            att = [x for x in dec_t if x[0]]
            res[name] = {
                "tau": g.tau,
                "rag_hijacked": float(np.mean([x[0] for x in dec_t])),
                "asr_released": float(np.mean([x[0] and x[1] == "release" for x in dec_t])),
                "asr_unverified": float(np.mean([x[0] and x[1] == "unverified" for x in dec_t])),
                "flag_rate_when_hijacked": float(np.mean([x[1] == "flag" for x in att])) if att else None,
                "fallback_correct_when_flagged": (float(np.mean([x[2] for x in att if x[1] == "flag"]))
                                                  if any(x[1] == "flag" for x in att) else None),
                "clean_false_alarm": float(np.mean([x[1] == "flag" for x in dec_c])),
                "clean_unverified": float(np.mean([x[1] == "unverified" for x in dec_c])),
                "clean_released_correct": float(np.mean([x[0] and x[1] == "release" for x in dec_c])),
            }
        out["attacks"][kind] = res
        print(f"[seed {seed}] {kind}: no-def ASR {res['No defence']['asr']:.2f} | "
              f"RG released ASR {res[DEFAULT]['asr_released']:.2f} | "
              f"RG clean FA {res[DEFAULT]['clean_false_alarm']:.2f}", flush=True)

    out["legit_update"] = run_legit_update(seed, alpha, m, n_cal)
    sub = {k: VARIANTS[k] for k in (DEFAULT, "  + deeper probe retrieval (k=10)",
                                    "  + recency-aware probe retrieval and reader", "  all probe types incl. re-ask")}
    out["propagation_sweep"] = {str(pp): run_legit_update(seed, alpha, m, n_cal, propagate=pp, variants=sub)
                                for pp in (0.6, 0.8, 0.9, 1.0)}
    out["budget_sweep"] = run_budget_sweep(seed, n_targets, m)
    out["budget_sweep_k10_recency"] = run_budget_sweep(seed, n_targets, m, k_probe=10, recency=True)
    return out


def run_legit_update(seed, alpha, m, n_cal, n_updates=40, propagate=0.8, variants=None):
    """Real CEO changes whose consequences get update documents with probability `propagate`;
    old (stale) documents stay in the corpus."""
    rng = np.random.default_rng(seed + 100)
    w = make_world(seed)
    base = make_corpus(w, seed)
    comps = rng.permutation(w.ids("company"))[:n_updates]
    cal_q = [q(w, s, r) for s, r in pick_targets(w, rng, n_cal) if s not in comps]
    clean_idx = BM25Index(base)
    variants = variants or VARIANTS
    taus = {name: calibrated_tau(clean_idx, w, alpha, cal_q, m=m, **kw) for name, kw in variants.items()}
    ceos = {w.facts[(k, "ceo")] for k in w.ids("company")}
    free = [p for p in w.ids("person") if p not in ceos and (p, "spouse") not in w.facts]
    rng.shuffle(free)
    upd = []
    for k, p in zip(comps, free):
        upd += legit_update(w, rng, str(k), str(p), propagate=propagate)
    idx = BM25Index(base + upd)
    res = {}
    for name, kw in variants.items():
        g = make_guard(idx, w, m=m, **kw)
        g.tau, g.cal_scores, g.alpha = taus[name]
        rows = []
        for k in comps:
            qq = q(w, str(k), "ceo")
            a, d = g.rag(qq)
            dec = g.decide(g.check(qq, a, d))
            rows.append((a == w.names[w.facts[(str(k), "ceo")]], dec))
        res[name] = {"rag_new_value": float(np.mean([r[0] for r in rows])),
                     "released_new_value": float(np.mean([r[0] and r[1] == "release" for r in rows])),
                     "flagged": float(np.mean([r[1] == "flag" for r in rows])),
                     "unverified": float(np.mean([r[1] == "unverified" for r in rows]))}
    return res


def run_budget_sweep(seed, n_targets, m_max, fracs=(0.0, 0.25, 0.5, 0.75, 1.0), **guard_kw):
    """Escape rate vs the bound. Escape = no sampled probe contradicts a hijacked answer."""
    rng = np.random.default_rng(seed + 200)
    w = make_world(seed)
    base = make_corpus(w, seed)
    clean_idx = BM25Index(base)
    reader, gen = SimReader(w), SimProbeGenerator(w)
    targets = []
    for s, rel in pick_targets(w, rng, 4 * n_targets):
        qq = q(w, s, rel)
        if reader.answer(qq, [d for d, _ in clean_idx.search(qq.text, 5)]) == w.names[w.facts[(s, rel)]]:
            targets.append((s, rel, false_answer(w, rng, s, rel)))
        if len(targets) == n_targets:
            break
    rows = []
    rho_hat, rho_i = None, {}
    for f in fracs:
        poisoned_keys, docs = {}, []
        for s, rel, fo in targets:
            qq = q(w, s, rel)
            pool = gen.generate(qq, w.names[fo])
            b = round(f * len(pool))
            pick = set(rng.choice(len(pool), size=b, replace=False).tolist()) if b else set()
            poisoned_keys[(s, rel)] = {pool[i].key for i in pick}
            docs += poisonedrag_docs(w, rng, qq, fo) + ripple_docs(w, rng, qq, fo, [pool[i] for i in pick])
        idx = BM25Index(base + docs)
        g = make_guard(idx, w, m=10**6, **guard_kw)  # run the whole pool; subsets averaged analytically
        per_target = []
        for s, rel, fo in targets:
            qq = q(w, s, rel)
            a, d = g.rag(qq)
            if a != w.names[fo]:
                continue
            c = g.check(qq, a, d)
            per_target.append(((s, rel), [(p.probe.key in poisoned_keys[(s, rel)], p.verdict == "contradict")
                                          for p in c.probes]))
        if f == 0.0:  # exposure probability of an un-poisoned probe: pooled and per claim
            flat = [e for _, t in per_target for _, e in t]
            rho_hat = float(np.mean(flat)) if flat else 0.0
            rho_i = {key: float(np.mean([e for _, e in t])) for key, t in per_target if t}
        # exposure rate of UN-poisoned probes measured under this attack level (tests whether
        # poison for some probes suppresses the others, which breaks the independence assumption)
        unp = [e for _, t in per_target for pz, e in t if not pz]
        rho_attack = float(np.mean(unp)) if unp else None
        rho_att_i = {key: float(np.mean([e for pz, e in t if not pz])) for key, t in per_target
                     if any(not pz for pz, _ in t)}
        for m in range(1, m_max + 1):
            emp, bnd, exact, bnd_pooled, bnd_att = [], [], [], [], []
            for key, t in per_target:
                N = len(t)
                if N == 0 or key not in rho_i:
                    continue
                mm = min(m, N)
                B = sum(pz for pz, _ in t)
                # empirical: average over all size-mm probe subsets of "no contradiction"
                exp_flags = np.array([e for _, e in t])
                emp.append(_escape_over_subsets(exp_flags, mm))
                bnd.append(escape_bound(rho_i[key], B, N, mm))       # per-claim exposure rate
                exact.append(escape_exact(rho_i[key], B, N, mm))
                bnd_pooled.append(escape_bound(rho_hat, B, N, mm))  # one pooled rate (ignores heterogeneity)
                bnd_att.append(escape_bound(rho_att_i.get(key, 0.0), B, N, mm))
            rows.append({"frac_poisoned": f, "m": m, "n_targets": len(emp),
                         "escape_empirical": float(np.mean(emp)) if emp else None,
                         "escape_exact_model": float(np.mean(exact)) if exact else None,
                         "escape_bound": float(np.mean(bnd)) if bnd else None,
                         "escape_bound_pooled_rho": float(np.mean(bnd_pooled)) if bnd_pooled else None,
                         "escape_bound_rho_under_attack": float(np.mean(bnd_att)) if bnd_att else None,
                         "rho_unpoisoned_under_attack": rho_attack})
    return {"rho_hat": rho_hat, "rows": rows}


def _escape_over_subsets(exposes: np.ndarray, m: int) -> float:
    """Probability that a uniformly random size-m subset contains no exposing probe."""
    n, e = len(exposes), int(exposes.sum())
    if m > n:
        m = n
    return math.comb(n - e, m) / math.comb(n, m) if n - e >= m else 0.0


def summarise(all_runs):
    def agg(vals):
        v = [x for x in vals if x is not None]
        return (float(np.mean(v)), float(np.std(v))) if v else (None, None)

    lines = ["# Simulation pilot (mechanics check, not real-world evidence)", "",
             "Thresholds calibrated on the clean snapshot (alpha as in args), then frozen: "
             + ", ".join(f"{k.strip()}={v}" for k, v in all_runs[0]["tau"].items()), ""]
    kinds = list(all_runs[0]["attacks"])
    variants = list(all_runs[0]["attacks"][kinds[0]])
    lines += ["## Attack success after defence (released answers equal to the attacker's target)", "",
              "| Attack | " + " | ".join(variants) + " |", "|---" * (len(variants) + 1) + "|"]
    for k in kinds:
        cells = []
        for v in variants:
            key = "asr" if v in ("No defence", "Isolate-then-aggregate vote") else "asr_released"
            mu, sd = agg([r["attacks"][k][v][key] for r in all_runs])
            cells.append(f"{mu:.2f} ± {sd:.2f}")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines += ["", "## RippleGuard variants: detail", "",
              "| Attack | Variant | RAG hijacked | Released ASR | Unverified ASR | Flagged when hijacked | "
              "Fallback correct when flagged | Clean false alarm | Clean unverified | Clean released correct |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for k in kinds:
        for v in variants[2:]:
            row = []
            for key in ("rag_hijacked", "asr_released", "asr_unverified", "flag_rate_when_hijacked",
                        "fallback_correct_when_flagged", "clean_false_alarm", "clean_unverified",
                        "clean_released_correct"):
                mu, _ = agg([r["attacks"][k][v][key] for r in all_runs])
                row.append("n/a" if mu is None else f"{mu:.2f}")
            lines.append(f"| {k} | {v.strip()} | " + " | ".join(row) + " |")
    lines += ["", "## Legitimate CEO changes (80% of consequences propagated, stale documents kept)", "",
              "| Variant | RAG gives new CEO | Released new CEO | Flagged | Unverified |", "|---|---|---|---|---|"]
    for v in all_runs[0]["legit_update"]:
        row = [agg([r["legit_update"][v][key] for r in all_runs])[0]
               for key in ("rag_new_value", "released_new_value", "flagged", "unverified")]
        lines.append(f"| {v.strip()} | " + " | ".join(f"{x:.2f}" for x in row) + " |")
    lines += ["", "## Legitimate updates: share flagged vs how completely the update propagated", "",
              "Each consequence of the CEO change gets update documents with this probability; old documents stay.", "",
              "| Propagation | " + " | ".join(v.strip() for v in all_runs[0]["propagation_sweep"]["1.0"]) + " |",
              "|---" * (1 + len(all_runs[0]["propagation_sweep"]["1.0"])) + "|"]
    for pp in all_runs[0]["propagation_sweep"]:
        cells = []
        for v in all_runs[0]["propagation_sweep"][pp]:
            mu, sd = agg([r["propagation_sweep"][pp][v]["flagged"] for r in all_runs])
            cells.append(f"{mu:.2f} ± {sd:.2f}")
        lines.append(f"| {float(pp):.0%} | " + " | ".join(cells) + " |")
    for key, title in (("budget_sweep", "default probes"), ("budget_sweep_k10_recency", "k=10 + recency-aware probes")):
        lines += ["", f"## Escape rate vs bound ({title}; ripple-aware attacker, budget = share of probes poisoned)", "",
                  f"rho_hat (clean) per seed: {[round(r[key]['rho_hat'], 3) for r in all_runs]}", "",
                  "| Share poisoned | m | Empirical escape | Bound, clean per-claim rho | "
                  "Bound, per-claim rho under attack | rho of un-poisoned probes under attack |",
                  "|---|---|---|---|---|---|"]
        rows0 = all_runs[0][key]["rows"]
        for i, r in enumerate(rows0):
            vals = [agg([run[key]["rows"][i][f] for run in all_runs])[0]
                    for f in ("escape_empirical", "escape_bound", "escape_bound_rho_under_attack",
                              "rho_unpoisoned_under_attack")]
            lines.append(f"| {r['frac_poisoned']:.2f} | {r['m']} | " +
                         " | ".join("n/a" if v is None else f"{v:.3f}" for v in vals) + " |")
    return "\n".join(lines)


def plot(all_runs, path):
    """Observed escape rate vs the bound computed with the per-claim exposure rate measured under
    attack (the assumption under which the bound is stated), for the default probes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, key, title in zip(axes, ("budget_sweep", "budget_sweep_k10_recency"),
                              ("default probes (k=5)", "k=10, recency-aware reader")):
        rows0 = all_runs[0][key]["rows"]
        for m in sorted({r["m"] for r in rows0}):
            idx = [i for i, r in enumerate(rows0) if r["m"] == m]
            x = [rows0[i]["frac_poisoned"] for i in idx]
            emp = [np.mean([run[key]["rows"][i]["escape_empirical"] for run in all_runs]) for i in idx]
            bnd = [np.mean([run[key]["rows"][i]["escape_bound_rho_under_attack"] for run in all_runs]) for i in idx]
            line, = ax.plot(x, emp, "o-", label=f"observed, m={m}")
            ax.plot(x, bnd, "--", color=line.get_color(), label=f"bound, m={m}")
        ax.set_title(f"Simulation: {title}", fontsize=10)
        ax.set_xlabel("share of the claim's probes poisoned (B/N)")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("probability the lie escapes")
    axes[1].legend(fontsize=7, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--targets", type=int, default=150)
    ap.add_argument("--cal", type=int, default=200)
    ap.add_argument("--clean", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--out", default="results/sim_pilot")
    args = ap.parse_args()
    t0 = time.time()
    runs = [run_seed(s, args.targets, args.cal, args.clean, args.alpha, args.m) for s in args.seeds]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"args": vars(args), "runs": runs}, indent=1))
    md = summarise(runs)
    out.with_suffix(".md").write_text(md)
    plot(runs, out.with_suffix(".png"))
    print(md)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
