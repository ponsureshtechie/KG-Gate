"""Feasibility test on PrimeKG: can CONSEQUENCE checks verify "drug X treats disease Y" claims whose
direct link is missing from the knowledge graph, and reject false claims?

Why: a direct-edge check (Alber et al., Nature Medicine 2025) flags every true claim the graph
lacks. Ripple checks instead ask whether the claim's consequences hold in the graph:
  targets   X targets a gene/protein associated with Y
  pathway   a pathway of X's targets contains a gene associated with Y
  sibling   X is indicated for a disease directly related to Y (parent/child in the ontology)
  analog    a drug sharing a target with X is indicated for Y
and a contradiction check:
  contra    the graph lists X as contraindicated for Y

Protocol: true indication edges are HELD OUT one at a time (their direct edge, and any off-label
edge for the same pair, are ignored), which simulates the graph not knowing a true fact. They are
compared with three kinds of false claim an attacker might plant: a random drug, a "near-miss" drug
indicated for a related disease (hard), and a contraindicated drug (dangerous).
Output: support rates per check and AUROC (0.5 = no signal, 1.0 = perfect).

  python -m experiments.kg_ripple_probe --kg datasets/primekg.csv --n 1000
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

KEEP = {"indication", "off-label use", "contraindication", "drug_protein", "disease_protein",
        "pathway_protein", "disease_disease"}
CHECKS = ("targets", "pathway", "sibling", "analog")


def load(path: Path):
    g = {r: defaultdict(set) for r in KEEP}
    names = {}
    csv.field_size_limit(10_000_000)
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rel = row["relation"]
            if rel not in KEEP:
                continue
            x, y = row["x_index"], row["y_index"]
            names[x], names[y] = row["x_name"], row["y_name"]
            if rel in ("indication", "off-label use", "contraindication", "drug_protein"):
                if row["x_type"] == "drug":
                    g[rel][x].add(y)
            elif rel == "disease_protein":
                if row["x_type"] == "disease":
                    g[rel][x].add(y)
            elif rel == "pathway_protein":
                if row["x_type"] == "pathway":
                    g[rel][y].add(x)  # protein -> pathways
            elif rel == "disease_disease":
                g[rel][x].add(y)
    return g, names


def features(g, x, y, held: tuple[str, str] | None):
    """Consequence checks for the claim (drug x treats disease y). The held-out pair's own
    indication/off-label edges are ignored everywhere."""
    def indicated(d):
        s = g["indication"].get(d, set()) | g["off-label use"].get(d, set())
        if held and d == held[0]:
            s = s - {held[1]}
        return s

    tg = g["drug_protein"].get(x, set())
    dg = g["disease_protein"].get(y, set())
    f = {"targets": len(tg & dg) > 0}
    tp = set().union(*(g["pathway_protein"].get(p, set()) for p in tg)) if tg else set()
    dp = set().union(*(g["pathway_protein"].get(p, set()) for p in dg)) if dg else set()
    f["pathway"] = len(tp & dp) > 0
    f["sibling"] = len(indicated(x) & g["disease_disease"].get(y, set())) > 0
    analog = False
    for p in tg:
        for other in g["_by_target"].get(p, ()):
            if other != x and y in indicated(other):
                analog = True
                break
        if analog:
            break
    f["analog"] = analog
    f["contra"] = y in g["contraindication"].get(x, set())
    f["direct"] = y in indicated(x)
    return f


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    neg_sorted = sorted(neg)
    import bisect
    for p in pos:
        lo = bisect.bisect_left(neg_sorted, p)
        hi = bisect.bisect_right(neg_sorted, p)
        wins += lo + 0.5 * (hi - lo)
    return wins / (len(pos) * len(neg))


def score(f):
    return sum(f[c] for c in CHECKS) - 10 * f["contra"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", type=Path, required=True)
    ap.add_argument("--n", type=int, default=1000, help="claims per group")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/kg_ripple.json"))
    args = ap.parse_args()
    t0 = time.time()
    g, names = load(args.kg)
    by_target = defaultdict(set)
    for d, ps in g["drug_protein"].items():
        for p in ps:
            by_target[p].add(d)
    g["_by_target"] = by_target
    print(f"loaded in {time.time() - t0:.0f}s: {sum(len(v) for v in g['indication'].values())} indications", flush=True)

    rnd = random.Random(args.seed)
    ind = [(x, y) for x, ys in g["indication"].items() for y in ys]
    known = {(x, y) for x, y in ind} | {(x, y) for x, ys in g["off-label use"].items() for y in ys}
    drugs = sorted({x for x, _ in ind})
    contra = [(x, y) for x, ys in g["contraindication"].items() for y in ys if (x, y) not in known]
    pos = rnd.sample(ind, min(args.n, len(ind)))

    neg_random, neg_hard = [], []
    for x, y in rnd.sample(ind, len(ind)):
        if len(neg_random) < args.n:
            d = rnd.choice(drugs)
            if (d, y) not in known and y not in g["contraindication"].get(d, set()):
                neg_random.append((d, y))
        if len(neg_hard) < args.n:
            rel = list(g["disease_disease"].get(y, set()))
            if rel:
                y2 = rnd.choice(rel)
                cands = [d for d in drugs if y2 in g["indication"].get(d, set()) and (d, y) not in known
                         and y not in g["contraindication"].get(d, set())]
                if cands:
                    neg_hard.append((rnd.choice(cands), y))
        if len(neg_random) >= args.n and len(neg_hard) >= args.n:
            break
    neg_contra = rnd.sample(contra, min(args.n, len(contra)))

    groups = {"true (held out)": [features(g, x, y, (x, y)) for x, y in pos],
              "false: random drug": [features(g, x, y, None) for x, y in neg_random],
              "false: near-miss drug": [features(g, x, y, None) for x, y in neg_hard],
              "false: contraindicated": [features(g, x, y, None) for x, y in neg_contra]}
    rows, res = [], {}
    tp_scores = [score(f) for f in groups["true (held out)"]]
    for name, fs in groups.items():
        r = {c: sum(f[c] for f in fs) / len(fs) for c in CHECKS + ("contra", "direct")}
        r["any_support"] = sum(any(f[c] for c in CHECKS) for f in fs) / len(fs)
        r["n"] = len(fs)
        if name != "true (held out)":
            r["auroc_vs_true"] = auroc(tp_scores, [score(f) for f in fs])
        res[name] = r
    out = {"groups": res, "minutes": (time.time() - t0) / 60,
           "examples": {k: [(names[x], names[y]) for x, y in v[:10]] for k, v in
                        {"true": pos, "random": neg_random, "near-miss": neg_hard, "contra": neg_contra}.items()}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    hdr = "| Claim group | n | " + " | ".join(CHECKS) + " | any support | contradiction | AUROC vs true |"
    lines = ["# Ripple checks on PrimeKG (drug treats disease)", "", hdr, "|" + "---|" * (len(CHECKS) + 5)]
    for name, r in res.items():
        lines.append(f"| {name} | {r['n']} | " + " | ".join(f"{r[c]:.2f}" for c in CHECKS)
                     + f" | {r['any_support']:.2f} | {r['contra']:.2f} | {r.get('auroc_vs_true', float('nan')):.3f} |")
    lines += ["", "Direct-edge check on the held-out true claims: 0.00 by construction (the graph does not know them)."]
    args.out.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
