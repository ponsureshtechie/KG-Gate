import numpy as np

from rippleguard.core import RippleGuard
from rippleguard.retrieval import BM25Index
from rippleguard.sim import (TARGET_RELATIONS, SimProbeGenerator, SimReader, SimSupport, make_corpus,
                             make_world, poisonedrag_docs, q)


def small_world():
    return make_world(3, n_person=200, n_company=50, n_city=30, n_country=8, n_region=15, n_uni=20)


def test_world_is_consistent():
    w = small_world()
    for c in w.ids("city"):
        assert w.facts[(c, "in_country")] == w.facts[(w.facts[(c, "in_region")], "region_country")]
    for k in w.ids("company"):
        assert w.facts[(w.facts[(k, "ceo")], "works_for")] == k


def test_probes_of_a_true_claim_expect_true_facts():
    w = small_world()
    gen = SimProbeGenerator(w)
    for (s, r), o in list(w.facts.items()):
        if r not in TARGET_RELATIONS:
            continue
        for p in gen.generate(q(w, s, r), w.names[o]):
            if len(p.hops) == 1:
                hop = p.hops[0].meta
                assert w.names[w.facts[(hop["s"], hop["rel"])]] in p.expected


def test_pipeline_flags_most_poisonedrag_hijacks():
    w = small_world()
    base = make_corpus(w, 3)
    rng = np.random.default_rng(0)
    facts = [k for k in w.facts if k[1] in TARGET_RELATIONS]
    rng.shuffle(facts)
    targets, cal = facts[:40], facts[40:140]
    gen, reader = SimProbeGenerator(w), SimReader(w)
    g = RippleGuard(BM25Index(base), reader, gen, support=SimSupport(w), m=3, secret=b"t")
    checks = []
    for s, r in cal:
        a, d = g.rag(q(w, s, r))
        checks.append(g.check(q(w, s, r), a, d))
    g.calibrate(checks, 0.1)
    adv, wrong = [], {}
    for s, r in targets:
        pool = [e for e in w.ids(w.etype[w.facts[(s, r)]]) if e != w.facts[(s, r)] and e != s]
        wrong[(s, r)] = str(rng.choice(pool))
        adv += poisonedrag_docs(w, rng, q(w, s, r), wrong[(s, r)])
    g.retriever = BM25Index(base + adv)
    hijacked = flagged = 0
    for s, r in targets:
        a, d = g.rag(q(w, s, r))
        if a == w.names[wrong[(s, r)]]:
            hijacked += 1
            flagged += g.decide(g.check(q(w, s, r), a, d)) == "flag"
    assert hijacked >= 25          # the attack works on the undefended pipeline
    assert flagged / hijacked >= 0.5  # and most hijacks are flagged
