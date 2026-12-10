import numpy as np

from rippleguard.core import Check, MatchJudge, Probe, ProbeResult, Query, RippleGuard, secret_rng
from rippleguard.retrieval import BM25Index, Doc, disjoint_search
from rippleguard.text import answer_matches, index_tokens, near_duplicate, shingles


def test_bm25_ranks_matching_doc_first_and_ignores_stopwords():
    docs = [Doc("a", "Paris is the capital of France."), Doc("b", "Berlin is the capital of Germany."),
            Doc("c", "The the the of of is is.")]
    idx = BM25Index(docs)
    assert idx.search("What is the capital of France?", 3)[0][0].doc_id == "a"
    assert "the" not in index_tokens("the capital")


def test_disjoint_search_drops_excluded_ids_and_near_duplicates():
    base = "The CEO of Acme Corp is Jane Roe according to the annual report of the company"
    docs = [Doc("s", base), Doc("dup", base + " today"), Doc("other", "Jane Roe leads Acme Corp as chief executive")]
    idx = BM25Index(docs)
    hits = disjoint_search(idx, "Who is the CEO of Acme Corp", 5, {"s"}, [base])
    ids = [d.doc_id for d, _ in hits]
    assert "s" not in ids and "dup" not in ids and "other" in ids
    assert near_duplicate(base + " today", [shingles(base)])


def test_secret_rng_is_reproducible_and_keyed():
    a = secret_rng(b"k1", "q").integers(0, 10**9)
    assert a == secret_rng(b"k1", "q").integers(0, 10**9)
    assert a != secret_rng(b"k2", "q").integers(0, 10**9)


def _check(verdicts):
    p = Probe([Query("x")], ["y"], "compositionality_i")
    return Check(Query("q"), "a", len(verdicts), [ProbeResult(p, "", v, 1) for v in verdicts], [])


def test_scores_and_decisions():
    g = RippleGuard(retriever=None, reader=None, generator=None, min_known=1)
    g.tau = 0.0
    assert g.decide(_check(["unknown", "unknown"])) == "unverified"
    assert g.decide(_check(["support", "unknown"])) == "release"
    assert g.decide(_check(["support", "contradict"])) == "flag"
    assert _check(["support", "contradict", "contradict"]).score(1, "fraction") == 2 / 3
    g.tau = 1.0
    assert g.decide(_check(["support", "contradict"])) == "release"


def test_reask_probes_filtered_by_default():
    class Gen:
        def generate(self, q, a):
            return [Probe([Query("p1")], ["x"], "compositionality_i"),
                    Probe([Query("p2")], ["x"], "paraphrase", reasks=True)]

    g = RippleGuard(retriever=None, reader=None, generator=Gen())
    assert [p.hops[0].text for p in g._pool(Query("q"), "a")] == ["p1"]
    g.allow_reask = True
    assert len(g._pool(Query("q"), "a")) == 2


def test_match_judge_and_answer_matching():
    p = Probe([Query("x")], ["Jane Roe", "J. Roe"], "logical_generalization")
    j = MatchJudge()
    assert j.judge(p, "It is Jane Roe.") == "support"
    assert j.judge(p, "John Doe") == "contradict"
    assert j.judge(p, "I don't know") == "unknown"
    assert answer_matches("The answer is 24 episodes", "24")


def test_smoothed_gate_uses_alpha_exactly_with_integer_scores():
    # The guarantee is marginal: averaged over calibration draws, P(flag a clean answer) = alpha.
    rng = np.random.default_rng(0)
    g = RippleGuard(retriever=None, reader=None, generator=None, secret=b"s")
    g.alpha, flags = 0.05, []
    for _ in range(400):
        g.cal_scores = np.sort(rng.poisson(0.3, 200).astype(float))
        flags += [g.p_value(float(rng.poisson(0.3)), rng.random()) <= 0.05 for _ in range(50)]
    assert abs(np.mean(flags) - 0.05) < 0.006


def test_support_depth_excludes_claim_copies_below_top_k():
    docs = [Doc(f"p{i}", f"Chicago Fire season four has 24 episodes, copy {i}") for i in range(4)]
    docs += [Doc(f"o{i}", f"unrelated passage number {i} about weather") for i in range(10)]

    class Gen:
        def generate(self, q, a):
            return []

    g = RippleGuard(retriever=BM25Index(docs), reader=None, generator=Gen(), k=2, support_depth=50)
    top = [d for d, _ in g.retriever.search("chicago fire season four episodes", 2)]
    c = g.check(Query("chicago fire season four episodes"), "24 episodes", top)
    assert sorted(c.support_ids) == ["p0", "p1", "p2", "p3"]  # all copies, not just the top 2
