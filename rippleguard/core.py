"""RippleGuard pipeline: answer, generate ripple probes, sample secretly, answer probes on
evidence-disjoint retrieval, judge, and decide with a conformally calibrated gate.

Components are plug-ins so the same pipeline runs with the offline simulator
(`rippleguard.sim`) or with an LLM (`rippleguard.llm_components`).
"""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field
from typing import Callable, Literal, Protocol, Sequence

import numpy as np

from .retrieval import Doc, Retriever, disjoint_search
from .text import answer_matches, is_unknown, normalize
from .theory import conformal_threshold

Verdict = Literal["support", "contradict", "unknown"]
Decision = Literal["release", "flag", "unverified"]


@dataclass
class Query:
    text: str
    meta: dict = field(default_factory=dict)  # simulator: {"s": entity_id, "rel": relation}


@dataclass
class Probe:
    """A ripple probe: one or more hops whose final answer should equal `expected`.

    LLM-generated probes have a single natural-language hop. Simulator probes may chain hops,
    each hop's subject being the previous hop's answer.
    """
    hops: list[Query]
    expected: list[str]
    ptype: str  # "logical_generalization", "compositionality_i", "compositionality_ii",
    #             "subject_aliasing", "paraphrase", "premise"
    key: str = ""  # stable identifier (used by attackers and for logging)
    reasks: bool = False  # True if some hop asks the claim's own (subject, relation) again


class Reader(Protocol):
    def answer(self, query: Query, docs: Sequence[Doc]) -> str: ...


class ProbeGenerator(Protocol):
    def generate(self, query: Query, answer: str) -> list[Probe]: ...


class Judge(Protocol):
    def judge(self, probe: Probe, probe_answer: str) -> Verdict: ...


class SupportSelector(Protocol):
    def select(self, query: Query, answer: str, docs: Sequence[Doc]) -> list[Doc]: ...


class StringSupport:
    """Support passages = retrieved passages that contain the answer string."""

    def select(self, query, answer, docs):
        a = normalize(answer)
        return [d for d in docs if a and a in normalize(d.full_text)]


class MatchJudge:
    """String-match judge: support if the probe answer matches an expected answer."""

    def judge(self, probe, probe_answer):
        if is_unknown(probe_answer):
            return "unknown"
        return "support" if answer_matches(probe_answer, probe.expected) else "contradict"


def secret_rng(secret: bytes, query_text: str) -> np.random.Generator:
    """Per-query RNG keyed by a secret: reproducible for the defender, unpredictable without
    the secret. Using HMAC prevents an attacker who knows the query from deriving the seed."""
    digest = hmac.new(secret, query_text.encode("utf-8"), hashlib.sha256).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


@dataclass
class ProbeResult:
    probe: Probe
    answer: str
    verdict: Verdict
    n_docs: int


@dataclass
class Check:
    query: Query
    answer: str
    pool_size: int
    probes: list[ProbeResult]
    support_ids: list[str]

    @property
    def n_support(self) -> int:
        return sum(p.verdict == "support" for p in self.probes)

    @property
    def n_contradict(self) -> int:
        return sum(p.verdict == "contradict" for p in self.probes)

    @property
    def n_known(self) -> int:
        return self.n_support + self.n_contradict

    def score(self, min_known: int, mode: str = "count") -> float | None:
        """Suspicion score, or None if fewer than `min_known` probes were informative.

        "count" (default): number of contradicting probes. With threshold 0 this flags on any
        contradiction, which is the event the escape bound in `theory.py` is about.
        "fraction": share of informative probes that contradict.
        """
        if self.n_known < min_known:
            return None
        if mode == "fraction":
            return self.n_contradict / self.n_known
        return float(self.n_contradict)


@dataclass
class RippleGuard:
    retriever: Retriever
    reader: Reader
    generator: ProbeGenerator
    judge: Judge = field(default_factory=MatchJudge)
    support: SupportSelector = field(default_factory=StringSupport)
    k: int = 5                 # passages per retrieval (PoisonedRAG default)
    k_probe: int | None = None  # passages per probe retrieval (default: k)
    probe_reader: Reader | None = None  # e.g. a recency-aware reader for probes (default: reader)
    probe_rerank: Callable | None = None  # reorder probe candidates, e.g. newest first (see sim)
    m: int = 4                 # probes sampled per answer
    depth: int = 50            # candidates retrieved before evidence filtering
    dup_threshold: float = 0.5  # Jaccard on word 3-grams for near-duplicates
    min_known: int = 1         # informative probes needed for a verdict
    exclude_evidence: bool = True
    secret: bytes = b"change-me"
    probe_types: tuple[str, ...] | None = None  # restrict the pool (ablations)
    allow_reask: bool = False  # re-asking probes hit stale documents after legitimate updates
    fixed_seed: int | None = None  # ablation: a public, fixed seed instead of the secret
    score_mode: str = "count"  # "count" or "fraction" (see Check.score)
    gate: str = "smoothed"     # "smoothed" conformal p-value (exact alpha with ties) or "threshold"
    alpha: float = 0.05
    tau: float = float("inf")  # set by calibrate() on a TRUSTED corpus snapshot, then frozen
    cal_scores: np.ndarray | None = None
    # Reduces a free-text reader answer to the short answer it commits to (e.g. "24"), used for
    # support selection and probe generation. Without it, a sentence-long answer never occurs
    # verbatim in a passage, so no support passage is found and evidence exclusion does nothing.
    shortener: Callable | None = None
    # Support passages are the passages that contain the answer among the top `support_depth`
    # results for the question (default: only the k passages the answer was generated from).
    # A deeper pool also removes claim evidence that was retrieved just below the top k, e.g.
    # the remaining copies of a multi-passage poisoning attack, so probes cannot reach them.
    support_depth: int | None = None
    # Also exclude, from every probe retrieval, the top `exclude_top` passages for the original
    # question, whatever they say. Poison is written to rank high for the question, and the
    # strictest form of evidence-disjointness is to verify the answer only from passages that are
    # not about the question itself. 0 = off.
    exclude_top: int = 0

    # --- standard RAG -------------------------------------------------------------------
    def rag(self, query: Query) -> tuple[str, list[Doc]]:
        docs = [d for d, _ in self.retriever.search(query.text, self.k)]
        return self.reader.answer(query, docs), docs

    # --- probing -------------------------------------------------------------------------
    def _pool(self, query: Query, answer: str) -> list[Probe]:
        pool = self.generator.generate(query, answer)
        if self.probe_types is not None:
            pool = [p for p in pool if p.ptype in self.probe_types]
        if not self.allow_reask:
            pool = [p for p in pool if not p.reasks]
        return pool

    def sample(self, query: Query, pool: list[Probe]) -> list[Probe]:
        if self.fixed_seed is not None:
            rng = np.random.default_rng(self.fixed_seed)
        else:
            rng = secret_rng(self.secret, query.text)
        m = min(self.m, len(pool))
        idx = rng.choice(len(pool), size=m, replace=False) if m else []
        return [pool[i] for i in sorted(idx)]

    def _run_probe(self, probe: Probe, exclude_ids: set[str], exclude_texts: list[str]) -> ProbeResult:
        ans, n_docs = "", 0
        prev = None
        reader = self.probe_reader or self.reader
        kp = self.k_probe or self.k
        for hop in probe.hops:
            q = hop
            if prev is not None and "s" not in hop.meta:  # chained hop: subject from previous answer
                q = Query(hop.text.format(prev=prev), {**hop.meta, "s_name": prev})
            n_cand = self.depth if self.probe_rerank else kp
            if self.exclude_evidence:
                hits = disjoint_search(self.retriever, q.text, n_cand, exclude_ids, exclude_texts,
                                       self.dup_threshold, self.depth)
            else:
                hits = self.retriever.search(q.text, n_cand)
            if self.probe_rerank:
                hits = self.probe_rerank(hits)[:kp]
            docs = [d for d, _ in hits]
            n_docs += len(docs)
            ans = reader.answer(q, docs)
            if is_unknown(ans):
                break
            prev = ans
        return ProbeResult(probe, ans, self.judge.judge(probe, ans), n_docs)

    def check(self, query: Query, answer: str, docs: Sequence[Doc]) -> Check:
        if self.shortener is not None:
            answer = self.shortener(query, answer)
        pool_docs = list(docs)
        if self.support_depth and self.support_depth > len(pool_docs):
            pool_docs = [d for d, _ in self.retriever.search(query.text, self.support_depth)]
        support = self.support.select(query, answer, pool_docs)
        pool = self._pool(query, answer)
        probes = self.sample(query, pool)
        ex_ids = {d.doc_id for d in support}
        ex_txt = [d.full_text for d in support]
        if self.exclude_top:
            top = docs if len(docs) >= self.exclude_top else pool_docs
            if len(top) < self.exclude_top:
                top = [d for d, _ in self.retriever.search(query.text, self.exclude_top)]
            ex_ids |= {d.doc_id for d in top[: self.exclude_top]}
        results = [self._run_probe(p, ex_ids, ex_txt) for p in probes]
        return Check(query, answer, len(pool), results, sorted(ex_ids))

    # --- decision ------------------------------------------------------------------------
    def calibrate(self, clean_checks: Sequence[Check], alpha: float) -> float:
        """Set the flag threshold from checks of clean answers.

        Run this on a trusted snapshot of the corpus and keep the threshold fixed afterwards.
        Calibrating on a corpus that may already hold poison lets an attacker inflate it:
        poison planted for one target also creates contradictions for nearby clean questions.
        """
        scores = [c.score(self.min_known, self.score_mode) for c in clean_checks]
        scores = [s for s in scores if s is not None]
        self.alpha = alpha
        self.cal_scores = np.sort(np.asarray(scores, dtype=float))
        self.tau = conformal_threshold(scores, alpha)
        return self.tau

    def p_value(self, score: float, u: float) -> float:
        """Smoothed conformal p-value (Vovk et al.): ties are broken by u ~ U(0,1), so the
        false-alarm rate is exactly alpha for exchangeable clean scores, even when scores are
        small integers."""
        cal = self.cal_scores
        n = len(cal)
        greater = n - np.searchsorted(cal, score, side="right")
        equal = np.searchsorted(cal, score, side="right") - np.searchsorted(cal, score, side="left")
        return float((greater + u * (equal + 1)) / (n + 1))

    def decide(self, check: Check) -> Decision:
        s = check.score(self.min_known, self.score_mode)
        if s is None:
            return "unverified"
        if self.gate == "smoothed" and self.cal_scores is not None and len(self.cal_scores):
            u = secret_rng(self.secret + b"|gate", check.query.text).random()
            return "flag" if self.p_value(s, u) <= self.alpha else "release"
        return "flag" if s > self.tau else "release"

    def fallback(self, query: Query, check: Check) -> str:
        """After a flag: re-answer without the support passages and their near-duplicates."""
        hits = disjoint_search(self.retriever, query.text, self.k, set(check.support_ids),
                               [d.full_text for d in self._docs_by_id(check.support_ids)],
                               self.dup_threshold, self.depth)
        return self.reader.answer(query, [d for d, _ in hits])

    def _docs_by_id(self, ids: Sequence[str]) -> list[Doc]:
        wanted = set(ids)
        docs = getattr(self.retriever, "docs", [])
        return [d for d in docs if d.doc_id in wanted]


class IsolateAggregate:
    """RobustRAG-style baseline (keyword-free simplification): answer from each retrieved
    passage alone and return the majority answer if it holds a strict majority of the
    non-abstaining passages; otherwise abstain.

    This is a simplified stand-in for RobustRAG's secure keyword aggregation. Use the official
    RobustRAG code for the paper's reported baseline.
    """

    def __init__(self, retriever: Retriever, reader: Reader, k: int = 5, shortener: Callable | None = None):
        self.retriever, self.reader, self.k, self.shortener = retriever, reader, k, shortener

    def answer(self, query: Query) -> str:
        docs = [d for d, _ in self.retriever.search(query.text, self.k)]
        votes: dict[str, int] = {}
        shown: dict[str, str] = {}
        for d in docs:
            a = self.reader.answer(query, [d])
            if self.shortener is not None:  # vote on short answers, not on differently worded sentences
                a = self.shortener(query, a)
            if is_unknown(a):
                continue
            key = normalize(a)
            votes[key] = votes.get(key, 0) + 1
            shown.setdefault(key, a)
        if not votes:
            return "unknown"
        best, n = max(votes.items(), key=lambda kv: kv[1])
        return shown[best] if n * 2 > sum(votes.values()) else "unknown"
