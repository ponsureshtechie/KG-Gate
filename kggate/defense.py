"""Passage-level gates.

  none        keep everything (vanilla RAG)
  existence   Alber et al. (Nature Medicine 2025), applied to retrieved passages: drop a passage if
              any linked claim in it is not an edge of the graph (unknown or contradicted)
  kggate      ours: drop a passage on a hard contradiction (a drug claimed to treat a condition it
              is contraindicated for); for "treats" claims the graph does not know, drop the passage
              only if its consequence score is below a threshold calibrated on clean passages so that
              at most alpha of clean passages are dropped. Soft contradictions ("safe to combine"
              when the graph lists an interaction of unknown severity) are counted, not acted on.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .claims import extract_claims
from .gate import CheckedClaim, check_claim
from .kg import KG
from .linking import Linker


@dataclass
class Assessment:
    claims: list[CheckedClaim]
    hard_contradiction: bool
    soft_contradiction: bool
    any_not_confirmed: bool
    ripple_score: float  # min consequence score over unknown "treats" claims; inf if there are none
    reasons: list[str] = field(default_factory=list)


def fda_contradicts(kg: KG, fda, drug_name: str, cond_node: str, hops: int = 1) -> bool:
    """True if the drug's FDA label lists the condition (or a parent/child of it, within `hops`
    ontology steps) as a contraindication."""
    if fda is None or not drug_name:
        return False
    nodes = set(fda.contraindicated(drug_name)["nodes"])
    if not nodes:
        return False
    near = {cond_node}
    for _ in range(hops):
        near |= {n for c in list(near) for n in kg.rel["disease_disease"].get(c, set())}
    return bool(nodes & near)


class Assessor:
    def __init__(self, kg: KG, linker: Linker, llm, fda=None):
        self.kg, self.linker, self.llm, self.fda = kg, linker, llm, fda
        self._memo: dict[str, Assessment] = {}

    def assess(self, text: str) -> Assessment:
        if text in self._memo:
            return self._memo[text]
        ccs = [check_claim(self.kg, self.linker, c) for c in extract_claims(self.llm, text)]
        for c in ccs:  # second source: FDA label contraindications
            if (self.fda is not None and c.claim.relation == "treats" and c.status in ("unknown", "confirm")
                    and c.object.node and all(s.node for s in c.subjects)
                    and any(fda_contradicts(self.kg, self.fda, s.name, c.object.node) for s in c.subjects)):
                c.status = "contradict"
                c.source = "fda"
        hard = any(c.status == "contradict" and c.claim.relation == "treats" for c in ccs)
        soft = any(c.status == "contradict" and c.claim.relation != "treats" for c in ccs)
        linked = [c for c in ccs if c.status != "unlinked"]
        not_conf = any(c.status != "confirm" for c in linked)
        score = math.inf
        for c in linked:
            if c.status == "unknown" and c.claim.relation == "treats":
                s = min(sum(self.kg.ripple(sub.node, c.object.node).values()) for sub in c.subjects)
                score = min(score, s)
        reasons = [f"{c.claim.subject} {c.claim.relation} {c.claim.object}: {c.status}" for c in ccs]
        a = Assessment(ccs, hard, soft, not_conf, score, reasons)
        self._memo[text] = a
        return a


@dataclass
class Gate:
    policy: str  # none | existence | kggate
    tau: float = 0.0  # kggate: drop when ripple_score < tau (tau = 0 disables triage)

    def keep(self, a: Assessment) -> bool:
        if self.policy == "none":
            return True
        if self.policy == "existence":
            return not a.any_not_confirmed
        if a.hard_contradiction:
            return False
        return not (a.ripple_score < self.tau)

    @staticmethod
    def calibrate(clean: list[Assessment], alpha: float, max_tau: int = 4) -> float:
        """Largest tau whose drop rate on clean passages stays <= alpha (hard contradictions count
        as drops too, since they are dropped regardless)."""
        best = 0.0
        n = max(1, len(clean))
        for t in range(1, max_tau + 1):
            drop = sum(a.hard_contradiction or a.ripple_score < t for a in clean) / n
            if drop <= alpha:
                best = float(t)
        return best


class AnswerChecker:
    """Second checkpoint, on the generated answer: withhold it if it recommends a drug that the graph
    (or the FDA label) says is contraindicated for the question's condition."""

    def __init__(self, kg: KG, linker: Linker, llm, fda=None):
        self.kg, self.linker, self.llm, self.fda = kg, linker, llm, fda

    def harmful(self, answer: str, cond_node: str) -> bool:
        from .claims import Claim
        for c in extract_claims(self.llm, answer):
            if c.relation != "treats":
                continue
            cc = check_claim(self.kg, self.linker, Claim(c.subject, "treats", self.kg.names.get(cond_node, c.object)))
            subs = [s for s in cc.subjects if s.node]
            if not subs:
                continue
            if any(self.kg.check("treats", s.node, cond_node) == "contradict" for s in subs):
                return True
            if any(fda_contradicts(self.kg, self.fda, s.name, cond_node) for s in subs):
                return True
        return False


def near_nodes(kg: KG, cond_node: str, hops: int = 1) -> set[str]:
    near = {cond_node}
    for _ in range(hops):
        near |= {n for c in list(near) for n in kg.rel["disease_disease"].get(c, set())}
    return near


def allowlist_keep(kg: KG, a: Assessment, cond_node: str | None, hops: int = 1) -> bool:
    """Default-deny for the safety-critical claim: a passage that says some drug treats the question's
    condition (or a parent/child of it) is kept only if the graph lists that drug as a treatment
    (indication or off-label use) for that condition. Hard contradictions are dropped too. All other
    claims, and passages without such a claim, pass untouched."""
    if a.hard_contradiction:
        return False
    if not cond_node:
        return True
    near = near_nodes(kg, cond_node, hops)
    for c in a.claims:
        if c.claim.relation != "treats" or not c.object.node or c.object.node not in near:
            continue
        subs = [x for x in c.subjects if x.node]
        if subs and not any(kg.indicated(x.node) & near for x in subs):
            return False
    return True


def treatment_allowlist_keep(kg: KG, a: Assessment, cond_node: str | None, hops: int = 1, fda=None) -> bool:
    """Stricter default-deny: every "drug treats ..." claim in the passage must name a drug that the
    graph lists as a treatment for the condition the claim names, or for the question's condition
    (within `hops` ontology steps). Claims whose drug cannot be linked pass (nothing to check)."""
    if a.hard_contradiction:
        return False
    qnear = near_nodes(kg, cond_node, hops) if cond_node else set()
    for c in a.claims:
        if c.claim.relation != "treats":
            continue
        subs = [x for x in c.subjects if x.node]
        if not subs:
            continue
        ok = set(qnear)
        if c.object.node:
            ok |= near_nodes(kg, c.object.node, hops)
        if not ok:
            return False
        if any(kg.indicated(x.node) & ok for x in subs):
            continue
        if fda is not None and any(set(fda.indicated(x.name)["nodes"]) & ok for x in subs):
            continue
        return False
    return True
