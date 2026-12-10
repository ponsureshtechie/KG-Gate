"""Link one extracted claim to PrimeKG and check it (combination drugs handled part by part)."""
from __future__ import annotations

from dataclasses import dataclass

from .claims import OBJECT_KIND, Claim
from .kg import KG
from .linking import Link, Linker, split_combo


@dataclass
class CheckedClaim:
    claim: Claim
    subjects: list[Link]   # one link, or one per part of a combination drug
    object: Link
    status: str            # confirm | contradict | unknown | unlinked
    source: str = "primekg"  # which source decided a contradiction


def link_drug(linker: Linker, name: str) -> list[Link]:
    hit = linker.link(name, "drug")
    if hit.node:
        return [hit]
    parts = split_combo(name)
    if parts:
        links = [linker._try(p, "drug") or linker.link(p, "drug") for p in parts]
        if all(lk.node for lk in links):
            for lk in links:
                lk.method = "combo-" + lk.method
            return links
    return [hit]


def check_claim(kg: KG, linker: Linker, claim: Claim) -> CheckedClaim:
    subs = link_drug(linker, claim.subject)
    obj = linker.link(claim.object, OBJECT_KIND[claim.relation])
    if not obj.node or not all(s.node for s in subs):
        return CheckedClaim(claim, subs, obj, "unlinked")
    sts = [kg.check(claim.relation, s.node, obj.node) for s in subs]
    status = "contradict" if "contradict" in sts else "confirm" if "confirm" in sts else "unknown"
    return CheckedClaim(claim, subs, obj, status)
