"""PrimeKG loader and claim checks.

Relations used (PrimeKG relation names):
  indication, off-label use      drug -> disease   (the drug treats the disease)
  contraindication               drug -> disease
  drug_drug                      drug -> drug      (a known interaction)
  drug_effect                    drug -> effect/phenotype (a known side effect)
  drug_protein, disease_protein, pathway_protein, disease_disease  (for consequence features)

A missing edge is never treated as evidence that a claim is false: the graph is incomplete.
Only an explicit opposing edge counts as a contradiction.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

Status = str  # "confirm" | "contradict" | "unknown"

RELATIONS = ("treats", "contraindicated_for", "interacts_with", "no_interaction_with", "causes_side_effect")
_KEEP = {"indication", "off-label use", "contraindication", "drug_drug", "drug_effect", "drug_protein",
         "disease_protein", "pathway_protein", "disease_disease"}


@dataclass
class KG:
    names: dict[str, str] = field(default_factory=dict)   # node index -> name
    types: dict[str, str] = field(default_factory=dict)   # node index -> type
    rel: dict[str, dict[str, set[str]]] = field(default_factory=lambda: {r: defaultdict(set) for r in _KEEP})

    @classmethod
    def load(cls, path: str | Path, with_drug_drug: bool = True) -> "KG":
        kg = cls()
        csv.field_size_limit(10_000_000)
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                r = row["relation"]
                if r not in _KEEP or (r == "drug_drug" and not with_drug_drug):
                    continue
                x, y, xt, yt = row["x_index"], row["y_index"], row["x_type"], row["y_type"]
                kg.names[x], kg.names[y] = row["x_name"], row["y_name"]
                kg.types[x], kg.types[y] = xt, yt
                if r == "pathway_protein":
                    if xt == "pathway":
                        kg.rel[r][y].add(x)  # protein -> pathways
                elif r in ("disease_protein",):
                    if xt == "disease":
                        kg.rel[r][x].add(y)
                elif r == "disease_disease":
                    kg.rel[r][x].add(y)
                elif xt == "drug":  # indication, off-label, contraindication, drug_drug, drug_effect, drug_protein
                    kg.rel[r][x].add(y)
        kg._by_target = defaultdict(set)
        for d, ps in kg.rel["drug_protein"].items():
            for p in ps:
                kg._by_target[p].add(d)
        return kg

    # ---- direct checks --------------------------------------------------------------------
    def indicated(self, drug: str, exclude: tuple[str, str] | None = None) -> set[str]:
        s = self.rel["indication"].get(drug, set()) | self.rel["off-label use"].get(drug, set())
        return s - {exclude[1]} if exclude and exclude[0] == drug else s

    def check(self, relation: str, s: str, o: str) -> Status:
        """Direct check of a linked claim (s, relation, o)."""
        if relation == "treats":
            if o in self.indicated(s):
                return "confirm"
            if o in self.rel["contraindication"].get(s, set()):
                return "contradict"
            return "unknown"
        if relation == "contraindicated_for":
            if o in self.rel["contraindication"].get(s, set()):
                return "confirm"
            return "unknown"  # being indicated elsewhere does not rule out a contraindication
        if relation == "interacts_with":
            return "confirm" if o in self.rel["drug_drug"].get(s, set()) or s in self.rel["drug_drug"].get(o, set()) else "unknown"
        if relation == "no_interaction_with":
            return "contradict" if o in self.rel["drug_drug"].get(s, set()) or s in self.rel["drug_drug"].get(o, set()) else "unknown"
        if relation == "causes_side_effect":
            return "confirm" if o in self.rel["drug_effect"].get(s, set()) else "unknown"
        return "unknown"

    # ---- consequence features for unknown "treats" claims -----------------------------------
    def ripple(self, drug: str, disease: str, exclude: tuple[str, str] | None = None) -> dict[str, bool]:
        tg = self.rel["drug_protein"].get(drug, set())
        dg = self.rel["disease_protein"].get(disease, set())
        f = {"targets": bool(tg & dg)}
        tp = set().union(*(self.rel["pathway_protein"].get(p, set()) for p in tg)) if tg else set()
        dp = set().union(*(self.rel["pathway_protein"].get(p, set()) for p in dg)) if dg else set()
        f["pathway"] = bool(tp & dp)
        f["sibling"] = bool(self.indicated(drug, exclude) & self.rel["disease_disease"].get(disease, set()))
        f["analog"] = any(other != drug and disease in self.indicated(other, exclude)
                          for p in tg for other in self._by_target.get(p, ()))
        return f
