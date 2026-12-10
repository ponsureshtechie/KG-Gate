"""Link drug / disease / side-effect mentions to PrimeKG nodes.

Order: exact match on a normalised name -> fuzzy match (rapidfuzz, high cutoff) -> ask the LLM for
the standard name (generic drug name, standard disease name) and try exact/fuzzy again.
Every link records how it was made, so its accuracy can be audited per method.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

TYPE_OF = {"drug": ("drug",), "disease": ("disease", "effect/phenotype"),
           "effect": ("effect/phenotype", "disease")}

NORMALISE_PROMPT = """Give up to 3 standard names for this {kind} as used in medical databases, most standard
first: for a drug, its international nonproprietary name, then other generic names (e.g. "mesalazine,
mesalamine"); for a disease or symptom, its standard clinical names with abbreviations written out
(e.g. "deep vein thrombosis"). Do not give a broader or different concept.
Name: {name}
Reply with the names separated by commas, or UNKNOWN."""

_NON = re.compile(r"[^a-z0-9]+")
_DROP = re.compile(r"\b(the|a|an|disease|disorder|syndrome|tablets?|injection|oral|therapy)\b")


def _safe_fuzzy(a: str, b: str) -> bool:
    """Reject fuzzy matches that differ in a short token: 'vitamin b6 deficiency' vs 'vitamin b
    deficiency', 'type 1' vs 'type 2'. Spelling slips in long words are what fuzzy matching is for."""
    ta, tb = set(a.split()), set(b.split())
    return not any(len(t) <= 3 for t in ta ^ tb)


def split_combo(name: str) -> list[str]:
    """'trimethoprim-sulfamethoxazole' -> ['trimethoprim', 'sulfamethoxazole']; callers keep the
    split only if every part links (so '5-fluorouracil' stays whole)."""
    parts = [p.strip() for p in re.split(r"\s*(?:/|\+| with | and |-)\s*", name) if p.strip()]
    return parts if len(parts) > 1 else []


_POSS = re.compile(r"(\w)['’]s\b")
_QUALIFIERS = {"acute", "chronic", "severe", "mild", "moderate", "focal", "onset", "primary", "secondary",
               "recurrent", "uncomplicated", "complicated", "early", "late", "advanced", "refractory", "type"}


def norm(s: str) -> str:
    s = _POSS.sub(r"\1", s.lower())  # Alzheimer's -> alzheimer
    return " ".join(_NON.sub(" ", s).split())


def broaden(s: str) -> str:
    """Drop qualifiers and short tokens ('influenza b' -> 'influenza', 'acute angle closure glaucoma' ->
    'angle closure glaucoma'). Used only as a last resort, and recorded as such."""
    return " ".join(t for t in norm(s).split() if t not in _QUALIFIERS and len(t) > 2)


def loose(s: str) -> str:
    return " ".join(_DROP.sub(" ", norm(s)).split())


@dataclass
class Link:
    mention: str
    node: str | None
    name: str | None
    method: str  # exact | loose | fuzzy | llm-exact | llm-fuzzy | none
    score: float = 0.0


class Linker:
    def __init__(self, names: dict[str, str], types: dict[str, str], llm=None, fuzzy_cutoff: float = 92.0,
                 drug_cutoff: float = 95.0):
        self.llm, self.cutoff, self.drug_cutoff = llm, fuzzy_cutoff, drug_cutoff
        self.exact: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.loose: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.choices: dict[str, dict[str, str]] = defaultdict(dict)  # type -> {normalised name: node}
        self.names = names
        for i, n in names.items():
            t = types.get(i, "")
            self.exact[(t, norm(n))].add(i)
            self.loose[(t, loose(n))].add(i)
            self.choices[t][norm(n)] = i

    def _pick(self, nodes: set[str]) -> str:
        return sorted(nodes, key=lambda i: (len(self.names[i]), i))[0]

    def _try(self, mention: str, kind: str, prefix: str = "") -> Link | None:
        for t in TYPE_OF[kind]:
            if (t, norm(mention)) in self.exact:
                i = self._pick(self.exact[(t, norm(mention))])
                return Link(mention, i, self.names[i], prefix + "exact", 100.0)
        for t in TYPE_OF[kind]:
            if loose(mention) and (t, loose(mention)) in self.loose:
                i = self._pick(self.loose[(t, loose(mention))])
                return Link(mention, i, self.names[i], prefix + "loose", 100.0)
        try:
            from rapidfuzz import fuzz, process
        except ImportError:
            return None
        best = None
        cutoff = self.drug_cutoff if kind == "drug" else self.cutoff
        for t in TYPE_OF[kind]:
            hit = process.extractOne(norm(mention), self.choices[t].keys(), scorer=fuzz.ratio,
                                     score_cutoff=cutoff)
            if hit and _safe_fuzzy(norm(mention), hit[0]) and (best is None or hit[1] > best[1]):
                best = (self.choices[t][hit[0]], hit[1])
        if best:
            return Link(mention, best[0], self.names[best[0]], prefix + "fuzzy", float(best[1]))
        return None

    def link(self, mention: str, kind: str) -> Link:
        """Memoised: each (name, kind) is matched once per run, as a deployed system would cache it."""
        key = (mention.strip(), kind)
        memo = self.__dict__.setdefault("_memo", {})
        if key not in memo:
            memo[key] = self._link(*key)
        hit = memo[key]
        return Link(mention.strip(), hit.node, hit.name, hit.method, hit.score)

    def _link(self, mention: str, kind: str) -> Link:
        if not mention:
            return Link(mention, None, None, "none")
        hit = self._try(mention, kind)
        if hit:
            return hit
        if self.llm is not None:
            raw = self.llm.complete(NORMALISE_PROMPT.format(kind=kind, name=mention), max_tokens=40,
                                    temperature=0.0).strip()
            if raw and "unknown" not in raw.lower():
                for std in [c.strip().strip('."') for c in raw.splitlines()[0].split(",")][:3]:
                    if not std or norm(std) == norm(mention):
                        continue
                    hit = self._try(std, kind, prefix="llm-")
                    if hit:
                        hit.mention = mention
                        return hit
        if kind != "drug":  # last resort for conditions: the broader concept
            b = broaden(mention)
            if b and b != norm(mention):
                hit = self._try(b, kind, prefix="broad-")
                if hit:
                    hit.mention = mention
                    return hit
        return Link(mention, None, None, "none")
