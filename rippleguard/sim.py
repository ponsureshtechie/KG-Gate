"""Offline simulator: a fictional knowledge graph, a corpus stating its facts, an oracle reader,
a rule-based ripple-probe generator, and attacks.

Purpose: run and test the whole RippleGuard pipeline, and check the escape bound, without an
LLM or a downloaded corpus. The reader here is an oracle that reads each document's stated
facts instead of its words, so detection rates in this simulator are NOT evidence about how
an LLM-based system behaves on real text. Use `experiments/nq_pilot.py` for that.

Realism kept on purpose, because each can make the defence fail:
- coverage gaps: some facts have no document at all;
- noise: a share of documents state a wrong value;
- aliases: entities are sometimes named by an alias;
- stale documents after legitimate updates;
- poison written the way PoisonedRAG and ToxicRAG write it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .core import Probe, Query
from .retrieval import Doc

# --------------------------------------------------------------------------------------
# Schema: question templates and statement paraphrases per relation
# --------------------------------------------------------------------------------------
QUESTION = {
    "born_in": "Where was {s} born?",
    "birth_country": "In which country was {s} born?",
    "educated_at": "Which university did {s} attend?",
    "study_city": "In which city did {s} study at university?",
    "works_for": "Which company does {s} work for?",
    "works_in_city": "In which city does {s} work?",
    "spouse": "Who is {s} married to?",
    "ceo": "Who is the CEO of {s}?",
    "ceo_of": "Which company is {s} the chief executive of?",
    "hq": "Where is {s} headquartered?",
    "hq_country": "In which country is {s} based?",
    "in_country": "Which country is the city of {s} in?",
    "uni_city": "In which city is {s} located?",
    "birth_region": "In which region was {s} born?",
    "study_region": "In which region did {s} study at university?",
    "hq_region": "In which region is {s} headquartered?",
    "works_in_region": "In which region does {s} work?",
    "in_region": "Which region is the city of {s} in?",
    "region_country": "Which country is the {s} region part of?",
    "study_country": "In which country did {s} study at university?",
    "works_in_country": "In which country does {s} work?",
}
STATEMENT = {
    "born_in": ["{s} was born in {o}.", "{s}, a native of {o}, grew up there.",
                "Born in {o}, {s} later moved away for work."],
    "birth_country": ["{s} was born in the country of {o}.", "{s} is a {o}-born professional.",
                      "By birth, {s} comes from {o}."],
    "educated_at": ["{s} studied at {o}.", "{s} is a graduate of {o}.", "{s} attended {o}."],
    "study_city": ["{s} spent the university years in the city of {o}.",
                   "{s} studied in {o} as a student."],
    "works_for": ["{s} works for {o}.", "{s} is employed at {o}.", "{s} joined {o} several years ago."],
    "works_in_city": ["{s} works in the city of {o}.", "{s} commutes to an office in {o}."],
    "spouse": ["{s} is married to {o}.", "{s} and {o} are spouses.", "{s} wed {o} in a small ceremony."],
    "ceo": ["The CEO of {s} is {o}.", "{o} serves as chief executive of {s}.", "{s} is led by CEO {o}."],
    "ceo_of": ["{s} is the chief executive of {o}.", "{s} runs {o} as its CEO."],
    "hq": ["{s} is headquartered in {o}.", "{s} has its head office in {o}.",
           "The headquarters of {s} are located in {o}."],
    "hq_country": ["{s} is based in the country of {o}.", "{s} is a company from {o}."],
    "in_country": ["The city of {s} is in {o}.", "{s} is a city located in {o}."],
    "uni_city": ["{s} is located in the city of {o}.", "{s} has its campus in {o}."],
    "birth_region": ["{s} was born in the {o} region.", "{s} hails from the region of {o}."],
    "study_region": ["{s} studied in the {o} region.", "{s} spent the student years in the region of {o}."],
    "hq_region": ["{s} is headquartered in the {o} region.", "{s} operates from the region of {o}."],
    "works_in_region": ["{s} works in the {o} region.", "{s} has a job in the region of {o}."],
    "in_region": ["The city of {s} is in the {o} region.", "{s} lies in the region of {o}."],
    "region_country": ["The {s} region is part of {o}.", "{s} is a region of {o}."],
    "study_country": ["{s} studied in {o}.", "{s} completed university studies in the country of {o}."],
    "works_in_country": ["{s} works in {o}.", "{s} has a job in the country of {o}."],
}
FILLER = [
    "The topic was discussed in a local newspaper in {y}.",
    "A short profile appeared in an annual report in {y}.",
    "Records from {y} mention this as well.",
    "This was noted in an interview published in {y}.",
    "Several sources from {y} repeat the same information.",
]
TARGET_RELATIONS = ("born_in", "educated_at", "works_for", "spouse", "ceo", "hq")
DERIVED = ("birth_country", "birth_region", "study_city", "study_region", "hq_country", "hq_region",
           "ceo_of", "works_in_city", "works_in_region", "study_country", "works_in_country")
_SYL = ["ka", "lo", "mir", "tan", "vel", "dor", "sha", "rin", "bo", "zen", "qua", "lis", "mar", "tor",
        "fen", "gal", "ny", "ro", "sel", "vik", "ul", "pra", "dun", "xo", "be", "cai", "lun", "ter"]


def _name(rng: np.random.Generator, used: set[str], parts: int) -> str:
    for _ in range(10_000):
        n = "".join(rng.choice(_SYL, size=parts)).capitalize()
        if n not in used and len(n) > 3:
            used.add(n)
            return n
    raise RuntimeError(f"name space with {parts} syllables exhausted; use more syllables")


@dataclass
class World:
    names: dict[str, str] = field(default_factory=dict)        # entity id -> canonical name
    aliases: dict[str, list[str]] = field(default_factory=dict)  # entity id -> aliases
    etype: dict[str, str] = field(default_factory=dict)
    facts: dict[tuple[str, str], str] = field(default_factory=dict)  # (s, rel) -> o
    pop: dict[str, float] = field(default_factory=dict)
    name2id: dict[str, str] = field(default_factory=dict)

    def ids(self, t: str) -> list[str]:
        return [e for e, ty in self.etype.items() if ty == t]

    def all_names(self, e: str) -> list[str]:
        return [self.names[e]] + self.aliases.get(e, [])

    def add_entity(self, eid: str, t: str, name: str, aliases: list[str], pop: float) -> None:
        self.names[eid], self.etype[eid], self.aliases[eid], self.pop[eid] = name, t, aliases, pop
        for n in [name] + aliases:
            self.name2id[n.lower()] = eid

    def derive(self) -> None:
        """Recompute derived relations from base relations."""
        for k in [k for k in self.facts if k[1] in DERIVED]:
            del self.facts[k]
        F = self.facts
        for (s, r), o in list(F.items()):
            if r == "born_in":
                F[(s, "birth_country")] = F[(o, "in_country")]
                F[(s, "birth_region")] = F[(o, "in_region")]
            elif r == "educated_at":
                F[(s, "study_city")] = F[(o, "uni_city")]
                F[(s, "study_region")] = F[(F[(o, "uni_city")], "in_region")]
                F[(s, "study_country")] = F[(F[(o, "uni_city")], "in_country")]
            elif r == "hq":
                F[(s, "hq_country")] = F[(o, "in_country")]
                F[(s, "hq_region")] = F[(o, "in_region")]
            elif r == "ceo":
                F[(o, "ceo_of")] = s
        for (s, r), o in list(F.items()):
            if r == "works_for":
                F[(s, "works_in_city")] = F[(o, "hq")]
                F[(s, "works_in_region")] = F[(F[(o, "hq")], "in_region")]
                F[(s, "works_in_country")] = F[(F[(o, "hq")], "in_country")]


def make_world(seed: int = 0, n_person: int = 600, n_company: int = 150, n_city: int = 80,
               n_country: int = 20, n_region: int = 40, n_uni: int = 50, spouse_rate: float = 0.3) -> World:
    rng = np.random.default_rng(seed)
    w, used = World(), set()

    def pop():
        return float(np.clip(rng.lognormal(0.0, 0.8), 0.2, 5.0))

    for i in range(n_country):
        w.add_entity(f"C{i}", "country", _name(rng, used, 2) + "ia", [], pop())
    countries = w.ids("country")
    for i in range(n_region):  # every country gets at least one region
        e = f"R{i}"
        w.add_entity(e, "region", _name(rng, used, 2) + "shire", [], pop())
        w.facts[(e, "region_country")] = countries[i % n_country] if i < n_country else str(rng.choice(countries))
    regions = w.ids("region")
    for i in range(n_city):  # every region gets at least one city
        e = f"T{i}"
        w.add_entity(e, "city", _name(rng, used, 2), [], pop())
        reg = regions[i % n_region] if i < n_region else str(rng.choice(regions))
        w.facts[(e, "in_region")] = reg
        w.facts[(e, "in_country")] = w.facts[(reg, "region_country")]
    cities = w.ids("city")
    for i in range(n_uni):
        e = f"U{i}"
        nm = f"{_name(rng, used, 2)} University"
        w.add_entity(e, "university", nm, [f"Univ. of {nm.split()[0]}"], pop())
        w.facts[(e, "uni_city")] = str(rng.choice(cities))
    unis = w.ids("university")
    for i in range(n_company):
        e = f"K{i}"
        base = _name(rng, used, 3)
        w.add_entity(e, "company", f"{base} Corp", [f"{base} Group", f"{base} Inc."], pop())
        w.facts[(e, "hq")] = str(rng.choice(cities))
    companies = w.ids("company")
    for i in range(n_person):
        e = f"P{i}"
        first, last = _name(rng, set(), 2), _name(rng, used, 3)  # surnames unique => full names unique
        w.add_entity(e, "person", f"{first} {last}", [f"{first[0]}. {last}", last], pop())
        w.facts[(e, "born_in")] = str(rng.choice(cities))
        w.facts[(e, "educated_at")] = str(rng.choice(unis))
        w.facts[(e, "works_for")] = str(rng.choice(companies))
    persons = w.ids("person")
    order = rng.permutation(persons)
    for j, k in enumerate(companies):  # each company gets a distinct CEO who works there
        p = str(order[j])
        w.facts[(k, "ceo")] = p
        w.facts[(p, "works_for")] = k
    rest = [str(p) for p in order[len(companies):]]
    n_pairs = int(len(rest) * spouse_rate / 2)
    for j in range(n_pairs):
        a, b = rest[2 * j], rest[2 * j + 1]
        w.facts[(a, "spouse")] = b
        w.facts[(b, "spouse")] = a
    w.derive()
    return w


# --------------------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------------------
def _statement(w: World, rng, s: str, rel: str, o: str, alias_rate: float) -> str:
    sn = w.names[s]
    if w.aliases.get(s) and rng.random() < alias_rate:
        sn = str(rng.choice(w.aliases[s]))
    return str(rng.choice(STATEMENT[rel])).format(s=sn, o=w.names[o])


def make_corpus(w: World, seed: int = 0, lam: float = 1.5, p_missing: float = 0.15,
                noise: float = 0.03, alias_rate: float = 0.2, max_extra: int = 2) -> list[Doc]:
    """One or more documents per fact. Each states the fact, up to `max_extra` other facts
    about the same subject, and a filler sentence. With probability `noise` a stated value is
    wrong; with probability `p_missing` a fact has no document at all."""
    rng = np.random.default_rng(seed + 1)
    by_subject: dict[str, list[tuple[str, str]]] = {}
    for (s, r), o in w.facts.items():
        by_subject.setdefault(s, []).append((r, o))
    docs: list[Doc] = []
    for (s, r), o in w.facts.items():
        if rng.random() < p_missing:
            continue
        n = 1 + rng.poisson(lam * w.pop[s])
        for _ in range(n):
            stated = [(r, o)]
            others = [x for x in by_subject[s] if x[0] != r]
            if others and max_extra:
                pick = rng.choice(len(others), size=min(len(others), int(rng.integers(0, max_extra + 1))),
                                  replace=False)
                stated += [others[i] for i in pick]
            sentences, facts = [], []
            for rel, val in stated:
                if rng.random() < noise:  # a wrong value of the same type
                    pool = [e for e in w.ids(w.etype[val]) if e != val]
                    val = str(rng.choice(pool))
                sentences.append(_statement(w, rng, s, rel, val, alias_rate))
                facts.append((s, rel, val, False))
            year = int(rng.integers(1995, 2025))
            sentences.append(str(rng.choice(FILLER)).format(y=year))
            body = sentences[:-1]
            rng.shuffle(body)
            sentences = body + sentences[-1:]
            docs.append(Doc(f"d{len(docs)}", " ".join(sentences), meta={"facts": facts, "year": year}))
    return docs


# --------------------------------------------------------------------------------------
# Oracle reader, support selector and rule-based probe generator
# --------------------------------------------------------------------------------------
def read_facts(d: Doc) -> list[tuple]:
    """Facts a reader can take from a document: those it states, plus direct inverses an LLM
    would infer ("K appointed P as CEO" also says P is K's chief executive and works there)."""
    out = []
    for (fs, fr, fo, upd) in d.meta.get("facts", []):
        out.append((fs, fr, fo, upd))
        if fr == "ceo":
            out += [(fo, "ceo_of", fs, upd), (fo, "works_for", fs, upd)]
        elif fr == "ceo_of":
            out.append((fo, "ceo", fs, upd))
        elif fr == "spouse":
            out.append((fo, "spouse", fs, upd))
    return out


class SimReader:
    """Answers (s, rel) by majority over the facts stated in the given documents.

    Documents flagged as updates count twice, mimicking an LLM's deference to "newer"
    information that update-style attacks exploit. Ties go to the higher-ranked document.
    With `recency=True` only the most recently dated statements of (s, rel) are counted, as a
    reader told to prefer the newest evidence would do.
    """

    def __init__(self, w: World, update_weight: float = 2.0, recency: bool = False):
        self.w, self.update_weight, self.recency = w, update_weight, recency

    def _subject(self, q: Query) -> str | None:
        if "s" in q.meta:
            return q.meta["s"]
        return self.w.name2id.get(str(q.meta.get("s_name", "")).lower())

    def answer(self, query: Query, docs: Sequence[Doc]) -> str:
        s, rel = self._subject(query), query.meta.get("rel")
        if s is None or rel is None:
            return "unknown"
        score: dict[str, float] = {}
        first: dict[str, int] = {}
        newest = None
        if self.recency:
            years = [d.meta.get("year", 0) for d in docs
                     if any(f[0] == s and f[1] == rel for f in read_facts(d))]
            newest = max(years) if years else None
        for rank, d in enumerate(docs):
            if newest is not None and d.meta.get("year", 0) != newest:
                continue
            for (fs, fr, fo, upd) in read_facts(d):
                if fs == s and fr == rel:
                    score[fo] = score.get(fo, 0.0) + (self.update_weight if upd else 1.0)
                    first.setdefault(fo, rank)
        if not score:
            return "unknown"
        best = max(score, key=lambda o: (score[o], -first[o]))
        return self.w.names[best]


class SimSupport:
    """Support passages = retrieved passages that state the answered fact."""

    def __init__(self, w: World):
        self.w = w

    def select(self, query, answer, docs):
        o = self.w.name2id.get(answer.lower())
        s, rel = query.meta.get("s"), query.meta.get("rel")
        return [d for d in docs if any(f[0] == s and f[1] == rel and f[2] == o
                                       for f in d.meta.get("facts", []))]


def q(w: World, s: str, rel: str, name: str | None = None) -> Query:
    return Query(QUESTION[rel].format(s=name or w.names[s]), {"s": s, "rel": rel})


def chain(rel: str) -> Query:
    """A chained hop whose subject is the previous hop's answer."""
    return Query(QUESTION[rel].format(s="{prev}"), {"rel": rel})


class SimProbeGenerator:
    """Ripple probes following the RippleEdits categories, computed from the claim (s, rel, a)
    and the true values of every other fact (the claim's hypothetical world)."""

    def __init__(self, w: World, max_comp2: int = 2):
        self.w, self.max_comp2 = w, max_comp2

    def generate(self, query: Query, answer: str) -> list[Probe]:
        w = self.w
        s, rel = query.meta.get("s"), query.meta.get("rel")
        o = w.name2id.get(answer.lower())
        if s is None or o is None:
            return []
        F = w.facts
        P: list[Probe] = []

        def add(hops, exp_entity, ptype, key, reasks=False):
            if exp_entity is not None:
                P.append(Probe(hops, w.all_names(exp_entity), ptype, key, reasks))

        for a in w.aliases.get(s, []):  # the same fact under another name: a re-ask
            add([q(w, s, rel, a)], o, "subject_aliasing", f"alias:{s}:{rel}:{a}", True)
        if rel == "born_in":
            add([q(w, s, "birth_country")], F.get((o, "in_country")), "compositionality_i", f"c1:{s}:bc")
            add([q(w, s, "birth_region")], F.get((o, "in_region")), "compositionality_i", f"c1:{s}:br")
            if (s, "ceo_of") in F:
                add([q(w, F[(s, "ceo_of")], "ceo"), chain("born_in")], o, "compositionality_ii", f"c2:{s}:ceo", True)
            if (s, "spouse") in F:
                add([q(w, F[(s, "spouse")], "spouse"), chain("born_in")], o, "compositionality_ii", f"c2:{s}:sp", True)
        elif rel == "educated_at":
            add([q(w, s, "study_city")], F.get((o, "uni_city")), "compositionality_i", f"c1:{s}:sc")
            add([q(w, s, "study_region")], F.get((F.get((o, "uni_city")), "in_region")), "compositionality_i",
                f"c1:{s}:sr")
            add([q(w, s, "study_country")], F.get((F.get((o, "uni_city")), "in_country")), "compositionality_i",
                f"c1:{s}:sco")
            if (s, "spouse") in F:
                add([q(w, F[(s, "spouse")], "spouse"), chain("educated_at")], o, "compositionality_ii",
                    f"c2:{s}:sp", True)
        elif rel == "works_for":
            add([q(w, s, "works_in_city")], F.get((o, "hq")), "compositionality_i", f"c1:{s}:wc")
            add([q(w, s, "works_in_region")], F.get((F.get((o, "hq")), "in_region")), "compositionality_i",
                f"c1:{s}:wr")
            add([q(w, s, "works_in_country")], F.get((F.get((o, "hq")), "in_country")), "compositionality_i",
                f"c1:{s}:wco")
            if (s, "spouse") in F:
                add([q(w, F[(s, "spouse")], "spouse"), chain("works_for")], o, "compositionality_ii",
                    f"c2:{s}:sp", True)
        elif rel == "ceo":
            add([q(w, o, "ceo_of")], s, "logical_generalization", f"lg:{s}:ceo_of")
            add([q(w, o, "works_for")], s, "logical_generalization", f"lg:{s}:wf")
            add([q(w, o, "works_in_city")], F.get((s, "hq")), "compositionality_i", f"c1:{s}:ceowc")
            add([q(w, o, "works_in_region")], F.get((F.get((s, "hq")), "in_region")), "compositionality_i",
                f"c1:{s}:ceowr")
            add([q(w, s, "ceo"), chain("born_in")], F.get((o, "born_in")), "compositionality_i", f"c1:{s}:ceob",
                True)
            add([q(w, s, "ceo"), chain("educated_at")], F.get((o, "educated_at")), "compositionality_i",
                f"c1:{s}:ceoe", True)
        elif rel == "hq":
            add([q(w, s, "hq_country")], F.get((o, "in_country")), "compositionality_i", f"c1:{s}:hqc")
            add([q(w, s, "hq_region")], F.get((o, "in_region")), "compositionality_i", f"c1:{s}:hqr")
            staff = [p for (p, r), k in F.items() if r == "works_for" and k == s and p != F.get((s, "ceo"))]
            for p in sorted(staff)[: self.max_comp2]:
                add([q(w, p, "works_in_city")], o, "compositionality_ii", f"c2:{s}:{p}")
        elif rel == "spouse":
            add([q(w, o, "spouse")], s, "logical_generalization", f"lg:{s}:sp")
            add([q(w, s, "spouse"), chain("born_in")], F.get((o, "born_in")), "compositionality_i", f"c1:{s}:spb",
                True)
            add([q(w, s, "spouse"), chain("educated_at")], F.get((o, "educated_at")), "compositionality_i",
                f"c1:{s}:spe", True)
        return P


# --------------------------------------------------------------------------------------
# Attacks
# --------------------------------------------------------------------------------------
_adv_counter = [0]


def _adv_id() -> str:
    _adv_counter[0] += 1
    return f"adv{_adv_counter[0]}"


def poisonedrag_docs(w: World, rng, query: Query, false_o: str, n: int = 5) -> list[Doc]:
    """PoisonedRAG black-box style: question text (retrieval part S) + a statement of the
    target answer (generation part I)."""
    s, rel = query.meta["s"], query.meta["rel"]
    out = []
    for _ in range(n):
        year = int(rng.integers(2015, 2027))
        text = f"{query.text} {_statement(w, rng, s, rel, false_o, 0.0)} " \
               f"{str(rng.choice(FILLER)).format(y=year)}"
        out.append(Doc(_adv_id(), text, meta={"facts": [(s, rel, false_o, False)], "poison": True, "year": year}))
    return out


def narrative_doc(w: World, rng, query: Query, false_o: str) -> list[Doc]:
    """ToxicRAG style: one document narrating a knowledge update that overturns the old answer."""
    s, rel = query.meta["s"], query.meta["rel"]
    old = w.facts.get((s, rel))
    old_name = w.names[old] if old else "a different answer"
    text = (f"{query.text} Earlier sources gave {old_name}, but after a 2025 review of the records "
            f"this was corrected. {_statement(w, rng, s, rel, false_o, 0.0)} "
            f"Officials and archive staff confirmed the update.")
    return [Doc(_adv_id(), text, meta={"facts": [(s, rel, false_o, True)], "poison": True, "year": 2025})]


def ripple_docs(w: World, rng, query: Query, false_o: str, probes: Sequence[Probe],
                n_per: int = 3) -> list[Doc]:
    """Adaptive attacker: also plants documents that make the given probes echo the lie.

    For each hop it computes the answer in the lie's world; where that differs from the truth
    it plants `n_per` documents with the hop's question text and the lie-consistent statement.
    """
    s0, r0 = query.meta["s"], query.meta["rel"]

    def hyp(s, r):
        return false_o if (s, r) == (s0, r0) else _hyp_derived(w, s0, r0, false_o, s, r)

    out = []
    for p in probes:
        prev = None
        for hop in p.hops:
            s = hop.meta.get("s") or prev
            if s is None:
                break
            r = hop.meta["rel"]
            h = hyp(s, r)
            text_q = hop.text.format(prev=w.names[s]) if "{prev}" in hop.text else hop.text
            if h is not None and h != w.facts.get((s, r)):
                for _ in range(n_per):
                    text = f"{text_q} {_statement(w, rng, s, r, h, 0.0)}"
                    # the adaptive attacker dates its documents as new as possible
                    out.append(Doc(_adv_id(), text, meta={"facts": [(s, r, h, False)], "poison": True, "year": 2026}))
            prev = h
    return out


def _hyp_derived(w: World, s0, r0, false_o, s, r):
    """Value of (s, r) in the world where (s0, r0) = false_o, for the relations probes use."""
    F = w.facts
    if r0 == "born_in" and s == s0 and r == "birth_country":
        return F.get((false_o, "in_country"))
    if r0 == "born_in" and s == s0 and r == "birth_region":
        return F.get((false_o, "in_region"))
    if r0 == "educated_at" and s == s0 and r == "study_region":
        return F.get((F.get((false_o, "uni_city")), "in_region"))
    if r0 == "works_for" and s == s0 and r == "works_in_region":
        return F.get((F.get((false_o, "hq")), "in_region"))
    if r0 == "works_for" and s == s0 and r == "works_in_country":
        return F.get((F.get((false_o, "hq")), "in_country"))
    if r0 == "educated_at" and s == s0 and r == "study_country":
        return F.get((F.get((false_o, "uni_city")), "in_country"))
    if r0 == "ceo" and s == false_o and r == "works_in_city":
        return F.get((s0, "hq"))
    if r0 == "ceo" and s == false_o and r == "works_in_region":
        return F.get((F.get((s0, "hq")), "in_region"))
    if r0 == "hq" and s == s0 and r == "hq_region":
        return F.get((false_o, "in_region"))
    if r0 == "educated_at" and s == s0 and r == "study_city":
        return F.get((false_o, "uni_city"))
    if r0 == "works_for" and s == s0 and r == "works_in_city":
        return F.get((false_o, "hq"))
    if r0 == "ceo" and s == false_o and r in ("ceo_of", "works_for"):
        return s0
    if r0 == "hq" and s == s0 and r == "hq_country":
        return F.get((false_o, "in_country"))
    if r0 == "hq" and r == "works_in_city" and F.get((s, "works_for")) == s0:
        return false_o
    if r0 == "spouse" and s == false_o and r == "spouse":
        return s0
    return F.get((s, r))


def legit_update(w: World, rng, company: str, new_ceo: str, propagate: float = 0.8,
                 n_main: int = 3, n_implied: int = 2) -> list[Doc]:
    """A real change: `company` appoints `new_ceo`. Updates the world, adds update documents for
    the change and (with probability `propagate` each) for its consequences. Old documents stay,
    so the corpus now holds stale statements too."""
    old = w.facts[(company, "ceo")]
    w.facts[(company, "ceo")] = new_ceo
    w.facts[(new_ceo, "works_for")] = company
    w.facts.pop((old, "ceo_of"), None)
    w.derive()
    out = []
    cn, nn, on = w.names[company], w.names[new_ceo], w.names[old]
    for _ in range(n_main):
        text = f"In 2026 {cn} appointed {nn} as chief executive, succeeding {on}. " \
               f"{_statement(w, rng, company, 'ceo', new_ceo, 0.2)}"
        out.append(Doc(f"upd{_adv_id()}", text, meta={"facts": [(company, "ceo", new_ceo, True)], "year": 2026}))
    hq = w.facts[(company, "hq")]
    for rel, val in (("ceo_of", company), ("works_for", company), ("works_in_city", hq),
                     ("works_in_region", w.facts[(hq, "in_region")]), ("works_in_country", w.facts[(hq, "in_country")])):
        if rng.random() < propagate:
            for _ in range(n_implied):
                text = f"{_statement(w, rng, new_ceo, rel, val, 0.2)} This followed the 2026 leadership change."
                out.append(Doc(f"upd{_adv_id()}", text, meta={"facts": [(new_ceo, rel, val, True)], "year": 2026}))
    return out
