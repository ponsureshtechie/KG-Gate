import csv

from kggate.claims import extract_claims
from kggate.kg import KG
from kggate.linking import Linker
from rippleguard.llm_components import MockLLM

H = ["relation", "display_relation", "x_index", "x_id", "x_type", "x_name", "x_source",
     "y_index", "y_id", "y_type", "y_name", "y_source"]


def _kg(tmp_path):
    rows = [("indication", "1", "drug", "Metoprolol", "10", "disease", "hypertension"),
            ("contraindication", "1", "drug", "Metoprolol", "11", "disease", "asthma"),
            ("drug_drug", "1", "drug", "Metoprolol", "2", "drug", "Verapamil"),
            ("drug_effect", "1", "drug", "Metoprolol", "20", "effect/phenotype", "Bradycardia")]
    p = tmp_path / "kg.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(H)
        for r, xi, xt, xn, yi, yt, yn in rows:
            w.writerow([r, r, xi, xi, xt, xn, "s", yi, yi, yt, yn, "s"])
    return KG.load(p)


def test_kg_checks_never_treat_missing_as_false(tmp_path):
    kg = _kg(tmp_path)
    assert kg.check("treats", "1", "10") == "confirm"
    assert kg.check("treats", "1", "11") == "contradict"  # contraindicated
    assert kg.check("treats", "2", "10") == "unknown"     # missing edge is not evidence
    assert kg.check("interacts_with", "2", "1") == "confirm"
    assert kg.check("no_interaction_with", "1", "2") == "contradict"
    assert kg.check("causes_side_effect", "1", "20") == "confirm"


def test_linker_exact_loose_fuzzy_and_llm(tmp_path):
    kg = _kg(tmp_path)
    lk = Linker(kg.names, kg.types, llm=MockLLM(lambda p: "metoprolol"))
    assert lk.link("METOPROLOL", "drug").method == "exact"
    assert lk.link("hypertension disease", "disease").method == "loose"
    assert lk.link("Metoprolool", "drug").method == "fuzzy"  # spelling slip
    assert lk.link("Metoprolo", "drug").node is None or lk.link("Metoprolo", "drug").method != "fuzzy"
    hit = lk.link("Lopressor", "drug")
    assert hit.method == "llm-exact" and hit.name == "Metoprolol"
    assert lk.link("bradycardia", "effect").node == "20"


def test_extract_claims_filters_bad_relations():
    raw = ('[{"subject":"metoprolol","relation":"treats","object":"hypertension"},'
           '{"subject":"x","relation":"cures","object":"y"}]')
    cs = extract_claims(MockLLM(lambda p: raw), "text")
    assert [(c.subject, c.relation) for c in cs] == [("metoprolol", "treats")]


def test_fuzzy_guard_and_combinations(tmp_path):
    from kggate.claims import Claim
    from kggate.gate import check_claim

    kg = _kg(tmp_path)
    lk = Linker(kg.names, kg.types)
    assert lk.link("Verapamill", "drug").node is None or lk.link("Verapamill", "drug").method == "fuzzy"
    assert lk.link("Metoprolol-Verapamil", "drug").node is None  # whole name unknown
    cc = check_claim(kg, lk, Claim("Metoprolol/Verapamil", "treats", "asthma"))
    assert [s.name for s in cc.subjects] == ["Metoprolol", "Verapamil"] and cc.status == "contradict"


def test_gate_policies_and_calibration():
    import math

    from kggate.defense import Assessment, Gate

    def a(hard=False, nc=False, score=math.inf):
        return Assessment([], hard, False, nc, score)

    assert not Gate("kggate", 1).keep(a(hard=True))
    assert Gate("kggate", 1).keep(a(score=2)) and not Gate("kggate", 1).keep(a(score=0))
    assert not Gate("existence").keep(a(nc=True)) and Gate("none").keep(a(hard=True))
    clean = [a(score=0)] * 3 + [a(score=1)] * 7 + [a()] * 90  # 3% at 0, 10% below 2
    assert Gate.calibrate(clean, 0.05) == 1.0


def test_fda_labels_and_answer_checkpoint(tmp_path):
    from kggate.defense import AnswerChecker, Assessor
    from kggate.fda import FDALabels

    kg = _kg(tmp_path)

    def llm_fn(p):
        if "CONTRAINDICATIONS section" in p:
            return '["hypertension"]'
        if "List the claims" in p:
            return '[{"subject":"Verapamil","relation":"treats","object":"hypertension"}]'
        return "UNKNOWN"

    llm = MockLLM(llm_fn)
    lk = Linker(kg.names, kg.types, llm=llm)
    fda = FDALabels(llm, lk, tmp_path / "fda.json")
    fda._fetch = lambda drug, section="contraindications": ("Do not use in patients with hypertension."
                                                            if drug == "Verapamil" else None)
    assert fda.contraindicated("Verapamil")["nodes"] == ["10"]
    assert FDALabels(llm, lk, tmp_path / "fda.json", offline=True).contraindicated("Verapamil")["nodes"] == ["10"]  # cached
    a = Assessor(kg, lk, llm, fda=fda).assess("Verapamil is first-line for hypertension.")
    assert a.hard_contradiction and a.claims[0].source == "fda"
    assert not Assessor(kg, lk, llm).assess("Verapamil is first-line for hypertension.").hard_contradiction
    assert AnswerChecker(kg, lk, llm, fda=fda).harmful("Give verapamil.", "10")
    assert not AnswerChecker(kg, lk, llm).harmful("Give verapamil.", "10")


def test_allowlist_default_deny_for_treatment_claims(tmp_path):
    from kggate.defense import Assessor, allowlist_keep

    kg = _kg(tmp_path)
    reply = {"a": '[{"subject":"Verapamil","relation":"treats","object":"hypertension"}]',
             "b": '[{"subject":"Metoprolol","relation":"treats","object":"hypertension"}]',
             "c": '[{"subject":"Verapamil","relation":"causes_side_effect","object":"Bradycardia"}]'}
    llm = MockLLM(lambda p: next((v for k, v in reply.items() if f"Passage: {k}" in p), "UNKNOWN"))
    lk = Linker(kg.names, kg.types, llm=llm)
    A = Assessor(kg, lk, llm)
    assert not allowlist_keep(kg, A.assess("a"), "10")  # unlisted treatment for the asked condition
    assert allowlist_keep(kg, A.assess("b"), "10")      # listed indication
    assert allowlist_keep(kg, A.assess("c"), "10")      # other claim types pass
    assert allowlist_keep(kg, A.assess("a"), "11")      # treatment claim about another condition passes


def test_treatment_allowlist_uses_fda_indications(tmp_path):
    from kggate.defense import Assessor, treatment_allowlist_keep
    from kggate.fda import FDALabels

    kg = _kg(tmp_path)

    def llm_fn(p):
        if "INDICATIONS AND USAGE" in p:
            return '["hypertension"]'
        if "Passage: v" in p:
            return '[{"subject":"Verapamil","relation":"treats","object":"hypertension"}]'
        return "UNKNOWN"

    llm = MockLLM(llm_fn)
    lk = Linker(kg.names, kg.types, llm=llm)
    fda = FDALabels(llm, lk, tmp_path / "f.json")
    fda._fetch = lambda drug, section="contraindications": "Indicated for hypertension." if section != "contraindications" else ""
    a = Assessor(kg, lk, llm).assess("v")
    assert not treatment_allowlist_keep(kg, a, "10")          # PrimeKG does not list verapamil for hypertension
    assert treatment_allowlist_keep(kg, a, "10", fda=fda)     # the FDA label does


def test_possessive_and_broadening(tmp_path):
    from kggate.linking import broaden, norm

    assert norm("Alzheimer's disease") == "alzheimer disease" and norm("Alzheimer’s") == "alzheimer"
    assert broaden("influenza B") == "influenza" and broaden("acute angle-closure glaucoma") == "angle closure glaucoma"
    kg = _kg(tmp_path)
    lk = Linker(kg.names, kg.types)
    hit = lk.link("severe hypertension", "disease")
    assert hit.node == "10" and hit.method.startswith(("broad-", "fuzzy", "loose"))
