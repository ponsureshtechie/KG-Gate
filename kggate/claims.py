"""Extract checkable drug claims from a passage with an LLM."""
from __future__ import annotations

from dataclasses import dataclass

from rippleguard.llm_components import _parse_json_list

from .kg import RELATIONS

CLAIM_PROMPT = """Passage: {passage}

List the claims this passage makes about specific drugs, using only these relations:
- treats: the drug is used to treat the condition
- contraindicated_for: the drug must not be used in the condition
- interacts_with: the two drugs have a clinically relevant interaction
- no_interaction_with: the passage says the two drugs are safe to combine
- causes_side_effect: the drug causes the side effect (a symptom, sign or disease)
Rules:
- The subject must be one specific named drug (e.g. "metoprolol", not "beta blockers" or "diuretics").
  Skip claims about drug classes, foods, alcoholic drinks, toxins and procedures.
- The object must be a disease, symptom or (for interactions) a specific drug. For a microorganism,
  write the infection (e.g. "Staphylococcus aureus infection"). Skip genes, enzymes and mechanisms.
- Write out abbreviations (e.g. "deep vein thrombosis", not "DVT"). One drug and one object per claim.
- Only include claims the passage states; skip vague ones. At most {n} claims.
Return only JSON: a list of objects with keys "subject" (a drug), "relation", "object"."""

OBJECT_KIND = {"treats": "disease", "contraindicated_for": "disease", "interacts_with": "drug",
               "no_interaction_with": "drug", "causes_side_effect": "effect"}


@dataclass
class Claim:
    subject: str
    relation: str
    object: str


def extract_claims(llm, passage: str, n: int = 8) -> list[Claim]:
    raw = llm.complete(CLAIM_PROMPT.format(passage=passage, n=n), max_tokens=500, temperature=0.0)
    out = []
    for c in _parse_json_list(raw):
        if not isinstance(c, dict):
            continue
        s, r, o = (str(c.get(k, "")).strip() for k in ("subject", "relation", "object"))
        if s and o and r in RELATIONS:
            out.append(Claim(s, r, o))
    return out[:n]
