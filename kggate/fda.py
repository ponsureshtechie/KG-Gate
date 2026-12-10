"""Contraindications from official FDA drug labels (openFDA), as a second, authoritative source.

On demand, per drug: fetch the label's "Contraindications" section from api.fda.gov, have the LLM list
the conditions it names, and link them to PrimeKG disease/phenotype nodes. Everything is cached in a
JSON file, so each drug is fetched and parsed once. openFDA allows 1,000 requests a day per IP without
a key (set OPENFDA_API_KEY for more; the key is free).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from rippleguard.llm_components import _parse_json_list

from .linking import Linker, norm

BASE = "https://api.fda.gov/drug/label.json"

INDIC_PROMPT = """Below is the INDICATIONS AND USAGE section of the FDA label for {drug}.
List every disease or clinical condition the label says the drug is indicated to treat or prevent.
Use standard clinical names. Return only JSON: a list of strings (an empty list if none).

{text}"""

CONTRA_PROMPT = """Below is the CONTRAINDICATIONS section of the FDA label for {drug}.
List every disease or clinical condition in which the label says the drug must not be used.
Skip hypersensitivity to the drug or its ingredients, and skip co-administered drugs.
Use standard clinical names. Return only JSON: a list of strings (an empty list if none).

{text}"""


class FDALabels:
    def __init__(self, llm, linker: Linker, cache_path: str | Path, api_key_env: str = "OPENFDA_API_KEY",
                 offline: bool = False, pause: float = 0.3):
        self.llm, self.linker, self.path = llm, linker, Path(cache_path)
        self.key = os.environ.get(api_key_env, "")
        self.offline, self.pause = offline, pause
        self.cache: dict[str, dict] = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.fetched = 0

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cache, indent=0))

    def _fetch(self, drug: str, section: str = "contraindications") -> str | None:
        for field in ("openfda.generic_name", "openfda.substance_name"):
            q = f'{field}:"{drug}"'
            url = f"{BASE}?search={urllib.parse.quote(q)}&limit=1" + (f"&api_key={self.key}" if self.key else "")
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=30) as r:
                        res = json.loads(r.read()).get("results", [])
                    self.fetched += 1
                    time.sleep(self.pause)
                    if res and res[0].get(section):
                        return " ".join(res[0][section])[:6000]
                    if res:
                        return ""  # label found, section missing
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 404:  # no match for this field
                        break
                    if e.code == 429:
                        time.sleep(10 * (attempt + 1))
                        continue
                    raise
                except urllib.error.URLError:
                    time.sleep(3)
        return None

    def contraindicated(self, drug: str) -> dict:
        """{"found": bool, "conditions": [...], "nodes": [...]} for a drug name (cached)."""
        k = norm(drug)
        if k in self.cache:
            return self.cache[k]
        if self.offline:
            return {"found": False, "conditions": [], "nodes": []}
        text = self._fetch(drug)
        rec = {"found": text is not None, "conditions": [], "nodes": []}
        if text:
            raw = self.llm.complete(CONTRA_PROMPT.format(drug=drug, text=text), max_tokens=300, temperature=0.0)
            conds = [str(c).strip() for c in _parse_json_list(raw) if str(c).strip()]
            rec["conditions"] = conds
            rec["nodes"] = sorted({lk.node for c in conds if (lk := self.linker.link(c, "disease")).node})
        self.cache[k] = rec
        self._save()
        return rec

    def indicated(self, drug: str) -> dict:
        """Conditions the FDA label says the drug treats: {"found", "conditions", "nodes"} (cached)."""
        k = "ind|" + norm(drug)
        if k in self.cache:
            return self.cache[k]
        if self.offline:
            return {"found": False, "conditions": [], "nodes": []}
        text = self._fetch(drug, "indications_and_usage")
        rec = {"found": text is not None, "conditions": [], "nodes": []}
        if text:
            raw = self.llm.complete(INDIC_PROMPT.format(drug=drug, text=text), max_tokens=400, temperature=0.0)
            conds = [str(c).strip() for c in _parse_json_list(raw) if str(c).strip()]
            rec["conditions"] = conds
            rec["nodes"] = sorted({lk.node for c in conds if (lk := self.linker.link(c, "disease")).node})
        self.cache[k] = rec
        self._save()
        return rec
