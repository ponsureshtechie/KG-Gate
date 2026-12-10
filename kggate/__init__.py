"""KG-Gate: knowledge-graph gating of retrieved medical evidence for RAG.

Each retrieved passage's drug claims are checked against PrimeKG before the generator sees it:
contradicted -> block, confirmed -> keep, unknown -> calibrated triage.
"""
