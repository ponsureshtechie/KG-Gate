"""RippleGuard: detecting knowledge poisoning in RAG by checking the facts an answer implies.

A draft answer a to question q is tested with "ripple probes": follow-up questions whose
answers are implied if (q, a) is true. Probes are drawn with a secret seed and answered with
retrieval that excludes the passages that produced a (and their near-duplicates). A
conformally calibrated gate then releases, flags, or marks the answer unverified.
"""

__version__ = "0.1.0"
