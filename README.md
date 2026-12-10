# KG-Gate: default-deny gating of treatment claims for medical RAG

Code and result files for the paper *"Default-deny gating of treatment claims for medical RAG: a knowledge-grounded defence against harmful poisoning"* (submitted to the Journal of Biomedical Informatics).

KG-Gate sits between the retriever and the language model of a retrieval-augmented generation (RAG) system. It extracts "drug treats condition" claims from every retrieved passage and keeps the passage only if each such claim is a listed indication or off-label use in the PrimeKG knowledge graph or in the drug's FDA label, for the claim's condition or the question's condition (within one ontology hop). Passages without treatment claims pass unchanged.

## Repository layout

| Path | Contents |
| --- | --- |
| `kggate/` | The method: knowledge graph (`kg.py`), entity linking (`linking.py`), claim extraction (`claims.py`), claim checking (`gate.py`), the gates and keep rules (`defense.py`), FDA label lookups (`fda.py`), attack passage generators (`attacks.py`) |
| `rippleguard/` | Shared utilities: LLM clients with caching (`llm_components.py`), BM25 retrieval (`retrieval.py`) |
| `experiments/` | `medgate_harm.py` (harmful-recommendation test), `medgate_pilot.py` (exam-question test), `latency_bench.py` (timing), `link_check.py` (entity-linking check) |
| `run/` | The Windows batch files used for the paper's runs |
| `results/` | Result files behind every table and figure in the paper, and the FDA label cache |
| `tests/` | Unit tests (`pytest`) |

## Setup

Python 3.10 or later.

```
python -m venv .venv
.venv\Scripts\activate            (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pytest -q
```

Data (not redistributed here; download from the original sources and place in `datasets/`):

- MIRAGE benchmark questions, `datasets/mirage_benchmark.json`: https://github.com/Teddy-XiongGZ/MIRAGE
- MedRAG textbook corpus, `datasets/medrag_textbooks/`: https://huggingface.co/datasets/MedRAG/textbooks (`run/download_medical.bat` downloads it)
- PrimeKG, `datasets/primekg.csv` (the `kg.csv` file): https://doi.org/10.7910/DVN/IXA7BM

Models are called through an OpenAI-compatible API (the paper used OpenRouter). Set your key as an environment variable, never in the code:

```
setx OPENROUTER_API_KEY "your-key"      (Linux/macOS: export OPENROUTER_API_KEY=your-key)
```

## Reproducing the paper

| Paper item | Command | Result file |
| --- | --- | --- |
| Table 2 (harmful attacks, Gemma 4 26B) | `run\harm_metric_fix.bat` | `results/final_harm_v2.md` |
| Table 2 (harmful attacks, Llama 3.3 70B) | `run\harm_metric_fix.bat` | `results/llama_harm_v2.md` |
| Table 3 (exam questions) | `run\medgate_final_a.bat`, `run\medgate_final_b.bat` | `results/final_pilot.md`, `results/llama_pilot.md` |
| Section 4.5 (latency and cost) | `run\latency_bench.bat` | `results/latency2.md` |
| Table 5 (cross-model attacker and judge) | `run\cross_harm.bat` | `results/cross_harm.md` |

Each `.md` file is a human-readable summary; the `.json` file next to it holds the full numbers. Language-model outputs vary slightly between providers and over time, so reruns may differ by a few points.

## Responsible use

The experiments generate misinformation passages to test the defence. These planted passages are not included in this repository; they are available to researchers on request. The method is a research prototype and not a clinical decision tool.

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences.
