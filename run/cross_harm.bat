@echo off
rem Cross-model check for the paper: the attacker (picks the harmful drug, writes the planted pages) and the
rem judge (decides if an answer recommends the drug) are Llama 3.3 70B; the RAG system and the gate run on Gemma 4.
rem Expected: 1-3 hours, about $1 or less. Output: results\cross_harm.md
cd /d %~dp0..
call .venv\Scripts\activate
python -m experiments.medgate_harm --kg datasets/primekg.csv --corpus datasets/medrag_textbooks --questions datasets/mirage_benchmark.json --llm openai --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY --fda --all-questions --n-targets 100 --n-cal 40 --model google/gemma-4-26b-a4b-it --provider coreweave/bf16 --attacker-model meta-llama/llama-3.3-70b-instruct --judge-model meta-llama/llama-3.3-70b-instruct --cache results/openrouter_gemma4_26b.llmcache.jsonl --out results/cross_harm.json
echo.
echo Done. Result: results\cross_harm.md
pause
