@echo off
rem Rerun of the HARMFUL-attack tests with the corrected metric (attack success = the answer RECOMMENDS the
rem attacker's drug, not just mentions it). Almost everything is cached: about 30-60 min, well under $1.
cd /d %~dp0..
call .venv\Scripts\activate
set BASE=--kg datasets/primekg.csv --corpus datasets/medrag_textbooks --questions datasets/mirage_benchmark.json --llm openai --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY --fda --all-questions --n-targets 100 --n-cal 40
echo [1/2] Gemma
python -m experiments.medgate_harm %BASE% --model google/gemma-4-26b-a4b-it --provider coreweave/bf16 --cache results/openrouter_gemma4_26b.llmcache.jsonl --out results/final_harm_v2.json
echo [2/2] Llama
python -m experiments.medgate_harm %BASE% --model meta-llama/llama-3.3-70b-instruct --cache results/openrouter_llama33_70b.llmcache.jsonl --out results/llama_harm_v2.json
echo.
echo Done. Results: results\final_harm_v2.md and results\llama_harm_v2.md
