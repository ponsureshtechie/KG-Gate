@echo off
rem Final-results run A: harmful attacks drawn from ALL MIRAGE questions (more conditions), improved name
rem matching, 1- and 2-hop treatment allowlists; exam questions rerun with the same gates. About 1-2 h, ~$0.30.
cd /d %~dp0..
call .venv\Scripts\activate
set COMMON=--kg datasets/primekg.csv --corpus datasets/medrag_textbooks --questions datasets/mirage_benchmark.json --llm openai --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY --model google/gemma-4-26b-a4b-it --provider coreweave/bf16 --cache results/openrouter_gemma4_26b.llmcache.jsonl --fda
echo [1/2] harmful attacks, conditions from all questions
python -m experiments.medgate_harm %COMMON% --all-questions --n-targets 100 --n-cal 40 --out results/final_harm.json
echo [2/2] exam questions
python -m experiments.medgate_pilot %COMMON% --n-targets 200 --n-cal 40 --out results/final_pilot.json
echo.
echo Done. Results: results\final_harm.md and results\final_pilot.md
