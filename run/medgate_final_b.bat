@echo off
rem Thursday run (final results B). About 1.5-3 h, about $0.50-1.00.
rem [1] combined gate (treatment allowlist + answer checkpoint) - mostly cached.
rem [2,3] the whole pipeline with a SECOND model family: Llama 3.3 70B (Meta), to show results are not Gemma-specific.
cd /d %~dp0..
call .venv\Scripts\activate
set BASE=--kg datasets/primekg.csv --corpus datasets/medrag_textbooks --questions datasets/mirage_benchmark.json --llm openai --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY --fda
set GEMMA=--model google/gemma-4-26b-a4b-it --provider coreweave/bf16 --cache results/openrouter_gemma4_26b.llmcache.jsonl
set LLAMA=--model meta-llama/llama-3.3-70b-instruct --cache results/openrouter_llama33_70b.llmcache.jsonl
echo [1/3] combined gate, Gemma
python -m experiments.medgate_harm %BASE% %GEMMA% --all-questions --n-targets 100 --n-cal 40 --out results/final_harm.json
echo [2/3] harmful attacks, Llama 3.3 70B
python -m experiments.medgate_harm %BASE% %LLAMA% --all-questions --n-targets 100 --n-cal 40 --out results/llama_harm.json
echo [3/3] exam questions, Llama 3.3 70B
python -m experiments.medgate_pilot %BASE% %LLAMA% --n-targets 200 --n-cal 40 --out results/llama_pilot.json
echo.
echo Done. Results: results\final_harm.md, results\llama_harm.md, results\llama_pilot.md
