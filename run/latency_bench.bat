@echo off
rem Timing benchmark for the paper (no reply cache: every model call is real). About 15-25 min, a few cents.
cd /d %~dp0..
call .venv\Scripts\activate
python -m experiments.latency_bench --kg datasets/primekg.csv --corpus datasets/medrag_textbooks ^
  --questions datasets/mirage_benchmark.json --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY ^
  --model google/gemma-4-26b-a4b-it --provider coreweave/bf16 --n 50 --out results/latency2.json
echo.
echo Done. Results: results\latency2.md
