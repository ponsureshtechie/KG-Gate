@echo off
rem Downloads the MedRAG textbook corpus (125,847 passages from 18 medical textbooks, as used by MedRAG/MIRAGE).
rem About 130 MB. MIRAGE questions and PrimeKG are already in datasets\.
cd /d %~dp0..
call .venv\Scripts\activate
pip install -q huggingface_hub rapidfuzz
python -c "from huggingface_hub import snapshot_download; p=snapshot_download('MedRAG/textbooks', repo_type='dataset', local_dir='datasets/medrag_textbooks'); print('saved to', p)"
if errorlevel 1 (
  echo Download failed. Tell Claude the message above.
  exit /b 1
)
echo Done.
