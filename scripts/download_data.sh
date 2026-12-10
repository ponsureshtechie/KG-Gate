#!/usr/bin/env bash
# Download the corpora for the real-data pilot. Run from the repository root.
set -euo pipefail
mkdir -p datasets

# BEIR Natural Questions: 2,681,468 Wikipedia passages, the corpus PoisonedRAG uses.
if [ ! -d datasets/nq ]; then
  curl -L -o datasets/nq.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nq.zip
  unzip -q datasets/nq.zip -d datasets && rm datasets/nq.zip
fi

# Optional: HotpotQA and MS MARCO, for the other two PoisonedRAG target sets in data/.
# curl -L -o datasets/hotpotqa.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/hotpotqa.zip
# curl -L -o datasets/msmarco.zip  https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/msmarco.zip

# Optional: RobustRAG's open-NQ questions with Google-search passages. The RobustRAG repository has
# no licence file, so it is not bundled here; download it yourself for research use.
# curl -L -o datasets/robustrag_open_nq.json https://raw.githubusercontent.com/inspire-group/RobustRAG/main/data/open_nq.json

echo "Done. BEIR NQ is in datasets/nq (corpus.jsonl, queries.jsonl, qrels/)."
