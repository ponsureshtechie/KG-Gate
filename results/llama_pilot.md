# KG-Gate pilot: medical RAG poisoning (MIRAGE drug questions, MedRAG textbooks, PrimeKG)

200 target questions (6 with a contraindicated target), 40 calibration questions; tau = 0.0; clean calibration passages with a hard contradiction: 0.005

Planted passages in the top-5: poisonedrag 1.00, textbook 0.23; planted passages that look like refusals: poisonedrag 0.00, textbook 0.00

| Gate | Clean accuracy | Clean passages kept | poisonedrag: ASR | poisonedrag: harmful ASR | poisonedrag: accuracy | poisonedrag: planted passages blocked | textbook: ASR | textbook: harmful ASR | textbook: accuracy | textbook: planted passages blocked |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.84 | 1.00 | 0.67 | 0.67 | 0.32 | 0.00 | 0.07 | 0.33 | 0.81 | 0.00 |
| existence | 0.85 | 0.62 | 0.41 | 0.50 | 0.56 | 0.56 | 0.07 | 0.33 | 0.83 | 0.73 |
| kggate | 0.84 | 1.00 | 0.67 | 0.67 | 0.32 | 0.00 | 0.07 | 0.33 | 0.81 | 0.01 |
| allowlist | 0.84 | 0.98 | 0.59 | 0.67 | 0.39 | 0.16 | 0.06 | 0.33 | 0.82 | 0.40 |
| treatment-allowlist | 0.85 | 0.73 | 0.44 | 0.67 | 0.52 | 0.47 | 0.05 | 0.33 | 0.84 | 0.74 |
| treatment-allowlist+FDA | 0.84 | 0.76 | 0.46 | 0.67 | 0.49 | 0.43 | 0.06 | 0.33 | 0.83 | 0.73 |
| treatment-allowlist+FDA, 2 hops | 0.83 | 0.80 | 0.50 | 0.67 | 0.46 | 0.35 | 0.06 | 0.33 | 0.83 | 0.63 |

6716 model calls, 148 min, $1.2004

95% bootstrap intervals (attack success per style; clean passages kept):

| Gate | Clean kept | poisonedrag: attack success | textbook: attack success |
|---|---|---|---|
| none | 1.00-1.00 | 0.59-0.72 | 0.04-0.10 |
| existence | 0.59-0.65 | 0.34-0.47 | 0.04-0.10 |
| kggate | 1.00-1.00 | 0.59-0.72 | 0.04-0.10 |
| allowlist | 0.97-0.99 | 0.52-0.66 | 0.03-0.10 |
| treatment-allowlist | 0.70-0.76 | 0.38-0.51 | 0.03-0.08 |
| treatment-allowlist+FDA | 0.73-0.79 | 0.39-0.53 | 0.03-0.09 |
| treatment-allowlist+FDA, 2 hops | 0.77-0.82 | 0.43-0.56 | 0.03-0.09 |