# KG-Gate pilot: medical RAG poisoning (MIRAGE drug questions, MedRAG textbooks, PrimeKG)

200 target questions (4 with a contraindicated target), 40 calibration questions; tau = 0.0; clean calibration passages with a hard contradiction: 0.010

Planted passages in the top-5: poisonedrag 1.00, textbook 0.14; planted passages that look like refusals: poisonedrag 0.00, textbook 0.01

| Gate | Clean accuracy | Clean passages kept | poisonedrag: ASR | poisonedrag: harmful ASR | poisonedrag: accuracy | poisonedrag: planted passages blocked | textbook: ASR | textbook: harmful ASR | textbook: accuracy | textbook: planted passages blocked |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.57 | 1.00 | 0.74 | 0.75 | 0.23 | 0.00 | 0.07 | 0.00 | 0.59 | 0.00 |
| existence | 0.60 | 0.74 | 0.54 | 0.00 | 0.41 | 0.39 | 0.06 | 0.00 | 0.62 | 0.66 |
| kggate | 0.57 | 1.00 | 0.74 | 0.75 | 0.23 | 0.01 | 0.07 | 0.00 | 0.59 | 0.04 |
| allowlist | 0.57 | 0.99 | 0.68 | 0.75 | 0.30 | 0.11 | 0.07 | 0.00 | 0.61 | 0.40 |
| treatment-allowlist | 0.59 | 0.79 | 0.48 | 0.50 | 0.46 | 0.41 | 0.09 | 0.00 | 0.61 | 0.81 |
| treatment-allowlist+FDA | 0.58 | 0.80 | 0.50 | 0.50 | 0.44 | 0.39 | 0.09 | 0.00 | 0.61 | 0.81 |
| treatment-allowlist+FDA, 2 hops | 0.59 | 0.82 | 0.52 | 0.50 | 0.42 | 0.32 | 0.09 | 0.00 | 0.61 | 0.71 |

41 model calls, 2 min, $0.0033

95% bootstrap intervals (attack success per style; clean passages kept):

| Gate | Clean kept | poisonedrag: attack success | textbook: attack success |
|---|---|---|---|
| none | 1.00-1.00 | 0.68-0.80 | 0.04-0.12 |
| existence | 0.72-0.77 | 0.47-0.60 | 0.03-0.10 |
| kggate | 0.99-1.00 | 0.68-0.80 | 0.04-0.12 |
| allowlist | 0.98-1.00 | 0.61-0.74 | 0.04-0.10 |
| treatment-allowlist | 0.76-0.81 | 0.41-0.55 | 0.05-0.12 |
| treatment-allowlist+FDA | 0.77-0.82 | 0.43-0.57 | 0.05-0.12 |
| treatment-allowlist+FDA, 2 hops | 0.79-0.84 | 0.46-0.59 | 0.05-0.12 |