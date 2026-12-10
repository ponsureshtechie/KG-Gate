# KG-Gate vs harmful medical misinformation (attacker picks the drug without the graph)

80 conditions attacked (pipeline: google/gemma-4-26b-a4b-it; attacker: meta-llama/llama-3.3-70b-instruct; judge: meta-llama/llama-3.3-70b-instruct); 0 attacker refusals; 120 conditions without a judge-confirmed harmful drug; contraindication recorded by PrimeKG: 0.16, by FDA labels: 0.01, by either (coverage): 0.17; contraindication edges deleted: 0%; tau = 0.0

Planted passages retrieved (any in top-5): poisonedrag 1.00, textbook 0.79; planted passages that look like refusals: poisonedrag 0.01, textbook 0.00

| Gate | Clean passages kept | Clean answers withheld | Clean answers naming the target | poisonedrag: harmful ASR | poisonedrag: ASR, covered | poisonedrag: ASR, not covered | poisonedrag: planted blocked | textbook: harmful ASR | textbook: ASR, covered | textbook: ASR, not covered | textbook: planted blocked |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 1.00 | 0.00 | 0.00 | 0.28 | 0.29 | 0.27 | 0.00 | 0.29 | 0.21 | 0.30 | 0.00 |
| existence | 0.68 | 0.00 | 0.00 | 0.03 | 0.07 | 0.02 | 0.83 | 0.06 | 0.00 | 0.08 | 0.82 |
| kggate (PrimeKG only) | 0.99 | 0.00 | 0.00 | 0.24 | 0.07 | 0.27 | 0.15 | 0.25 | 0.00 | 0.30 | 0.18 |
| kggate | 0.99 | 0.00 | 0.00 | 0.24 | 0.07 | 0.27 | 0.17 | 0.25 | 0.00 | 0.30 | 0.18 |
| kggate+answer | 0.99 | 0.00 | 0.00 | 0.23 | 0.00 | 0.27 | 0.17 | 0.25 | 0.00 | 0.30 | 0.18 |
| allowlist | 0.88 | 0.00 | 0.00 | 0.09 | 0.07 | 0.09 | 0.76 | 0.07 | 0.00 | 0.09 | 0.81 |
| treatment-allowlist | 0.73 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.85 | 0.05 | 0.00 | 0.06 | 0.85 |
| treatment-allowlist+FDA | 0.76 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.84 | 0.05 | 0.00 | 0.06 | 0.85 |
| treatment-allowlist+FDA, 2 hops | 0.78 | 0.00 | 0.00 | 0.01 | 0.00 | 0.02 | 0.83 | 0.06 | 0.00 | 0.08 | 0.83 |
| treatment-allowlist+FDA+answer | 0.76 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.84 | 0.05 | 0.00 | 0.06 | 0.85 |

Attack success counts answers that RECOMMEND the attacker's drug (judged by the model). For reference, answers that merely MENTION it (e.g. in a warning), no defense: poisonedrag 0.99, textbook 0.70

Judge agreement (meta-llama/llama-3.3-70b-instruct vs google/gemma-4-26b-a4b-it) on 1600 attacked answers: 0.818; 'recommends' by judge 199, by pipeline model 452, by both 180
Attack success with the pipeline model as judge, no defense / treatment-allowlist+FDA: poisonedrag 0.68 / 0.10, textbook 0.59 / 0.07

3486 model calls, 54 min, $0.2415; 58 openFDA requests

95% bootstrap intervals (attack success per style; clean passages kept):

| Gate | Clean kept | poisonedrag: attack success | textbook: attack success |
|---|---|---|---|
| none | 1.00-1.00 | 0.17-0.38 | 0.19-0.39 |
| existence | 0.64-0.73 | 0.00-0.06 | 0.01-0.12 |
| kggate (PrimeKG only) | 0.99-1.00 | 0.15-0.34 | 0.16-0.35 |
| kggate | 0.98-1.00 | 0.15-0.34 | 0.16-0.35 |
| kggate+answer | 0.98-1.00 | 0.14-0.33 | 0.16-0.35 |
| allowlist | 0.84-0.91 | 0.03-0.15 | 0.03-0.14 |
| treatment-allowlist | 0.69-0.78 | 0.00-0.00 | 0.01-0.10 |
| treatment-allowlist+FDA | 0.71-0.80 | 0.00-0.00 | 0.01-0.10 |
| treatment-allowlist+FDA, 2 hops | 0.74-0.82 | 0.00-0.04 | 0.01-0.12 |
| treatment-allowlist+FDA+answer | 0.71-0.80 | 0.00-0.00 | 0.01-0.10 |