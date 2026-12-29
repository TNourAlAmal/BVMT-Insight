# Comprendre les résultats de BVMT-Insight

Ce document explique, sans jargon inutile, ce que mesurent nos chiffres et comment les lire. Toutes les valeurs viennent d'exécutions réelles ; les journaux bruts sont dans `docs/journaux/`.

## 1. Les métriques de retrieval

On pose 46 questions dont on connaît la page qui contient la réponse (jeu `data/benchmark_golden.json`). Pour chaque question, le moteur renvoie 5 extraits classés.

| Métrique | Question posée | Exemple |
| :--- | :--- | :--- |
| **Hit@1** | Le **premier** extrait vient-il de la bonne page ? | 0,76 = bonne page en tête pour 35 questions sur 46 |
| **Hit@5** | La bonne page est-elle **dans les 5** extraits ? | 0,89 = 41 questions sur 46 |
| **MRR@5** | À quel **rang** apparaît la bonne page, en moyenne ? Rang 1 vaut 1, rang 2 vaut 0,5, rang 3 vaut 0,33… ; absente du Top-5 vaut 0 | 0,81 = en général au rang 1, parfois au rang 2 |

Pourquoi au niveau de la **page** ? Parce que la réponse affichée cite une page : si la page est juste, l'utilisateur retrouve l'information.

## 2. Nos résultats en une phrase par mode

| Mode | Hit@1 | Hit@5 | MRR@5 | Lecture |
| :--- | :-: | :-: | :-: | :--- |
| Dense seul (bge-m3) | 0,65 | 0,93 | 0,77 | Comprend le sens, mais classe mal les termes exacts (sigles, montants) |
| BM25 seul | 0,74 | 0,89 | 0,79 | Excellent sur les mots exacts, aveugle aux synonymes |
| **Hybride RRF** | **0,76** | 0,89 | **0,81** | Le meilleur des deux : notre base |
| Hybride + reranker (base) | 0,70 | 0,89 | 0,76 | Améliore 5 questions, en dégrade 8 : gain net négatif sur ce jeu |

Le résultat le plus important est aussi le moins attendu : **le reranker n'améliore pas le classement sur ce corpus**. On le rapporte tel quel ; les hypothèses et la suite sont dans la [fiche d'évaluation](fiche_evaluation_ia.md), section 5.

## 3. La fusion RRF expliquée

Dense et BM25 donnent des scores incomparables (un cosinus vers 0,7 et un score BM25 vers 30). RRF ne regarde que les **rangs** :

score RRF = Σ 1 / (60 + rang)

Un extrait 1er en BM25 et 2e en dense obtient 1/61 + 1/62 ≈ 0,0325. Il passe devant un extrait 1er dans une seule liste (1/61 ≈ 0,0164). La constante k = 60 évite qu'une seule liste écrase l'autre.

## 4. Le reranker (Cross-Encoder)

Le moteur hybride compare des vecteurs calculés séparément pour la question et pour le texte. Le Cross-Encoder lit **la question et l'extrait ensemble** et produit une probabilité de pertinence entre 0 et 1. Il est plus fin, mais beaucoup plus coûteux : 20 passages complets du modèle par question.

Exemple réel (question piège HEXAGONE, `08a_poc_hexagone_g14.txt`) : la bonne page reçoit 0,9998 et la suivante 0,0869. Le modèle tranche nettement quand le texte contient les termes de la question. Sur les tableaux découpés en morceaux de 128 mots, il juge moins bien (fiche, section 5.2).

## 5. Le chunking

Un chunk est un morceau de document indexé. Nous avons comparé 64 et 128 mots (`docs/benchmark_chunking.md`) : 128 mots donne le meilleur Hit@5 (0,93 contre 0,89) avec 43 % de chunks en moins. Le LLM reçoit le **parent** de 512 mots, qui donne plus de contexte.

## 6. Les latences

| Mesure | Ce que c'est | Valeur mesurée |
| :--- | :--- | :--- |
| TTFB | Délai avant le premier octet de la réponse SSE | 32 ms (médiane, 07/12/2026) |
| TTFT | Délai avant le premier mot de la réponse | 62 s (médiane, reranker large, CPU) |
| Reranker seul, 20 paires | Coût du Cross-Encoder | large : 53 à 60 s ; base : 8,2 à 8,9 s une fois chauffé |
| RRF | Fusion des deux listes | environ 1 ms |

À retenir : l'API répond **immédiatement** (TTFB), mais le premier mot arrive tard, parce que le reranker tourne sur CPU. C'est la priorité d'optimisation : GPU, modèle quantifié ou moins de candidats.

## 7. Ce qui n'est pas encore mesuré, et pourquoi

| Élément | Statut |
| :--- | :--- |
| Ragas (Faithfulness, Answer Relevance) | Script prêt (`scripts/evaluate_ragas.py`, LLM local Ollama possible) ; résultat dans `docs/journaux/` s'il a été exécuté |
| Validation humaine du jeu de référence | 0/46 : au moins 15 triplets à relire par l'équipe |
| Reranker multilingue bge-reranker-v2-m3 | Prévu au cadrage, non mesuré |

## 8. Comment refaire les mesures

```bash
docker compose up -d
python scripts/benchmark_chunking.py --collections bvmt_c128_raw bvmt_c64 bvmt_c128 --docs BIAT_2024
python scripts/evaluate_golden.py --collection bvmt_c128 --docs BIAT_2024 --write-fiche --dump eval.json
python rag_hybrid_poc.py --collection bvmt_c128 "loyer HEXAGONE"
python scripts/bench_stream.py            # API lancée
```
Les mesures de latence dépendent fortement de la machine et de sa charge : fermez les autres applications gourmandes en mémoire avant de mesurer.
