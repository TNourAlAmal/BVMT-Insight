# Fiche d'Évaluation MLOps & Benchmark RAG

## 1. Identité de l'évaluation

- **Projet :** BVMT-Insight
- **Équipe :** Wissal Ait Brahim (retrieval), Nour Al Amal Torkhani (MLOps/backend), Tayssir Amira (frontend)
- **Bi-Encoder :** `BAAI/bge-m3`
- **Cross-Encoder :** `BAAI/bge-reranker-base`
- **LLM juge (Ragas) :** non configuré, métriques Ragas non mesurées

## 2. Impact du reranker sur une question piège

**Question :** « Quel est le montant facturé par la SOPIAT en 2024 pour la mise à disposition d'un technicien supérieur dans le projet de réaménagement des agences selon le nouveau concept ? » (page attendue : [1])

| Rang | Chunk (dense seul) | Score cosine | Chunk (après reranker) | Score cross-enc. |
| :-: | :--- | :-: | :--- | :-: |
| 1 | BIAT_2024 p.13 | 0.718 | ✅ BIAT_2024 p.1 | 1.000 |
| 2 | BIAT_2024 p.2 | 0.707 | BIAT_2024 p.2 | 0.999 |
| 3 | ✅ BIAT_2024 p.1 | 0.704 | BIAT_2024 p.13 | 0.999 |
| 4 | BIAT_2024 p.15 | 0.703 | BIAT_2024 p.15 | 0.998 |
| 5 | BIAT_2024 p.15 | 0.682 | BIAT_2024 p.15 | 0.998 |

## 3. Métriques de retrieval (46 questions, 0 validées humainement)

| Mode | Hit@1 | Hit@5 | MRR@5 |
| :--- | :-: | :-: | :-: |
| Dense seul | 0.65 | 0.93 | 0.77 |
| BM25 seul | 0.74 | 0.89 | 0.79 |
| Hybride RRF | 0.76 | 0.89 | 0.81 |
| Hybride + reranker | 0.70 | 0.89 | 0.76 |

Ragas (Faithfulness, Answer Relevance, Context Recall) : **non mesuré**, nécessite un LLM générateur et un LLM juge.

## 4. Budget de latence (hors LLM)

| Étape | Moyenne (ms) | P95 (ms) | Seuil SLA (ms) | Statut |
| :--- | :-: | :-: | :-: | :-: |
| 1. Encodage de la requête (Bi-Encoder) | 4304.5 | 12762.0 | < 30 | Hors SLA |
| 2. Recherche dense Qdrant (HNSW Top-20) | 549.7 | 1689.5 | < 40 | Hors SLA |
| 3. Recherche sparse BM25 (Top-20) | 62.6 | 334.7 | < 15 | Hors SLA |
| 4. Fusion par rangs RRF | 1.1 | 1.1 | < 5 | Validé |
| 5. Reranking Cross-Encoder (Top-5) | 19151.4 | 39568.0 | < 150 | Hors SLA |

Le TTFT du LLM n'est pas mesuré (aucun LLM branché).

## 5. Analyse des échecs et décisions

> **Brouillon proposé, à relire et valider par l'équipe.** Il s'appuie uniquement sur les tableaux ci-dessus et sur `docs/journaux/06_evaluate_golden_c128.txt` (exécution du 26/12/2026, 19 min 13 s).

### 5.1 Ce que disent les chiffres
- **La fusion hybride est le meilleur mode mesuré** : Hit@1 0,76 et MRR@5 0,81, contre 0,65 / 0,77 en dense seul et 0,74 / 0,79 en BM25 seul. BM25 apporte les termes exacts (sigles, noms propres, montants) que le dense rate.
- **Le reranker bge-reranker-base dégrade le Hit@1** : 0,70 contre 0,76 pour la fusion RRF. Sur les 46 questions, il remonte la bonne page en tête 5 fois (g01, g03, g17, g24, g42) et l'en fait sortir 8 fois (g06, g07, g19, g26, g27, g28, g41, g43). Sur les 19 questions pièges : Hit@1 de 16 en dense, 18 en RRF, 15 après reranking.
- **Hit@5 identique (0,89)** pour BM25, RRF et reranker, mais pas sur les mêmes questions : par rapport à RRF, le reranker fait entrer la bonne page dans le Top-5 pour g22 (rang 10 → 5) et g23 (rang 6 → 5), et la fait sortir pour g27 et g39. Le bilan est nul.
- **Cas où le reranker aide nettement** : g14 (HEXAGONE), la bonne page obtient un score de 0,9998 et la suivante 0,0869 (`08a_poc_hexagone_g14.txt`) ; g01 (SOPIAT), la bonne page passe du rang 3 en dense au rang 1.

### 5.2 Hypothèses à vérifier
1. Le reranker note le **chunk enfant de 128 mots** (`content`). Il ne voit donc ni le contexte autour de l'extrait, ni le titre du tableau : il peut mal le juger. Piste : noter `parent_content` (512 mots) ou préfixer l'en-tête du tableau.
2. Une régression renvoie la **page voisine** (g26 : p.30 au lieu de p.29) ; les autres renvoient des pages éloignées (g19 : p.18 au lieu de p.26, g41 : p.45 au lieu de p.5). Une évaluation au niveau du document ou d'une plage de pages serait plus tolérante.
3. bge-reranker-base est surtout entraîné sur l'anglais et le chinois. bge-reranker-v2-m3 (multilingue), prévu au cadrage, n'a pas encore été mesuré.
4. Le jeu de référence n'est **pas encore validé humainement (0/46)** : un écart d'une question vaut 0,02.

### 5.3 Décisions proposées
- Garder **dense + BM25 + RRF** comme base. Le reranker reste dans le pipeline imposé, mais son effet doit être reporté honnêtement : il n'améliore pas le Hit@1 sur ce jeu.
- Mesurer le reranking sur `parent_content`, puis bge-reranker-v2-m3, avec la même commande (`evaluate_golden.py --dump`).
- Faire valider au moins 15 triplets (`docs/revue_golden.md`) avant de figer ces décisions.

### 5.4 Latence : contexte de mesure
Les latences du tableau 4 ont été mesurées sur un portable de 8 Go de RAM, sur CPU, **pendant qu'un autre programme occupait environ 8,6 Go de mémoire virtuelle** (un autre projet et un modèle Ollama chargé). Le poste swappait, ce qui gonfle l'encodage et le reranking. Mesure isolée du reranker sur 20 paires, même jour : bge-reranker-base 8,2 à 8,9 s une fois chauffé (16,2 s au premier appel). Dans tous les cas, l'objectif de 150 ms n'est pas atteignable sur ce matériel. Il faudrait un GPU, un modèle quantifié ou exporté en ONNX, ou moins de candidats (par exemple Top-10 au lieu de Top-20).

