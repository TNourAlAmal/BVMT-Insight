# Benchmark du chunking

**Objectif :** choisir la taille des chunks (enfants) indexés dans Qdrant, en mesurant la recherche **dense seule** (sans BM25 ni reranker). Ce mode isole l'effet du découpage.

**Corpus :** extrait du rapport annuel BIAT 2024 (pages 136 à 200, dossier `data/raw_biat_136_200_test`, non versionné).
**Embeddings :** BAAI/bge-m3 (dimension 1024).
**Questions :** les 46 questions du jeu de référence `data/benchmark_golden.json` (aucune validée humainement à ce jour).
**Métrique au niveau page :** une réponse est juste si le chunk vient d'une page attendue (`expected_pages`).

Toutes les valeurs ci-dessous viennent d'exécutions réelles du 03/12/2026 (ingestion) et du 26/12/2026 (benchmark). Les journaux bruts sont dans `docs/journaux/`.

## Configurations comparées

| Collection | Enfant (mots) | Chevauchement | Parent (mots) | Limite 512 tokens | Chunks | Durée d'ingestion (CPU) | Journal |
| :--- | ---: | ---: | ---: | :-: | ---: | ---: | :--- |
| `bvmt_c128_raw` | 128 | 16 | 512 | non | 356 | 15 min 21 s | `01_ingest_bvmt_c128_raw.txt` |
| `bvmt_c128` | 128 | 16 | 512 | oui | 356 | 13 min 32 s | `02_ingest_bvmt_c128.txt` |
| `bvmt_c64` | 64 | 8 | 256 | oui | 622 | 20 min 52 s | `03_ingest_bvmt_c64.txt` |

Sur ce corpus, aucun chunk de 128 mots ne dépasse 512 tokens (0/356 au-dessus de la limite), si bien que `bvmt_c128_raw` et `bvmt_c128` contiennent les mêmes chunks. La limite reste une protection pour d'autres documents, notamment en arabe, où un mot compte plus de tokens.

Un premier essai d'ingestion avec des lots de 64 a échoué par manque de mémoire (`02a_ingest_bvmt_c128_echec_memoire.txt`). Les lots de 16 passent sur 8 Go de RAM.

## Résultats (recherche dense seule, Top-5)

Commande : `python scripts/benchmark_chunking.py --collections bvmt_c128_raw bvmt_c64 bvmt_c128 --docs BIAT_2024`. Durée : 4 min 28 s. Journal : `05_benchmark_chunking.txt`.

| Collection | Hit@1 | Hit@5 | MRR@5 |
| :--- | :-: | :-: | :-: |
| `bvmt_c128_raw` | 0.65 | 0.93 | 0.77 |
| `bvmt_c64` | 0.67 | 0.89 | 0.76 |
| `bvmt_c128` | 0.65 | 0.93 | 0.77 |

## Décision

**Chunks de 128 mots avec limite de tokens (`bvmt_c128`)**, retenus pour le moteur hybride :
- même Hit@1 à 2 points près (0,65 contre 0,67, soit une question sur 46), mais un meilleur Hit@5 (0,93 contre 0,89) : le Top-5 est ce que voient le reranker puis le LLM ;
- 43 % de chunks en moins (356 contre 622) : moins de vecteurs, ingestion plus rapide, index BM25 plus petit ;
- un chunk de 128 mots garde plus de contexte autour d'un chiffre (intitulé de ligne et colonne d'un tableau).

Limites : un seul document, 46 questions encore non validées humainement. Avec 46 questions, l'écart d'une question vaut environ 0,02 : les différences de Hit@1 ne sont pas significatives. Le jeu doit être validé, au moins 15 triplets, avant de figer la décision (voir `docs/revue_golden.md`).

L'évaluation du pipeline complet (dense + BM25 + RRF + reranker) est dans [`fiche_evaluation_ia.md`](fiche_evaluation_ia.md).
