# BVMT-Insight

Moteur RAG hybride pour interroger les publications financières des sociétés cotées à la Bourse de Tunis, avec réponses en streaming et citations (document, exercice, page).

> Projet fédérateur AI-BD_BI (M2) — moteur RAG hybride pour les publications financières.

## Équipe & rôles
| Membre | Rôle | Périmètre dans le dépôt |
| :--- | :--- | :--- |
| Wissal Ait Brahim | Retrieval | `rag/` (parsing, chunking, embeddings, retrieval, reranker), `rag_hybrid_poc.py`, `scripts/search_test.py`, `scripts/benchmark_chunking.py`, `scripts/evaluate_golden.py`, `scripts/demo_rerank.py`, `data/benchmark_golden.json` |
| Nour Al Amal Torkhani | MLOps / Backend | `docker-compose.yml`, `.github/`, `app/` (services, future API FastAPI), `scripts/ingest.py`, `rag/vectorstore.py`, `scripts/run_checks.ps1` |
| Tayssir Amira | Frontend | `frontend/` |

## Démarrage rapide
```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                   # puis adapter (jamais commité)
docker compose up -d                                   # Qdrant :6333 + PostgreSQL :5432
# Déposer les PDF dans data/raw/<categorie>/<societe>_<annee>.pdf
python scripts/ingest.py
python scripts/search_test.py --query "Quelle est la rentabilité opérationnelle en 2023 ?"
```
Dashboard Qdrant : http://localhost:6333/dashboard

## Structure
```
rag/          briques réutilisables : parsing (FR/AR + OCR), chunking, payload, embeddings,
              vectorstore, retrieval (BM25, filtres, RRF), reranker
app/services/ rag_engine.py : moteur hybride dense + BM25 -> RRF -> reranker (API FastAPI à venir dans app/)
scripts/      ingest.py, search_test.py, benchmark_chunking.py, evaluate_golden.py, demo_rerank.py,
              check_golden.py, review_golden.py, run_checks.ps1
tests/        tests unitaires (modèles et Qdrant simulés)
data/         raw/ corpus (non versionné) · benchmark_golden.json jeu de référence (46 questions)
frontend/     interface utilisateur (à construire)
docs/         démarche, composants, benchmarks, fiche d'évaluation, compréhension des résultats
```

## Documentation
- [`docs/DEMARCHE.md`](docs/DEMARCHE.md) : la démarche du projet
- [`docs/COMPOSANTS_ET_CODE.md`](docs/COMPOSANTS_ET_CODE.md) : explication des composants et du code
- [`docs/GIT_WORKFLOW.md`](docs/GIT_WORKFLOW.md) : branches, commits, revues, premier push
- [`docs/fiche_cadrage_projet.md`](docs/fiche_cadrage_projet.md) · [`docs/matrice_moscow_backlog.md`](docs/matrice_moscow_backlog.md) · [`docs/choix_vector_db.md`](docs/choix_vector_db.md) · [`docs/benchmark_chunking.md`](docs/benchmark_chunking.md)
