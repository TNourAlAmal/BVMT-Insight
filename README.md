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

## API (FastAPI + SSE)

### Lancer
```bash
docker compose up -d                          # Qdrant :6333 + PostgreSQL :5432
uvicorn app.main:app --reload --port 8000     # ou : uvicorn main:app --reload --port 8000
```
Au démarrage, le `lifespan` crée les tables PostgreSQL et charge une seule fois l'embedder, le reranker et l'index BM25. Avec bge-m3 et un reranker sur CPU, c'est long (mesuré : 191 s au premier lancement). Swagger : http://localhost:8000/docs · requêtes prêtes : [`api_tests.http`](api_tests.http) (copie identique : `requests.http`).

### Endpoints
| Méthode | Chemin | Rôle | Codes |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/chat/stream` | Question → réponse en streaming SSE | 200 (flux), 422, 500 |
| `GET` | `/api/v1/chat/stream?prompt=…&session_id=…` | Même flux, compatible `EventSource` (filtres : `societe`, `exercice`, `category`, `lang`) ; 204 si `Last-Event-ID` (reconnexion) | 200, 204, 422 |
| `GET` | `/api/v1/sessions/{session_id}/messages` | Historique enregistré d'une session | 200, 404, 422 |
| `GET` | `/health` | API, Qdrant, PostgreSQL, modèles chargés, fournisseur LLM | 200, 503 |

Corps de `POST /api/v1/chat/stream` :
```json
{"prompt": "Quel est le résultat net de l'exercice 2024 ?", "session_id": "test-123",
 "filters": {"societe": "biat", "exercice": 2024, "lang": "fr"}, "top_k": 5}
```
`prompt` : 3 à 2000 caractères. `session_id` : UUID ou `[A-Za-z0-9_-]{1,64}` (généré si absent). `top_k` : 1 à 10. Les filtres reprennent les clés du payload Qdrant ; `company`, `year` et `doc_type` sont acceptés comme alias.

```bash
# bash
curl -N -X POST "http://localhost:8000/api/v1/chat/stream" -H "Content-Type: application/json" \
  -d '{"prompt": "Quelle est la rentabilité opérationnelle ?", "session_id": "test-123"}'
```
```powershell
# PowerShell : curl.exe (et non l'alias curl), guillemets du JSON échappés par \"
curl.exe -N -X POST "http://localhost:8000/api/v1/chat/stream" -H "Content-Type: application/json" -d '{\"prompt\": \"Quelle est la rentabilité opérationnelle ?\", \"session_id\": \"test-123\"}'
```

### Format des événements SSE
Chaque événement est une ligne `id: n`, une ligne `data: {json}`, puis une ligne vide. Le champ `type` donne la nature de l'événement. L'ordre est toujours `status` → `sources` → `status` → `token`… → `done` (ou `error`, puis fermeture). Pendant une attente longue, le serveur envoie un commentaire `: ping` toutes les 15 s (`SSE_PING_SECONDS`) pour garder la connexion ouverte.

| `type` | Champs |
| :--- | :--- |
| `status` | `stage` (`retrieval` \| `generation`), `message` |
| `sources` | `sources[]` (citations), `retrieval_ms`, `latencies_ms` (encode, dense, sparse, rrf, rerank), `context_tokens` |
| `token` | `content` |
| `done` | `session_id`, `message_id`, `sources[]`, `latency_ms` = `total_latency_ms`, `ttft_ms`, `retrieval_ms`, `llm_provider` |
| `error` | `code`, `message` (sans détail technique) |

Une citation contient `chunk_id`, `doc_id`, `source`, `page`, `societe`, `exercice`, `category`, `lang`, `chunk_type`, `score_rrf`, `score_cross` et `snippet` (300 caractères). Extrait réel (raccourci, LLM en mode `fake`) :
```text
id: 1
data: {"type":"status","stage":"retrieval","message":"Recherche..."}

: ping - 2026-12-07 05:58:15.525197+00:00

id: 2
data: {"type":"sources","sources":[{"chunk_id":"148f89f0-f406-5346-85eb-ff9d55a678b7","doc_id":"BIAT_2024","source":"BIAT_2024.pdf","page":33,"societe":"biat","exercice":2024,"lang":"fr","chunk_type":"text","score_rrf":0.0147,"score_cross":0.8612,"snippet":"marché correspond au cours en bourse moyen pondéré…"}, …],"retrieval_ms":57647.8,"latencies_ms":{"encode":2896.2,"dense":254.5,"sparse":20.2,"rrf":0.3,"rerank":54471.8},"context_tokens":2734}

id: 3
data: {"type":"status","stage":"generation","message":"Génération de la réponse..."}

id: 4
data: {"type":"token","content":"(Réponse"}

id: 57
data: {"type":"done","session_id":"test-123","message_id":"c809c727-7014-491c-ad9a-35455f837e67","sources":[…],"latency_ms":58604.9,"total_latency_ms":58604.9,"ttft_ms":57688.2,"retrieval_ms":57647.8,"llm_provider":"fake"}
```

### Erreurs
Toutes les erreurs ont le même format, et l'en-tête `X-Request-ID` reprend le `request_id` :
```json
{"error": {"code": "validation_error", "message": "Requête invalide.",
           "details": [{"loc": ["body", "prompt"], "msg": "String should have at least 3 characters", "type": "string_too_short"}]},
 "request_id": "3f2c…"}
```
Codes : `validation_error` (422), `not_found` (404), `internal_error` (500, sans aucun détail interne). Une erreur pendant le flux arrive sous forme d'événement `error`, car le code HTTP 200 est déjà parti.

### Variables d'environnement (API)
Elles sont lues depuis `.env` ; les valeurs d'exemple sont dans [`.env.example`](.env.example). Ne jamais commiter le `.env`.
| Variable | Rôle |
| :--- | :--- |
| `DATABASE_URL` | `postgresql+asyncpg://…` (un préfixe `postgresql://` est converti automatiquement) |
| `QDRANT_HOST`, `QDRANT_REST_PORT`, `QDRANT_COLLECTION_NAME` | Qdrant ; `RAG_COLLECTION` remplace la collection pour l'API |
| `EMBEDDING_MODEL_NAME`, `RERANKER_MODEL_NAME` | Modèles du moteur hybride |
| `LLM_PROVIDER` | `ollama` (local, sans clé) \| `openai` \| `anthropic` \| `mistral` \| `fake` ; sans clé, l'API bascule sur `fake` (visible dans `/health`) |
| `LLM_MODEL`, `OLLAMA_BASE_URL`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `MISTRAL_API_KEY` | Modèle et clé du fournisseur (défauts : Ollama `llama3.2:3b`, Anthropic `claude-opus-5-5`) |
| `CORS_ORIGINS` | Origines autorisées (liste JSON), par défaut le frontend `http://localhost:3000` |
| `TRACE_FILE` | Journal JSONL d'une ligne par requête : latences par étape, 20 candidats avant rerank, Top-5 après (vide = désactivé) |
| `RAG_CANDIDATES`, `MAX_CONTEXT_TOKENS`, `WARMUP_ON_STARTUP`, `SSE_PING_SECONDS` | Candidats avant reranking (20), budget de contexte LLM (6000), préchargement des modèles, keep-alive |

### Tests et contrôles
```bash
ruff check . && python scripts/check_async.py && pytest -q --cov=app
python scripts/bench_stream.py                 # TTFB/TTFT/latence réels (API lancée)
python scripts/bench_stream.py --concurrent 10
python scripts/e2e_smoke.py                    # test E2E asynchrone contre la vraie pile
```
La CI GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) lance deux jobs : backend (ruff, contrôle async, pytest avec couverture ≥ 80 %) et frontend (`npm ci`, typecheck, Vitest, build).

## Frontend (React + TypeScript)
```bash
cd frontend
cp .env.local.example .env.local      # VITE_API_BASE_URL=http://localhost:8000
npm install
npm run dev                           # http://localhost:3000 (l'API doit tourner sur :8000)
npm run typecheck && npm test && npm run build
```
| Élément | Fichier | Rôle |
| :--- | :--- | :--- |
| Hook de streaming | `src/hooks/useChatStream.ts` | POST SSE via `@microsoft/fetch-event-source`, `AbortController` (bouton Stop), tokens accumulés dans un `useRef` et affichés par `requestAnimationFrame` |
| Fenêtre de chat | `src/components/ChatWindow.tsx` | Bulles, curseur clignotant, pastilles `[1]` `[2]` cliquables |
| Volet des sources | `src/components/SourceDrawer.tsx` | Document, page, score Cross-Encoder (probabilité 0 à 1), score RRF, extrait exact, copier / fermer |
| Analytique | `src/components/AnalyticsPanel.tsx` | TTFT, latence totale, débit tokens/s, jauge de confiance (vert > 0,85, ambre 0,70 à 0,85, rouge < 0,70), latence par étape |
| Fonctions pures | `src/lib/citations.ts` | Analyse des citations `[n]` et `[document, p. N]`, scores, seuils (tests Vitest) |

### Captures d'écran
Prises le 27/12/2026 avec la vraie recherche (bge-m3, BM25, bge-reranker-base sur CPU) et un **LLM simulé** : le texte de la réponse recopie le premier extrait.

| Recherche en cours | Réponse, sources et latences |
| :-: | :-: |
| ![Étape en cours et bouton Stop](docs/captures/01_streaming.png) | ![Réponse avec citations et télémétrie](docs/captures/02_reponse.png) |
| **Volet de la source citée** | **Réponse interrompue** |
| ![Document, page, scores et texte exact](docs/captures/03_source_drawer.png) | ![Bouton Stop](docs/captures/04_stop.png) |

## Structure
```
rag/          briques réutilisables : parsing (FR/AR + OCR), chunking, payload, embeddings,
              vectorstore, retrieval (BM25, filtres, RRF), reranker
app/          API FastAPI : main.py (lifespan), api/v1 (chat SSE, health, sessions), schemas (DTOs),
              models + db (SQLAlchemy async), services (rag_engine, rag_async, llm, chat_service), core
main.py       ré-exporte app.main:app (uvicorn main:app)
scripts/      ingest.py, search_test.py, benchmark_chunking.py, evaluate_golden.py, demo_rerank.py,
              check_golden.py, review_golden.py, run_checks.ps1, bench_stream.py, check_async.py
tests/        tests unitaires (modèles et Qdrant simulés)
data/         raw/ corpus (non versionné) · benchmark_golden.json jeu de référence (46 questions)
frontend/     React + TypeScript strict (Vite, port 3000) : hook useChatStream, ChatWindow,
              SourceDrawer, AnalyticsPanel
docs/         démarche, composants, benchmarks, fiche d'évaluation, compréhension des résultats
```

## Documentation
- [`docs/DEMARCHE.md`](docs/DEMARCHE.md) : la démarche du projet
- [`docs/COMPOSANTS_ET_CODE.md`](docs/COMPOSANTS_ET_CODE.md) : explication des composants et du code
- [`docs/ARCHITECTURE_BACKEND.md`](docs/ARCHITECTURE_BACKEND.md) : architecture de l'API, choix techniques, mesures, réponses Q&R
- [`docs/GIT_WORKFLOW.md`](docs/GIT_WORKFLOW.md) : branches, commits, revues, premier push
- [`docs/fiche_cadrage_projet.md`](docs/fiche_cadrage_projet.md) · [`docs/matrice_moscow_backlog.md`](docs/matrice_moscow_backlog.md) · [`docs/choix_vector_db.md`](docs/choix_vector_db.md) · [`docs/benchmark_chunking.md`](docs/benchmark_chunking.md)
