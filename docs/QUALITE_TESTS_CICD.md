# Assurance qualité, tests et CI/CD

Ce document décrit comment la qualité de BVMT-Insight est contrôlée : tests unitaires et d'intégration, test de bout en bout asynchrone, analyse statique et pipeline GitHub Actions. Tous les chiffres viennent d'exécutions réelles du 26/12/2026 sur le poste de développement (Windows 11, CPU).

## 1. Pyramide de tests

| Niveau | Outil | Ce qui est réel / simulé | Nombre | Où |
| :--- | :--- | :--- | ---: | :--- |
| Unitaires backend | pytest | fonctions pures (chunking, RRF, BM25, parsing, schémas) | 149 au total | `tests/` |
| Intégration API | pytest + httpx `ASGITransport` | FastAPI réelle, SQLite async en mémoire ; moteur RAG et LLM factices (`tests/fakes.py`) | (inclus) | `tests/test_chat_stream.py`, `test_cancel.py`, `test_persistence.py`… |
| Unitaires frontend | Vitest | fonctions pures (citations, scores, seuils de confiance, latences) | 9 | `frontend/src/lib/citations.test.ts` |
| Typage frontend | `tsc --noEmit` (mode strict, `noUncheckedIndexedAccess`) | tout le frontend | — | `frontend/tsconfig.json` |
| Bout en bout (E2E) asynchrone | `scripts/e2e_smoke.py` (httpx async) | **pile réelle** : Qdrant, PostgreSQL, bge-m3, reranker, LLM | 5 vérifications | à lancer avec l'API démarrée |

Répartition des 149 tests backend par fichier : schémas 24 · parsing 11 · retrieval 10 · services 10 · traces/CORS/Ollama 10 · chunking 9 · Ragas 10 · base de données 8 · flux SSE 8 · choix GPU/CPU 7 · moteur RAG 6 · exceptions 5 · golden 5 · annulation 4 · health 4 · payload 4 · revue golden 4 · embeddings 3 · persistance 3 · ingestion 2 · reranker 2.

### Pourquoi simuler le moteur et le LLM dans pytest ?
- **Déterminisme** : un LLM réel ne donne pas deux fois la même réponse ; un test doit échouer seulement si le code change.
- **Vitesse** : 149 tests en 4 à 16 s selon la charge de la machine, alors qu'une seule question prend 7 à 10 s avec les vrais modèles sur CPU (bge-reranker-base).
- **CI sans GPU ni clé** : la CI installe `requirements-ci.txt` (sans torch), sans Qdrant ni clé API.

Ce qui reste testé en vrai, hors pytest : `scripts/e2e_smoke.py` (pile complète), `scripts/bench_stream.py` (latences) et `scripts/evaluate_golden.py` (qualité du retrieval sur le jeu de référence).

## 2. Ce que couvrent les tests asynchrones

| Comportement | Test |
| :--- | :--- |
| Ordre des événements SSE : `status` → `sources` → `token`… → `done` | `test_chat_stream.py` |
| Annulation client : génération stoppée, message enregistré `cancelled` | `test_cancel.py` |
| Erreur LLM en plein flux : événement `error`, message `failed` en base | `test_chat_stream.py`, `test_persistence.py` |
| Validation (422) au format d'erreur uniforme, `X-Request-ID` propagé | `test_exceptions.py`, `test_schemas.py` |
| CORS : `localhost:3000` autorisé, origine inconnue refusée | `test_tracing_cors_ollama.py` |
| Trace JSONL : latences, 20 candidats avant rerank, Top-5 après ; une trace en échec ne casse pas le flux | `test_tracing_cors_ollama.py` |
| Fournisseur Ollama (flux NDJSON, erreurs) | `test_tracing_cors_ollama.py` |
| Aucun appel bloquant dans une fonction `async` | `scripts/check_async.py` (analyse AST : 26 fichiers, 0 appel bloquant) |

## 3. Couverture

`pytest --cov=app` : **96 %** des lignes de `app/` (858 instructions, 37 non couvertes). Le seuil de la CI est 80 % (`--cov-fail-under=80`) : la CI échoue en dessous.

Les lignes non couvertes sont surtout les branches de démarrage réel (préchargement des modèles, connexion PostgreSQL) et les clients des fournisseurs LLM payants, exercés par le test E2E et non par pytest.

## 4. Pipeline CI/CD (GitHub Actions)

Fichier : [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), déclenché sur `push` et `pull_request` vers `main` et `develop`. Deux jobs en parallèle :

| Job | Étapes | Échoue si |
| :--- | :--- | :--- |
| `backend` | `pip install -r requirements-ci.txt` (cache pip) → `ruff check .` → `check_async.py` → `pytest --cov=app --cov-fail-under=80` → couverture XML en artefact | erreur de style, appel bloquant en async, test rouge, couverture < 80 % |
| `frontend` | `npm ci` (cache npm) → `npm run typecheck` → `npm test` → `npm run build` | erreur de type TypeScript, test Vitest rouge, build cassé |

`concurrency` annule l'exécution précédente si une nouvelle poussée arrive sur la même branche.

Règle d'équipe (voir [`GIT_WORKFLOW.md`](GIT_WORKFLOW.md)) : on fusionne dans `develop` puis `main` par pull request, et seulement si les deux jobs sont verts.

## 5. Test E2E asynchrone contre la vraie pile

```bash
docker compose up -d
uvicorn app.main:app --port 8000          # LLM_PROVIDER=ollama ou fake
python scripts/e2e_smoke.py
```
Le script vérifie : `/health`, l'ordre réel des événements SSE (avec TTFT mesuré côté client), le 422 sur une question vide, l'annulation après 2 tokens, puis la présence en base des messages `completed` et `cancelled`. Code de sortie 0 si tout passe.

**Résultat du 27/12/2026** ([journal](journaux/12_e2e_smoke.txt)) : **5 vérifications sur 5**, premier token après 6,8 s, réponse complète en 7,8 s. Conditions : bge-m3 et bge-reranker-base réels sur CPU, Qdrant et PostgreSQL réels, **LLM simulé** (`LLM_PROVIDER=fake`). Ces durées ne comprennent donc pas la génération par un vrai LLM.

### Test manuel dans le navigateur
Le même jour, l'interface a été essayée avec cette API ([captures](../README.md#captures-décran)). Quatre défauts invisibles pour les tests automatiques ont été trouvés et corrigés : un retour à la ligne restait dans le champ après l'envoi ; l'ombre du volet fermé débordait sur la page ; le volet montrait un extrait coupé à 300 caractères au lieu du texte exact du chunk (champ `content` ajouté à l'API) ; une espace manquait dans le libellé du score.

**Limite connue** : le bouton Stop libère l'interface tout de suite, mais un reranking déjà commencé va à son terme côté serveur, car le calcul tourne dans un thread qu'on ne peut pas interrompre. Lors de l'essai, le statut `cancelled` a été enregistré 17 s après l'envoi de la question.

## 6. Commandes de contrôle local

```bash
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe scripts\check_async.py
.venv\Scripts\python.exe -m pytest -q --cov=app
cd frontend && npm run typecheck && npm test && npm run build
```
