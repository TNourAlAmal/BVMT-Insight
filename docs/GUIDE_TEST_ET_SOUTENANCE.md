# Guide pas à pas : tester, comprendre et présenter BVMT-Insight

Ce guide suit le projet **dans l'ordre des séances**. Pour chaque partie :
**① le but**, **② les technologies expliquées simplement**, **③ les commandes à lancer**,
**④ le résultat attendu**, **⑤ ce que ça prouve devant le jury**, **⑥ la question probable**.

Les valeurs « attendues » marquées *(mesuré)* ont été obtenues sur la machine de dev
(CPU, Windows) ; les autres sont à noter toi-même pendant la répétition.

---

## 0. Préparer le terminal (à faire une fois par session)

```powershell
cd C:\dev\bvmt-insight
.venv\Scripts\Activate.ps1          # active l'environnement Python isolé
$env:PYTHONIOENCODING = "utf-8"     # accents corrects dans la console
python --version                    # attendu : Python 3.12.x
```

**Technologie : environnement virtuel (venv).** Un dossier `.venv` qui contient *son propre* Python
et *ses propres* bibliothèques (`requirements*.txt`). Le projet ne dépend pas de ce qui est installé
sur la machine et tout le monde a les mêmes versions.

> ⏱ **Durées à connaître avant la démo :** une ingestion complète prend **13 à 17 min** et le
> démarrage de l'API **1 à 3 min** (chargement des modèles). Le jour J, **ne relance pas
> l'ingestion** : les collections existent déjà dans Qdrant. Démarre l'API **avant** de passer.

---

## Séance 1 — Cadrage du projet

**① But.** Répondre à : *pour qui, quel problème, quelles données, quelles cibles chiffrées ?*

**② Concepts.**
- **RAG (Retrieval-Augmented Generation).** On ne demande pas au LLM de « savoir » : on
  **cherche** d'abord les passages pertinents dans nos PDF, puis on les **donne** au LLM qui
  répond *à partir d'eux* en citant document, exercice et page. Le LLM invente moins (hallucination)
  et la réponse est vérifiable.
- **MoSCoW.** Priorisation du backlog : *Must* (obligatoire), *Should* (important), *Could* (bonus),
  *Won't* (exclu, assumé).
- **Conventional Commits / workflow Git.** Messages `feat:`, `fix:`, `docs:`… et une branche par tâche,
  avec revue par pull request.

**③ Quoi montrer** (pas de commande, ce sont des documents) :
| Fichier | Contenu à savoir expliquer |
| :--- | :--- |
| [fiche_cadrage_projet.md](fiche_cadrage_projet.md) | Persona = analyste en société de bourse ; douleur = chercher des chiffres dans des rapports de 100 à 250 pages ; cibles (Recall@10 ≥ 85 %, Faithfulness ≥ 0,85, TTFT < 800 ms) |
| [matrice_moscow_backlog.md](matrice_moscow_backlog.md) | US-01 à US-08 en *Must* ; état réel de chaque US |
| [choix_vector_db.md](choix_vector_db.md) | Pourquoi Qdrant plutôt que Milvus ou pgvector |
| [pitch_script.md](pitch_script.md) | Le pitch de 3 min + réponses Q&R |
| [GIT_WORKFLOW.md](GIT_WORKFLOW.md) | Branches, commits, règles de sécurité (`.env` jamais commité) |

```powershell
git log --oneline -15     # montre l'historique en Conventional Commits
```

**⑤ Ce que ça prouve.** Le projet part d'un besoin réel et de cibles **mesurables**. Le principe
directeur est « **mesurer avant d'optimiser** » ([DEMARCHE.md](DEMARCHE.md)).

**⑥ Question probable.** *« Pourquoi pas juste Ctrl+F ? »* → Les termes comptables varient (synonymes),
le chiffre est loin de son libellé dans les tableaux et les questions croisent plusieurs années.

---

## Séance 2 — Infrastructure et ingestion

### 2.1 Démarrer l'infrastructure

**② Technologies.**
- **Docker / Docker Compose.** Un conteneur = un logiciel livré avec tout ce dont il a besoin.
  `docker-compose.yml` décrit **deux services** : `qdrant` (base vectorielle) et `db` (PostgreSQL 16).
  Une seule commande les démarre, avec des **volumes** (les données survivent à un redémarrage) et des
  **healthchecks** (Docker vérifie que le service répond vraiment).
- **Qdrant.** Base de données spécialisée dans les **vecteurs** : elle retrouve les textes dont le
  vecteur est le plus proche de celui de la question.
- **PostgreSQL.** Base relationnelle classique, ici pour l'**historique des conversations** (séance 4).
- **`.env`.** Fichier des secrets et réglages (mots de passe, modèles), **jamais commité** ;
  seul `.env.example` est versionné.

**③ Commandes.**
```powershell
docker compose up -d
docker compose ps
```
**④ Attendu.** `federateur_qdrant_dev` et `federateur_db_dev` à l'état `Up … (healthy)` *(mesuré)*.
Ouvre le tableau de bord : http://localhost:6333/dashboard

### 2.2 Comprendre l'ingestion (PDF → vecteurs)

**② Technologies, dans l'ordre du pipeline** (code dans `rag/` et `scripts/ingest.py`) :
1. **Parsing** (`rag/parsing.py`) : `pdfplumber` lit le texte **et les tableaux** de chaque page.
   Si une page est scannée (peu de texte), **OCR** avec Tesseract (français/arabe).
2. **Chunking parent-document** (`rag/chunking.py`) : la page est coupée en **parents** de 512 mots,
   eux-mêmes coupés en **enfants** de 128 mots (recouvrement de 16 mots). On cherche sur l'**enfant**
   (petit, donc précis) et on donne le **parent** au LLM (plus de contexte). Un **tableau** devient
   un chunk à lui seul, car le couper séparerait un chiffre de son libellé.
3. **Embeddings** (`rag/embeddings.py`) : le modèle **bge-m3** transforme chaque texte en un vecteur de
   **1024 nombres** qui représente son *sens*. Deux textes de même sens ont des vecteurs proches
   (mesure **Cosine**). Le modèle est multilingue (FR/AR).
4. **Limite de tokens** : un token est une unité de texte du tokenizer du modèle, souvent un morceau
   de mot (ce n'est donc pas forcément un mot ni un caractère ; le français et l'arabe ne se
   découpent pas nécessairement de la même façon). Il faut distinguer trois budgets :
   - **À l'ingestion, pour les embeddings** : le modèle d'embeddings a une longueur maximale
     (`max_seq_length`). Si un chunk la dépasse, sa fin serait ignorée et ne contribuerait pas au
     vecteur. L'ingestion redécoupe donc automatiquement les chunks trop longs, puis affiche un
     diagnostic `X/N chunks dépassent la limite` ; avec cette protection activée, le but est que
     `X` soit nul ou très faible.
   - **Pour le contexte RAG envoyé au LLM** : `MAX_CONTEXT_TOKENS` vaut 6 000 par défaut. Après le
     reranking, le système garde les extraits les mieux classés tant qu'ils tiennent dans ce budget.
     C'est une estimation (environ 1 token pour 4 caractères), pas un comptage exact ; ce budget
     concerne les extraits, pas la longueur de la réponse.
   - **Pour la réponse générée** : `LLM_MAX_TOKENS` vaut 1 024 par défaut et borne la génération
     du LLM. Cette limite est distincte du budget de contexte.

   **À expliquer à l'oral** : « On contrôle la taille à chaque étape concernée pour éviter de
   perdre de l'information ou de dépasser la capacité du modèle : les chunks sont adaptés à la
   limite du modèle d'embeddings, puis les meilleurs extraits sont sélectionnés sous le budget de
   contexte du LLM. La réponse générée a sa propre limite. Ces nombres comptent des tokens, pas
   des mots, et le budget de contexte est une estimation. »
5. **Payload + ID déterministe** (`rag/payload.py`) : chaque vecteur porte ses métadonnées
   (`societe`, `exercice`, `page`, `chunk_type`, `parent_content`, `lang`…). L'ID est un **uuid5**
   calculé à partir du contenu : relancer l'ingestion **met à jour** au lieu de dupliquer (idempotence).
6. **Upsert asynchrone par lots de 64** (`scripts/ingest.py`) : `asyncio.to_thread` exécute le
   parsing et les embeddings (calcul lourd) hors de la boucle principale.
7. **Index HNSW** (`rag/vectorstore.py`) : un graphe qui permet une recherche **approchée** très
   rapide au lieu de comparer la question à tous les vecteurs.

**③ Commande (seulement en répétition, ~13 min) :**
```powershell
python scripts\ingest.py --raw-dir data\raw_biat_136_200_test --collection bvmt_c128 --child-words 128 --overlap 16 --parent-words 512 --recreate
```
**④ Attendu.** `1 document(s) trouvé(s)`, `BIAT_2024.pdf -> N chunks`, un diagnostic
`X/N chunks (Y%) dépassent la limite` avec Y proche de 0 %, puis
`Terminé. Points dans 'bvmt_c128' : 356` *(mesuré : 356 points, 13 min 32 s)*.
Le journal complet est dans [journaux/02_ingest_bvmt_c128.txt](journaux/02_ingest_bvmt_c128.txt).

> 💡 Le jour J, montre plutôt le **journal** et la collection existante (étape suivante).
> Le journal [02a_…_echec_memoire.txt](journaux/02a_ingest_bvmt_c128_echec_memoire.txt) montre un
> échec mémoire rencontré puis corrigé : c'est un bon exemple de problème réel résolu.

### 2.3 Vérifier la collection

```powershell
Invoke-RestMethod http://localhost:6333/collections | ConvertTo-Json -Depth 4
(Invoke-RestMethod http://localhost:6333/collections/bvmt_c128).result | Select-Object points_count, status
```
**④ Attendu** *(mesuré)* : six collections. `bvmt_c128` = 356 points, `bvmt_c64` = 622,
`bvmt_c128_raw` = 356, `bvmt_chunks` = 704 (collection par défaut de l'API), toutes en
**1024 dimensions, Cosine**.

**Une collection**, dans Qdrant, est un espace nommé qui contient des vecteurs et leurs payloads
(texte et métadonnées). On peut la voir comme un index de recherche indépendant : une requête
interroge la collection qu'on lui indique, et non automatiquement toutes les collections. Ici, les
collections ont la même dimension et la même distance, mais certaines ont été ingérées avec des
paramètres de découpage différents pour comparer leur effet :

| Collection | Configuration / rôle |
|---|---|
| `bvmt_c64` | Enfants de 64 mots, recouvrement de 8 mots, parents de 256 mots. Découpage plus fin ; collection de comparaison. |
| `bvmt_c128` | Enfants de 128 mots, recouvrement de 16 mots, parents de 512 mots. Limite de tokens appliquée ; collection utilisée pour la démo et le benchmark. |
| `bvmt_c128_raw` | Même taille nominale que `bvmt_c128`, mais ingestion avec `--no-token-limit` : les chunks trop longs peuvent être tronqués par le modèle d'embeddings. « raw » signifie ici sans cette protection, pas « PDF brut ». |
| `bvmt_chunks` | Collection par défaut configurée pour l'API (`QDRANT_COLLECTION_NAME`) ; elle contient un autre index. Son nom ne précise pas les paramètres d'ingestion. |

Des chunks plus petits produisent généralement davantage de points et des passages plus ciblés ;
des chunks plus grands apportent davantage de contexte par passage. Ce sont des compromis, pas un
classement de qualité : le benchmark sert à comparer les résultats sur les mêmes questions.
`--recreate` supprime puis recrée **la collection nommée dans la commande** ; vérifier ce nom avant
de l'utiliser pour ne pas effacer l'index d'une autre expérience.

`indexed_vectors_count: 0` est **normal** : sous un certain volume, Qdrant fait une recherche exacte
sans construire le graphe HNSW.

### 2.4 Recherche sémantique simple, avec filtres

```powershell
python scripts\search_test.py --collection bvmt_c128 --query "Quel est le résultat net de l'exercice 2024 ?" --top-k 5
python scripts\search_test.py --collection bvmt_c128 --query "capital social" --societe biat --exercice 2024 --lang fr
```
**④ Attendu.** 5 résultats : rang, score, `BIAT_2024.pdf`, page, `biat`, `2024`, type `text` ou `table`.
Avec les filtres, **tous** les résultats respectent société, exercice et langue.

**⑤ Ce que ça prouve.** La chaîne PDF → vecteurs → recherche fonctionne, et les **filtres de
métadonnées** empêchent de mélanger deux sociétés ou deux exercices.

**⑥ Questions probables.**
- *Pourquoi HNSW ?* Recherche approchée en ~O(log n) ; `m=16` liens par nœud, `ef_construct=100`.
- *Mémoire ?* 1024 × 4 octets ≈ 4 Ko par vecteur, donc 500 000 chunks ≈ 2 Go de vecteurs.
- *Relancer l'ingestion crée-t-il des doublons ?* Non, grâce aux IDs uuid5.
- *Pourquoi plusieurs collections ?* Pour conserver plusieurs index et comparer les découpages
  sans mélanger leurs vecteurs ; le benchmark compare notamment `bvmt_c64` et `bvmt_c128`.

---

## Séance 3 — Retrieval hybride, reranking et évaluation

**② Technologies.**
- **Recherche dense** : par vecteurs (le *sens*). Elle trouve des synonymes mais est faible sur
  les **chiffres exacts et les sigles**.
- **BM25 (recherche *sparse* ou lexicale)** : par **mots exacts**, comme un moteur de recherche
  classique. Elle est forte sur « 82.852 », « SOPIAT », « BIAT CAPITAL RISQUE ».
- **RRF (Reciprocal Rank Fusion)** : fusionne les deux classements. Chaque document marque
  `1/(60 + rang)` dans chaque liste et on additionne. Pas besoin de comparer des scores d'échelles
  différentes.
- **Reranker (Cross-Encoder bge-reranker-large)** : il relit **ensemble** la question et chacun des
  20 meilleurs candidats, puis les re-trie. C'est plus précis mais **lent** sur CPU, c'est le goulot
  du projet (voir séance 4).
- **Jeu de référence (golden set)** : `data/benchmark_golden.json` contient **46 questions** avec la
  réponse et la page attendues (extrait BIAT 2024).
- **Métriques** : **Hit@k** = la bonne page est-elle dans les k premiers ? **MRR** = moyenne de
  1/rang de la bonne page (1 si 1re, 0,5 si 2e…). **NDCG** = qualité du classement.

**③ Commandes.**
```powershell
# a) Le jeu de référence est-il cohérent avec le PDF ? (rapide)
python scripts\check_golden.py
# b) Relire une question et son passage (validation humaine)
python scripts\review_golden.py --ids g01 g04
# c) Baseline BM25 seule, sans Qdrant (rapide, hors ligne)
python scripts\evaluate_golden.py --offline --no-ocr --raw-dir data\raw_biat_136_200_test --docs BIAT_2024
# d) PoC hybride complet sur UNE question (dense + BM25 + RRF + reranker), lent : ~1 min
python rag_hybrid_poc.py "Quel est le résultat net de l'exercice 2024 ?" --collection bvmt_c128 --societe biat --exercice 2024
# e) Avant/après reranking sur 3 questions du golden set
python scripts\demo_rerank.py --collection bvmt_c128 --limit 3
# f) Benchmark de chunking : 64 mots vs 128 mots (recherche dense)
python scripts\benchmark_chunking.py --collections bvmt_c64 bvmt_c128 --docs BIAT_2024
# g) Évaluation complète des 4 modes (dense, sparse, RRF, reranker) : long, à lancer en répétition
python scripts\evaluate_golden.py --collection bvmt_c128 --docs BIAT_2024 --dump docs\journaux\eval_c128.json
```
**④ Attendu.**
- a) `46 triplets, 0 validés humainement, 0 échec(s), 0 ignoré(s)` *(mesuré)*.
- b) La question, la réponse attendue et le passage avec l'extrait encadré par `>>> … <<<`.
- c) Un tableau avec la ligne `BM25 seul` (Hit@1, Hit@5, MRR) : **note les valeurs**.
- d) La liste des passages finaux avec leurs scores.
- e) Pour chaque question, le rang de la bonne page **avant** et **après** reranker.
- f) Un tableau `Collection | Hit@1 | Hit@5 | MRR` pour `bvmt_c64` et `bvmt_c128`.
- g) Un tableau par mode, avec latence moyenne et P95, et le détail par question dans le JSON.

**⑤ Ce que ça prouve.** Chaque choix (taille de chunk, hybride, reranker) est **justifié par une
mesure** sur un jeu annoté, pas « au feeling ».

**⑥ Questions probables.**
- *Pourquoi l'hybride ?* Le dense comprend le sens, BM25 attrape les chiffres et les noms exacts.
  Les deux se complètent.
- *Pourquoi le reranker est-il si lent ?* Il fait une passe complète du modèle **pour chaque
  couple** (question, candidat), soit 20 passes sur CPU.
- *Vos résultats sont-ils fiables ?* Le jeu compte 46 questions sur un seul document et **0 n'a été
  validée par un humain** : il faut rester prudent sur les petites différences.

### Évaluation de la génération (Ragas)
```powershell
python scripts\evaluate_ragas.py --collection bvmt_c128 --n 5
```
**④ Attendu aujourd'hui** : `Ragas : non mesuré, aucune clé LLM`
([journaux/09_evaluate_ragas.txt](journaux/09_evaluate_ragas.txt)). Le script est prêt, mais
**Faithfulness n'est pas mesurée**. Dis-le honnêtement si on te pose la question.

---

## Séance 4 — Backend : API FastAPI, streaming SSE, PostgreSQL

**② Technologies.**
- **FastAPI** : framework web Python **asynchrone**. Il génère la doc **Swagger** automatiquement.
- **async / await** : pendant qu'une requête **attend** (Qdrant, PostgreSQL, LLM distant), le
  serveur s'occupe des autres. Un seul processus sert beaucoup de clients.
- **`asyncio.to_thread`** : le moteur RAG fait du **calcul CPU** (modèles PyTorch). Lancé
  directement, il **gèlerait** tout le serveur. Dans un thread, la boucle reste libre.
- **Pydantic v2 (DTOs)** : il valide les requêtes (prompt de 3 à 2000 caractères, `top_k` de 1 à 10,
  champs inconnus refusés). Une requête invalide reçoit un **422** avant tout calcul.
- **SSE (Server-Sent Events)** : le serveur **pousse** la réponse morceau par morceau sur une
  connexion HTTP ouverte (`id: n` / `data: {json}` / ligne vide). C'est plus simple que WebSocket, car
  le flux va dans un seul sens. Ordre des événements : `status` → `sources` → `status` → `token`… → `done`.
- **TTFB / TTFT** : TTFB = temps jusqu'au **1er octet** (le `status`). TTFT = temps jusqu'au
  **1er token** de la réponse.
- **SQLAlchemy 2.0 async + asyncpg** : écriture dans PostgreSQL sans bloquer (tables `chat_sessions`,
  `chat_messages`).
- **lifespan** : au démarrage, on charge **une seule fois** les modèles et on crée les tables.
- **`Depends`** : les routes *reçoivent* leurs services, ce qui permet aux tests de les remplacer par
  des faux.
- **FakeLLM** : sans clé API, l'API répond avec un faux LLM déterministe (démo gratuite).
  `/health` l'indique.
- **Middleware X-Request-ID** : chaque requête reçoit un identifiant, renvoyé dans les erreurs et
  les logs.

**③ Lancer l'API** (terminal n°1, laisser tourner) :
```powershell
docker compose up -d
uvicorn app.main:app --port 8000
```
Attends la ligne `Application startup complete` *(mesuré : 61 s au relancement, 191 s au premier
lancement)*. Ouvre **Swagger** : http://localhost:8000/docs

**③ Tester** (terminal n°2, ou fichier [api_tests.http](../api_tests.http) avec l'extension VS Code
« REST Client », en cliquant sur *Send Request* au-dessus de chaque bloc) :
```powershell
# 1. Santé
curl.exe http://localhost:8000/health
# 2. Streaming SSE (commande du prof) : -N = afficher sans attendre la fin
curl.exe -N -X POST "http://localhost:8000/api/v1/chat/stream" -H "Content-Type: application/json" -d '{\"prompt\": \"Quelle est la rentabilité opérationnelle ?\", \"session_id\": \"test-123\"}'
# 3. Avec filtres de métadonnées
curl.exe -N -X POST "http://localhost:8000/api/v1/chat/stream" -H "Content-Type: application/json" -d '{\"prompt\": \"Quel est le résultat net de l''exercice 2024 ?\", \"session_id\": \"demo-biat\", \"filters\": {\"societe\": \"biat\", \"exercice\": 2024}, \"top_k\": 5}'
# 4. Erreur 422 : prompt vide
curl.exe -i -X POST "http://localhost:8000/api/v1/chat/stream" -H "Content-Type: application/json" -d '{\"prompt\": \"\", \"session_id\": \"test-123\"}'
# 5. Persistance : historique de la session
curl.exe http://localhost:8000/api/v1/sessions/test-123/messages
# 6. Erreur 404 au même format
curl.exe -i http://localhost:8000/api/v1/sessions/session-inconnue/messages
```
**④ Attendu.**
1. JSON avec l'état de l'API, de Qdrant, de PostgreSQL, des modèles et `llm_provider: fake`
   (+ `fallback_reason` si aucune clé). Code 200.
2. `status` « Recherche... » **tout de suite** (TTFB médian 32 ms, *mesuré*), puis des `: ping`,
   puis `sources` (citations avec page, scores, `latencies_ms`), puis les `token`, puis `done`
   avec `ttft_ms`, `total_latency_ms`, `message_id`.
   ⏱ Compte **~1 min** avant les sources *(mesuré : TTFT 57,7 s, dont reranking 54,5 s)*.
3. Les `sources` sont toutes `biat` / `2024`.
4. `HTTP/1.1 422` et `{"error": {"code": "validation_error", ...}, "request_id": "..."}`, plus
   l'en-tête `X-Request-ID`.
5. Liste des messages enregistrés (prompt, réponse, chunks cités, latences, `status`).
6. `404` avec `{"error": {"code": "not_found", ...}}`.

**Vérifier directement en base (preuve de persistance) :**
```powershell
docker exec -it federateur_db_dev psql -U appuser -d federateur_dev -c "SELECT session_id, status, latency_ms, ttft_ms FROM chat_messages ORDER BY created_at DESC LIMIT 5;"
```
Attendu : une ligne par question posée, `status = completed` (ou `cancelled` si tu as coupé le flux
avec Ctrl+C : essaie-le, c'est la démonstration de l'annulation).

**Mesurer les performances (API lancée, long) :**
```powershell
python scripts\bench_stream.py --n 5
python scripts\bench_stream.py --concurrent 10
```
Résultats déjà mesurés : [journaux/bench_stream_seq.json](journaux/bench_stream_seq.json) et
[bench_stream_concurrent.json](journaux/bench_stream_concurrent.json), résumés dans
[ARCHITECTURE_BACKEND.md § 3](ARCHITECTURE_BACKEND.md).

**⑤ Ce que ça prouve.** L'API répond en streaming avec citations, valide les entrées, renvoie des
erreurs propres, enregistre l'historique et **reste disponible sous charge** (10 flux ouverts en
moins de 1,7 s, `/health` répond pendant le calcul).

**⑥ Questions probables** (réponses détaillées dans [ARCHITECTURE_BACKEND.md § 4](ARCHITECTURE_BACKEND.md)) :
- *Pourquoi SSE et pas WebSocket ?* Le flux va dans un seul sens. SSE, c'est du HTTP simple qui gère
  la reconnexion nativement.
- *Le client ferme la connexion ?* Le générateur est annulé, le flux LLM fermé (plus de tokens
  facturés) et la réponse partielle enregistrée avec `status='cancelled'` (testé).
- *Backpressure ?* Le token suivant n'est produit que lorsque le précédent a été envoyé.
- *TTFT < 800 ms atteint ?* **Non** : ~58 s, à cause du reranker sur CPU. Leviers : moins de
  candidats, reranker plus léger, GPU. Le TTFB de 32 ms montre que l'utilisateur voit tout de suite
  que sa demande est prise en compte.

---

## Séance 5 — Qualité : tests, lint, CI

**② Technologies.**
- **Pytest** : tests automatiques. Les modèles, Qdrant et le LLM sont **simulés** (`tests/fakes.py`)
  et la base est un SQLite en mémoire. Les tests tournent donc en quelques secondes, sans Docker ni clé.
- **Coverage** : pourcentage du code exécuté par les tests.
- **Ruff** : *linter* qui vérifie le style et les erreurs courantes.
- **`check_async.py`** : vérifie qu'aucun appel bloquant (`time.sleep`, `requests`…) ne se trouve
  dans une fonction `async`.
- **GitHub Actions** (`.github/workflows/ci.yml`) : à chaque push et pull request, il relance Ruff,
  check_async et Pytest avec un seuil de couverture de **80 %**.

**③ Commandes.**
```powershell
python -m ruff check .
python scripts\check_async.py
python -m pytest -q --cov=app
.\scripts\run_checks.ps1          # ruff + pytest + golden en parallèle
```
**④ Attendu** *(mesuré le 2026-12-07)* :
- `All checks passed!`
- `25 fichiers analysés, 0 appel(s) bloquant(s) en async.`
- `128 passed` en ~8 s, **couverture totale 96 %** sur `app/`.
- `run_checks.ps1` : trois blocs `ruff : OK`, `pytest : OK`, `golden : OK`.

**Tests à citer** (un par sujet) :
| Fichier | Ce qu'il vérifie |
| :--- | :--- |
| `tests/test_chat_stream.py` | Ordre des événements SSE, format `id:/data:` |
| `tests/test_cancel.py` | Vraie déconnexion client, puis réponse partielle enregistrée |
| `tests/test_persistence.py` | Écriture en base, BDD en panne = flux non cassé |
| `tests/test_exceptions.py` | Format d'erreur uniforme 404/422/500, sans fuite d'information |
| `tests/test_schemas.py` | Validation Pydantic (prompt, session_id, top_k) |
| `tests/test_chunking.py`, `test_retrieval.py`, `test_reranker.py` | Briques du moteur RAG |

---

## Récapitulatif : livrables et état réel

| Livrable | État | Preuve |
| :--- | :--- | :--- |
| Cadrage, MoSCoW, pitch, workflow Git | ✅ Livré | `docs/` |
| Docker Compose Qdrant + PostgreSQL | ✅ Livré | `docker compose ps` |
| Ingestion PDF (texte, tableaux, OCR) → Qdrant | ✅ Livré | collections, journaux |
| Retrieval hybride dense + BM25 + RRF + reranker | ✅ Livré | `rag_hybrid_poc.py`, `evaluate_golden.py` |
| Jeu de référence | ⚠️ 46 questions (cible 60), 0 validée par un humain | `check_golden.py`, `revue_golden.md` |
| API FastAPI + SSE + PostgreSQL | ✅ Livré | `curl -N`, Swagger, historique |
| Tests + CI | ✅ 128 tests, 96 % de couverture | `pytest --cov` |
| Ragas (Faithfulness) | ❌ Non mesuré (pas de clé LLM) | `journaux/09_evaluate_ragas.txt` |
| TTFT < 800 ms | ❌ Non atteint (~58 s, reranker CPU) | `bench_stream_*.json` |
| Interface React (US-06) | ❌ Non livrée | `frontend/` vide |
| Dockerfile multi-stage (US-08) | ❌ Absent | — |

### Points à corriger ou à savoir expliquer avant la soutenance
1. **Modèles incohérents entre les docs** : le `.env` utilise **bge-m3 + bge-reranker-large**, mais
   `.env.example` et `COMPOSANTS_ET_CODE.md` citent encore MiniLM / bge-reranker-base, et la fiche de
   cadrage cite bge-reranker-v2-m3.
2. **Cible TTFT** : 800 ms dans la fiche de cadrage, 500 ms dans `ARCHITECTURE_BACKEND.md`. Choisis-en une.
3. **`docs/benchmark_chunking.md`** affiche 1,0 partout sur 15 questions : résultat suspect (questions
   trop faciles ou collection différente). Relance la commande f) ou g) et remplace-le.
4. Beaucoup de fichiers sont **non commités** (`git status`) : l'API et ses tests ne sont pas encore
   sur GitHub, donc la CI ne les a jamais exécutés.

---

## Ordre conseillé pour la démo (≈ 10 min)
1. *(avant de passer)* `docker compose up -d`, puis `uvicorn app.main:app --port 8000` et attendre
   `startup complete`.
2. Problème et persona en 30 s (fiche de cadrage).
3. Dashboard Qdrant : montrer une collection et un point avec son payload.
4. `search_test.py` avec filtres (séance 2).
5. `curl.exe -N …` (séance 4). **Pendant la minute de reranking**, expliquer le pipeline
   hybride et le TTFT.
6. Swagger, l'erreur 422 et l'historique de session.
7. `pytest -q --cov=app` (8 s) : qualité.
8. Conclure honnêtement sur les limites (TTFT, Ragas, frontend) et les leviers mesurables.
