# Architecture du backend (FastAPI + SSE + PostgreSQL async)

## 1. Flux d'une question
```
Client (curl -N, navigateur)
  │ POST /api/v1/chat/stream  {"prompt", "session_id", "filters", "top_k"}
  ▼
RequestIDMiddleware (ASGI pur) ── X-Request-ID + journal de durée
  ▼
Validation Pydantic v2 (QueryRequest) ── échec → 422 {"error": {...}, "request_id"}
  ▼
chat_stream() → EventSourceResponse(event_generator())  ← le code HTTP 200 part ici
  │
  │  ChatService.stream()  (générateur asynchrone)
  │   1. yield status "Recherche..."
  │   2. await AsyncRAGService.search()  ── asyncio.to_thread ──► HybridRAGEngine (sync, CPU)
  │                                         encode → Qdrant dense → BM25 → RRF → Cross-Encoder
  │   3. budget de contexte (estimate_context_tokens) → yield sources
  │   4. yield status "Génération..."
  │   5. async for token in LLM.stream()  (AsyncOpenAI / AsyncAnthropic / Mistral async / Fake)
  │         yield token        ← TTFT mesuré au 1er token (time.perf_counter)
  │   6. persistance (async with session) → chat_messages
  │   7. yield done {latency_ms, total_latency_ms, ttft_ms, message_id, sources}
  │   erreur → yield error (sans stack trace) ; annulation → finally : réponse partielle "cancelled"
  ▼
sse-starlette : "id: n\ndata: {json}\n\n" + ": ping" toutes les 15 s
```
Le `lifespan` (au démarrage) crée le moteur SQLAlchemy et les tables, construit `HybridRAGEngine`, le **préchauffe** (embedder, reranker et index BM25 chargés une fois) et choisit le LLM. Tout est rangé dans `app.state`, et les routes le reçoivent par `Depends`.

## 2. Choix et justification
| Choix | Pourquoi |
| :--- | :--- |
| **async / await partout** | Une requête passe surtout son temps à **attendre** (Qdrant, PostgreSQL, LLM distant). Pendant une attente, l'event loop sert les autres clients : un seul processus tient beaucoup de flux ouverts. |
| **`asyncio.to_thread` pour le moteur** | `HybridRAGEngine` est synchrone et calcule sur le CPU (SentenceTransformer, CrossEncoder, client Qdrant sync). L'appeler directement dans une `async def` gèlerait la boucle et donc **tous** les clients. Dans un thread, la boucle reste libre. Le moteur n'a pas été réécrit (consigne). |
| **Verrou autour du moteur** | Le moteur stocke ses latences dans `self.latencies`, partagé entre appels : deux recherches simultanées les mélangeraient. Les recherches passent donc une par une (le CPU est de toute façon le facteur limitant), mais streams, `/health` et persistance continuent en parallèle. |
| **SSE plutôt que WebSocket** | Le flux va dans un seul sens (serveur → client). SSE, c'est du HTTP simple : `curl -N` suffit, ça passe les proxys, la reconnexion automatique est prévue par la norme (`EventSource` + `Last-Event-ID`). WebSocket serait utile pour du bidirectionnel temps réel, ce qui n'est pas notre besoin. |
| **`sse-starlette`** | Formatage SSE conforme, keep-alive `ping`, détection de déconnexion qui annule le générateur. On fixe `sep="\n"` pour obtenir exactement `data: {...}\n\n`. |
| **asyncpg + SQLAlchemy 2.0 async** | Pilote PostgreSQL natif asynchrone (`psycopg2` bloquerait la boucle). `pool_pre_ping=True` écarte les connexions mortes, `expire_on_commit=False` évite un rechargement après commit. |
| **`Depends`** | Les routes ne créent rien : elles reçoivent le service, la session BDD et la config. Les tests remplacent moteur, LLM et base (SQLite en mémoire) sans toucher au code. |
| **`lifespan`** | Remplace `on_event` (déprécié) : ressources créées une fois au démarrage, libérées à l'arrêt (`engine.dispose()`). Charger les modèles par requête coûterait des dizaines de secondes. |
| **DTOs Pydantic v2** | Contraintes explicites (`min_length`, `pattern`, `ge/le`, `extra="forbid"`) : une requête invalide est rejetée avant tout calcul, et Swagger est complet. Les événements SSE forment une **union discriminée** sur `type`. |
| **Handlers globaux** | Même format JSON pour 404, 422 et 500, avec un `request_id` à citer dans les logs. Le 500 ne renvoie jamais le message de l'exception (chemins, mots de passe). |
| **`FakeLLM`** | Démo et tests sans clé ni coût, réponse déterministe. Le basculement est affiché par `/health` (`fallback_reason`). |

## 3. Mesures (réelles, machine de dev CPU, collection `bvmt_c128`, LLM `fake`)
Mesuré le 2026-12-07 avec bge-m3 + bge-reranker-large sur CPU, `RAG_CANDIDATES=20`. Détail brut : `docs/journaux/bench_stream_seq.json` et `bench_stream_concurrent.json`.

| Mesure | Résultat |
| :--- | :--- |
| Préchauffage au démarrage (lifespan) | 191 475 ms au 1er lancement (téléchargement et cache des modèles à froid), 61 636 ms au relancement |
| `curl -N` unique (commande du prof) | TTFT serveur 57 688 ms, total 58 605 ms, retrieval 57 648 ms dont **rerank 54 472 ms** |
| 5 requêtes séquentielles : TTFB (1er événement `status`) | médiane **32 ms**, max 385 ms |
| 5 requêtes séquentielles : TTFT (1er token) | médiane **62 327 ms**, max 63 822 ms |
| 5 requêtes séquentielles : latence totale | médiane 63 303 ms, max 64 944 ms |
| 5 requêtes séquentielles : retrieval | médiane 62 239 ms, max 63 771 ms (1re requête : rerank 59 146 ms sur 63 s) |
| 10 requêtes simultanées : TTFB | médiane 1 527 ms, max 1 638 ms, les 10 reçoivent `status` tout de suite |
| 10 requêtes simultanées : TTFT | médiane 333 536 ms, max 562 437 ms (≈ 50 s × rang dans la file du verrou) |
| 10 requêtes simultanées : durée totale | 563 463 ms, 10/10 terminées par `done` |
| `/health` pendant la charge (6 appels) | 200 à chaque fois, en 0,05 à 0,31 s, un pic à 2,17 s |

**Cible TTFT < 500 ms : NON atteinte.** Le temps part dans le **reranking** (CrossEncoder bge-reranker-large sur 20 candidats, CPU), soit environ 90 à 95 % du retrieval. Le premier token du LLM `fake` arrive environ 40 ms après les sources : avec un vrai LLM, le TTFT ajouterait son délai réseau (non mesuré, aucune clé). Le TTFB de 32 ms montre que la requête est acceptée et le flux ouvert tout de suite.

**Sous charge, aucune requête n'en bloque d'autres au niveau de la boucle** : les 10 flux s'ouvrent en moins de 1,7 s et `/health` répond pendant le calcul. En revanche, les **recherches passent une par une** (verrou + CPU unique), donc le TTFT grandit linéairement avec la file. Leviers, à mesurer avant de choisir : reranker plus léger, moins de candidats, GPU, plusieurs workers.

## 4. Réponses prêtes pour les questions
**Backpressure ?** Le générateur SSE ne produit l'événement suivant que lorsque le précédent a été envoyé. `sse-starlette` fait `await send(...)`, et uvicorn suspend ce `send` quand le tampon TCP du client est plein (contrôle de flux). Si le client lit lentement, notre `async for token in llm.stream()` attend aussi : on ne lit pas le fournisseur plus vite que le client ne consomme, et la mémoire ne se remplit pas de tokens en attente.

**Annulation côté client ?** Quand le client ferme la connexion, `sse-starlette` reçoit `http.disconnect` et annule la tâche du générateur (`CancelledError` au prochain `await`). On vérifie aussi `request.is_disconnected()` après chaque token. Dans les deux cas : le flux du LLM est fermé (`aclose()`, qui ferme la connexion HTTP au fournisseur et arrête la facturation des tokens), et le `finally` enregistre la réponse partielle avec `status = 'cancelled'`. Cette écriture est protégée par `anyio.CancelScope(shield=True)`, sinon elle serait elle-même annulée (l'annulation anyio reste active tant qu'on est dans la portée annulée), et bornée à 5 s. Testé par une vraie déconnexion ASGI (`tests/test_cancel.py`).

**Reconnexion SSE ?** Chaque événement porte un `id:`. Après une coupure, `EventSource` se reconnecte seul et renvoie l'en-tête `Last-Event-ID` (d'où l'endpoint `GET`, puisque `EventSource` ne fait que du GET). Sans précaution, `EventSource` se reconnecterait aussi après `done` (le serveur ferme le flux) et relancerait une génération. Le `GET` répond donc **204** dès que `Last-Event-ID` est présent : la norme SSE dit au navigateur d'arrêter de se reconnecter, donc pas de second appel LLM ni de ligne en double (testé). Le rejeu depuis l'id reçu n'est pas implémenté. Piste : stocker les événements d'un message (ou la réponse complète dès `done`) et, si `Last-Event-ID` est présent, renvoyer seulement la suite. L'historique `GET /api/v1/sessions/{id}/messages` permet déjà de récupérer une réponse terminée.

**Pourquoi `to_thread` et pas `async` dans le moteur ?** Le temps du moteur est du **calcul CPU** (PyTorch), pas de l'attente : `async` n'accélère pas un calcul. Le thread sert à **ne pas bloquer la boucle**. PyTorch relâche le GIL pendant ses opérations, donc les autres coroutines avancent. Pour paralléliser vraiment le calcul, il faudrait plusieurs workers ou processus, ou un GPU.

**Pourquoi persister à la fin et pas à chaque token ?** Une écriture par token multiplierait les allers-retours BDD sans valeur. On écrit une ligne à la fin, ou dans le `finally` en cas d'erreur ou d'annulation, via une session `async with` qui rend toujours la connexion au pool. Si la BDD tombe, le flux continue (`message_id: null`), il n'est jamais cassé.

**TTFT ?** Délai entre l'arrivée de la requête et le premier token de réponse. Il additionne retrieval (encodage, Qdrant, BM25, reranking) et premier token du LLM. Le `status` « Recherche... » part, lui, en quelques millisecondes : l'utilisateur voit tout de suite que la demande est prise en compte.

## 5. Limites connues
- **TTFT dominé par le reranking sur CPU** (voir § 3). Leviers, à mesurer avant de choisir : moins de candidats (`RAG_CANDIDATES`), reranker plus léger (`bge-reranker-base`), GPU, ou reranking limité aux N meilleurs du RRF.
- **Recherches sérialisées** par le verrou : sous charge, les requêtes attendent leur tour pour le retrieval (mesuré au § 3). Plusieurs workers uvicorn multiplieraient la mémoire des modèles.
- **Annulation pendant le retrieval** : la tâche est annulée, mais le thread du moteur termine son calcul (Python ne peut pas interrompre un thread). Le verrou reste tenu jusqu'à la vraie fin du thread, pour ne pas lancer une 2e recherche en parallèle (testé dans `tests/test_cancel.py`).
- **Pas de rejeu sur `Last-Event-ID`** (204, voir § 4). `/health` ne fait pas d'appel réel au LLM (il affiche le fournisseur configuré). Pas d'authentification ni de limitation de débit.
- **Tables créées par `create_all`** au démarrage : pas de migrations (Alembic non ajouté, à la demande).
- Sur la machine de dev Windows, Smart App Control bloque les extensions compilées de SQLAlchemy et le traceur C de `coverage` : SQLAlchemy est installé en pur Python (`DISABLE_SQLALCHEMY_CEXT=1 pip install --no-binary sqlalchemy sqlalchemy==2.1.10`). La CI Linux n'est pas concernée.
