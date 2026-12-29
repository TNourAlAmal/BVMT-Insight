"""Façade asynchrone autour de HybridRAGEngine (synchrone, CPU) sans bloquer l'event loop.

Chaque appel du moteur part dans un thread (`asyncio.to_thread`). Un verrou sérialise les
recherches : le moteur garde ses latences dans `self.latencies`, état partagé qui serait mélangé
par deux recherches simultanées. L'event loop reste libre pendant ce temps (streams en cours,
/health, autres requêtes) ; seules les recherches attendent leur tour.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import anyio

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    hits: list[dict[str, Any]]
    candidates: list[dict[str, Any]] = field(default_factory=list)  # fusion RRF, avant rerank
    latencies_ms: dict[str, float] = field(default_factory=dict)
    engine_ms: float = 0.0  # calcul du moteur seul
    wall_ms: float = 0.0  # attente du verrou + thread + calcul, vu par la requête


class AsyncRAGService:
    def __init__(self, engine: Any, candidates: int = 20):
        self.engine = engine
        self.candidates = candidates
        self._lock = asyncio.Lock()
        self.warmed_up = False
        self.warmup_error: str | None = None

    @property
    def collection(self) -> str:
        return str(getattr(self.engine, "collection_name", "?"))

    async def warmup(self) -> None:
        """Charge embedder, index BM25 et reranker UNE fois (appelé dans le lifespan)."""
        started = time.perf_counter()
        try:
            async with self._lock:
                await asyncio.to_thread(self.engine.search_with_trace, "warmup", 1, None, 5)
            self.warmed_up, self.warmup_error = True, None
            logger.info("Moteur RAG prêt en %.0f ms", (time.perf_counter() - started) * 1000)
        except Exception as exc:  # Qdrant éteint, collection absente... : l'API démarre quand même
            self.warmed_up, self.warmup_error = False, type(exc).__name__
            logger.warning("Préchauffage du moteur RAG impossible : %s", exc)

    async def search(
        self, query: str, filters: dict[str, Any] | None = None, top_k: int = 5
    ) -> RetrievalResult:
        started = time.perf_counter()
        async with self._lock:
            job = asyncio.ensure_future(asyncio.to_thread(
                self.engine.search_with_trace, query, top_k, filters or None, self.candidates
            ))
            try:
                trace = await asyncio.shield(job)
            except asyncio.CancelledError:
                # Un thread ne s'interrompt pas : on garde le verrou jusqu'à sa vraie fin, sinon
                # une 2e recherche tournerait en même temps et mélangerait engine.latencies.
                with anyio.CancelScope(shield=True):  # contre l'annulation anyio (Starlette)
                    while not job.done():
                        try:
                            await asyncio.wait({job})
                        except asyncio.CancelledError:  # task.cancel() asyncio répété
                            continue
                if not job.cancelled():
                    job.exception()  # marque l'erreur éventuelle comme lue (pas d'avertissement)
                raise
        return RetrievalResult(
            hits=list(trace["final"]),
            candidates=list(trace.get("fused", [])),
            latencies_ms={k: round(v, 1) for k, v in trace.get("latencies_ms", {}).items()},
            engine_ms=round(float(trace.get("total_ms", 0.0)), 1),
            wall_ms=round((time.perf_counter() - started) * 1000, 1),
        )

    def estimate_tokens(self, hits: list[dict[str, Any]]) -> int:
        return int(self.engine.estimate_context_tokens(hits))

    def select_within_budget(
        self, hits: list[dict[str, Any]], max_tokens: int
    ) -> tuple[list[dict[str, Any]], int]:
        """Garde les meilleurs extraits (ordre du reranker) tant que le budget de tokens tient."""
        kept: list[dict[str, Any]] = []
        for hit in hits:
            if kept and self.estimate_tokens([*kept, hit]) > max_tokens:
                break
            kept.append(hit)
        return kept, self.estimate_tokens(kept)

    async def qdrant_status(self) -> dict[str, Any]:
        """Ping Qdrant + nombre de points de la collection (appel réseau synchrone -> thread)."""
        info = await asyncio.to_thread(self.engine.client.get_collection, self.collection)
        return {"collection": self.collection, "points_count": getattr(info, "points_count", None)}

    def models_status(self) -> dict[str, bool]:
        """Modèles déjà en mémoire (lecture seule des attributs paresseux du moteur)."""
        reranker = getattr(self.engine, "_reranker", None)
        return {
            "embedder": getattr(self.engine, "_embedder", None) is not None,
            "reranker": getattr(reranker, "_model", None) is not None,
            "bm25": getattr(self.engine, "bm25", None) is not None,
        }
