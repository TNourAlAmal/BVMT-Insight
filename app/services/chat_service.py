"""Orchestration d'une question : retrieval async -> sources -> tokens du LLM -> persistance.

`stream()` est un générateur asynchrone d'événements (DTOs). Il n'avance que lorsque le
consommateur (la réponse SSE) demande l'événement suivant : c'est ce qui donne le backpressure.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable

import anyio
from pydantic import BaseModel
from sqlalchemy.exc import IntegrityError

from app.db.session import Database
from app.models.chat import ChatMessage, ChatSession
from app.schemas.chat import (
    CitationDTO,
    DoneEvent,
    ErrorEvent,
    QueryRequest,
    SourcesEvent,
    StatusEvent,
    TokenEvent,
)
from app.services.llm import LLMStreamer, format_contexts
from app.services.rag_async import AsyncRAGService, RetrievalResult
from app.services.tracing import TraceWriter, hit_summary

logger = logging.getLogger(__name__)

PERSIST_TIMEOUT_S = 5.0
USER_ERROR = "Erreur interne pendant le traitement de la question."


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


class ChatService:
    def __init__(self, rag: AsyncRAGService, llm: LLMStreamer, db: Database,
                 max_context_tokens: int = 6000, tracer: TraceWriter | None = None):
        self.rag = rag
        self.llm = llm
        self.db = db
        self.max_context_tokens = max_context_tokens
        self.tracer = tracer

    async def stream(
        self,
        query: QueryRequest,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[BaseModel]:
        started = time.perf_counter()
        session_id = str(query.session_id)
        parts: list[str] = []
        cited: list[str] = []
        ttft_ms: float | None = None
        status = "cancelled"  # valeur conservée si le flux est interrompu avant la fin
        persisted = False
        result: RetrievalResult | None = None
        context_tokens = 0
        try:
            yield StatusEvent(stage="retrieval", message="Recherche...")
            filters = query.filters.to_engine() if query.filters else None
            result = await self.rag.search(query.prompt, filters, query.top_k)
            hits, context_tokens = self.rag.select_within_budget(
                result.hits, self.max_context_tokens
            )
            logger.info(
                "Retrieval %.0f ms (moteur %.0f ms) : %d extraits, ~%d tokens de contexte "
                "(budget %d)", result.wall_ms, result.engine_ms, len(hits), context_tokens,
                self.max_context_tokens,
            )
            citations = [CitationDTO.from_hit(h) for h in hits]
            cited = [c.chunk_id for c in citations]
            yield SourcesEvent(sources=citations, retrieval_ms=result.wall_ms,
                               latencies_ms=result.latencies_ms, context_tokens=context_tokens)

            yield StatusEvent(stage="generation", message="Génération de la réponse...")
            tokens = self.llm.stream(query.prompt, format_contexts(hits))
            try:
                async for token in tokens:
                    if ttft_ms is None:
                        ttft_ms = _ms(started)
                    parts.append(token)
                    yield TokenEvent(content=token)
                    if is_disconnected is not None and await is_disconnected():
                        logger.info("Client déconnecté (session %s) : arrêt du LLM", session_id)
                        return  # le finally persiste la réponse partielle (status=cancelled)
            finally:
                with anyio.CancelScope(shield=True):
                    await tokens.aclose()  # ferme la connexion au fournisseur LLM

            total_ms = _ms(started)
            status = "completed"
            message_id = await self._persist(session_id, query.prompt, "".join(parts), cited,
                                             total_ms, ttft_ms, status)
            persisted = True
            yield DoneEvent(session_id=session_id, message_id=message_id, sources=citations,
                            latency_ms=total_ms, total_latency_ms=total_ms, ttft_ms=ttft_ms,
                            retrieval_ms=result.wall_ms, llm_provider=self.llm.name)
        except asyncio.CancelledError:
            status = "cancelled"
            logger.info("Flux annulé (session %s)", session_id)
            raise
        except Exception:
            status = "error"
            logger.exception("Erreur pendant le flux (session %s)", session_id)
            yield ErrorEvent(code="internal_error", message=USER_ERROR)
        finally:
            if not persisted:
                await self._persist(session_id, query.prompt, "".join(parts), cited,
                                    _ms(started), ttft_ms, status)
            if self.tracer is not None:
                with anyio.CancelScope(shield=True):
                    await self.tracer.write(self._trace(query, session_id, result, context_tokens,
                                                        len(parts), ttft_ms, _ms(started), status))

    def _trace(self, query: QueryRequest, session_id: str, result: RetrievalResult | None,
               context_tokens: int, fragments: int, ttft_ms: float | None, total_ms: float,
               status: str) -> dict:
        return {
            "session_id": session_id,
            "prompt": query.prompt,
            "filters": query.filters.to_engine() if query.filters else None,
            "status": status,
            "llm_provider": self.llm.name,
            "llm_model": self.llm.model,
            "latencies_ms": result.latencies_ms if result else {},
            "retrieval_ms": result.wall_ms if result else None,
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "context_tokens": context_tokens,
            "generated_fragments": fragments,
            "candidates_before_rerank": [hit_summary(h) for h in result.candidates] if result
            else [],
            "final_after_rerank": [hit_summary(h) for h in result.hits] if result else [],
        }

    async def _persist(self, session_id: str, prompt: str, response: str, cited: list[str],
                       latency_ms: float, ttft_ms: float | None, status: str) -> str | None:
        """Écrit la ligne chat_messages. Protégé de l'annulation : le client peut être parti."""
        message_id = uuid.uuid4()
        with anyio.CancelScope(shield=True), anyio.move_on_after(PERSIST_TIMEOUT_S) as scope:
            try:
                async with self.db.sessionmaker() as session:
                    if await session.get(ChatSession, session_id) is None:
                        session.add(ChatSession(id=session_id))
                        try:
                            await session.flush()
                        except IntegrityError:  # créée au même moment par une autre requête
                            await session.rollback()
                    session.add(ChatMessage(
                        id=message_id, session_id=session_id, prompt=prompt, response=response,
                        cited_chunk_ids=cited, latency_ms=latency_ms, ttft_ms=ttft_ms,
                        status=status,
                    ))
                    await session.commit()
                logger.info("Message %s enregistré (%s, session %s)", message_id, status,
                            session_id)
                return str(message_id)
            except Exception as exc:  # la BDD ne doit jamais casser le flux
                logger.error("Persistance impossible (session %s) : %s", session_id,
                             type(exc).__name__)
                return None
        if scope.cancelled_caught:
            logger.error("Persistance abandonnée après %.0f s (session %s)", PERSIST_TIMEOUT_S,
                         session_id)
        return None
