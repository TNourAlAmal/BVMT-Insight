"""Application FastAPI : lifespan (ressources créées une fois), routes, erreurs, middleware.

Lancement : uvicorn app.main:app --reload --port 8000   (ou uvicorn main:app depuis la racine)
"""
from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from pydantic import TypeAdapter

from app.api.v1 import chat, health, sessions
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import setup_logging
from app.core.middleware import RequestIDMiddleware
from app.db.session import Database
from app.schemas.chat import StreamChunkDTO
from app.services.chat_service import ChatService
from app.services.llm import LLMStreamer, build_llm
from app.services.rag_async import AsyncRAGService
from app.services.tracing import TraceWriter

logger = logging.getLogger("app")
VERSION = "0.1.0"


def create_app(settings: Settings | None = None, *, engine: Any = None,
               llm: LLMStreamer | None = None, database: Database | None = None) -> FastAPI:
    """`engine`, `llm` et `database` sont injectables (tests) ; sinon créés depuis la config."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging(settings.log_level)
        app.state.started_at = time.monotonic()
        db = database or Database(settings.database_url, settings.db_echo)
        try:
            await db.create_all()
        except Exception as exc:  # l'API démarre quand même ; /health signalera PostgreSQL
            logger.error("PostgreSQL indisponible au démarrage : %s", type(exc).__name__)
        if engine is None:
            from app.services.rag_engine import HybridRAGEngine

            rag_engine = HybridRAGEngine(collection_name=settings.rag_collection)
        else:
            rag_engine = engine
        rag = AsyncRAGService(rag_engine, settings.rag_candidates)
        if settings.warmup_on_startup:
            await rag.warmup()  # modèles + index BM25 chargés une fois, pas à chaque requête
        streamer = llm or build_llm(settings)
        app.state.db, app.state.rag, app.state.llm = db, rag, streamer
        tracer = TraceWriter(settings.trace_file) if settings.trace_file else None
        app.state.chat_service = ChatService(rag, streamer, db, settings.max_context_tokens,
                                             tracer)
        logger.info("API prête : collection=%s, LLM=%s (%s)", rag.collection, streamer.name,
                    streamer.model)
        try:
            yield
        finally:
            await db.dispose()

    app = FastAPI(
        title="BVMT-Insight API",
        version=VERSION,
        description="RAG hybride sur les publications financières de la Bourse de Tunis : "
                    "réponses en streaming SSE avec citations (document, page).",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.add_middleware(RequestIDMiddleware)
    # Le frontend (localhost:3000) appelle l'API (localhost:8000) : autre origine => CORS.
    # X-Request-ID exposé pour que l'interface puisse l'afficher dans un message d'erreur.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(sessions.router)

    def openapi() -> dict[str, Any]:
        """Ajoute les schémas des événements SSE (non déduits d'un response_model)."""
        if app.openapi_schema is None:
            schema = get_openapi(title=app.title, version=app.version,
                                 description=app.description, routes=app.routes)
            events = TypeAdapter(StreamChunkDTO).json_schema(
                ref_template="#/components/schemas/{model}")
            components = schema.setdefault("components", {}).setdefault("schemas", {})
            components.update(events.pop("$defs", {}))
            components["StreamChunkDTO"] = events
            app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = openapi
    return app


app = create_app()
