"""GET /health : état de chaque composant, 200 si tout va bien, 503 sinon."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, Request, Response

from app.schemas.common import ComponentHealth, HealthResponse

router = APIRouter(tags=["health"])
CHECK_TIMEOUT_S = 3.0


async def _timed(check: Callable[[], Awaitable[dict[str, Any] | None]]) -> ComponentHealth:
    started = time.perf_counter()
    try:
        detail = await asyncio.wait_for(check(), CHECK_TIMEOUT_S)
        ok, error = True, None
    except Exception as exc:  # type seul : pas de message interne (hôte, mot de passe...)
        detail, ok, error = None, False, type(exc).__name__
    return ComponentHealth(ok=ok, latency_ms=round((time.perf_counter() - started) * 1000, 1),
                           detail=detail or {}, error=error)


@router.get("/health", response_model=HealthResponse,
            responses={503: {"model": HealthResponse, "description": "Un composant est en échec."}},
            summary="Santé de l'API, de Qdrant, de PostgreSQL, des modèles et du LLM")
async def health(request: Request, response: Response) -> HealthResponse:
    state = request.app.state
    rag, llm, settings = state.rag, state.llm, state.settings

    async def postgres() -> dict[str, Any]:
        await state.db.ping()  # SELECT 1
        return {"query": "SELECT 1"}

    qdrant, pg = await asyncio.gather(_timed(rag.qdrant_status), _timed(postgres))
    models = rag.models_status()
    components = {
        "api": ComponentHealth(ok=True, latency_ms=0.0, detail={
            "environment": settings.environment,
            "uptime_s": round(time.monotonic() - state.started_at, 1)}),
        "qdrant": qdrant,
        "postgres": pg,
        "models": ComponentHealth(ok=all(models.values()), detail={
            **models, "warmup_error": rag.warmup_error},
            error=None if all(models.values()) else "modèles non chargés"),
        "llm": ComponentHealth(ok=True, detail={
            "provider": llm.name, "model": llm.model,
            "configured_provider": settings.llm_provider,
            "fallback_reason": getattr(llm, "reason", None)}),  # jamais la clé
    }
    healthy = all(c.ok for c in components.values())
    response.status_code = 200 if healthy else 503
    return HealthResponse(status="ok" if healthy else "degraded",
                          version=request.app.version, components=components)
