"""DTOs transverses : format d'erreur uniforme et état de santé."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    code: str = Field(..., examples=["validation_error"])
    message: str = Field(..., examples=["Requête invalide."])
    details: list[dict[str, Any]] | None = Field(
        None, description="Champs en erreur (422 uniquement) ; jamais de détail interne en 500."
    )


class ErrorResponse(BaseModel):
    error: ErrorBody
    request_id: str | None = Field(None, description="Identique à l'en-tête X-Request-ID.")


class ComponentHealth(BaseModel):
    ok: bool
    latency_ms: float | None = Field(None, ge=0)
    detail: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    components: dict[str, ComponentHealth] = Field(
        ..., description="api, qdrant, postgres, models, llm."
    )
