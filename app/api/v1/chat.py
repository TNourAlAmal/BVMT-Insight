"""POST/GET /api/v1/chat/stream : réponse en Server-Sent Events.

Chaque événement est une ligne `data: {json}` suivie d'une ligne vide ; le champ `type` du JSON
vaut status, sources, token, done ou error. Un commentaire `: ping` est envoyé toutes les
SSE_PING_SECONDS secondes pour garder la connexion ouverte derrière un proxy.
"""
from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from sse_starlette import EventSourceResponse

from app.api.deps import get_chat_service, get_settings_dep
from app.core.config import Settings
from app.schemas.chat import QueryRequest
from app.schemas.common import ErrorResponse
from app.services.chat_service import ChatService

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

SSE_EXAMPLE = (
    'id: 1\ndata: {"type":"status","stage":"retrieval","message":"Recherche..."}\n\n'
    'id: 2\ndata: {"type":"sources","sources":[{"chunk_id":"…","source":"BIAT_2024.pdf",'
    '"page":29,"score_cross":5.1,"snippet":"…"}],"retrieval_ms":420.0,…}\n\n'
    'id: 4\ndata: {"type":"token","content":"Le résultat net"}\n\n'
    'id: 9\ndata: {"type":"done","latency_ms":1830.2,"total_latency_ms":1830.2,'
    '"ttft_ms":455.0,"sources":[…],…}\n\n'
)
SSE_RESPONSES: dict = {
    200: {
        "description": "Flux SSE ; chaque `data:` est un StreamChunkDTO (champ `type`).",
        "content": {"text/event-stream": {
            "schema": {"$ref": "#/components/schemas/StreamChunkDTO"},
            "example": SSE_EXAMPLE,
        }},
    },
    422: {"model": ErrorResponse, "description": "Requête invalide (format d'erreur uniforme)."},
    500: {"model": ErrorResponse, "description": "Erreur interne (sans détail technique)."},
}


def sse_response(service: ChatService, query: QueryRequest, request: Request,
                 settings: Settings) -> EventSourceResponse:
    async def event_generator():
        # Le générateur ne produit l'événement suivant que lorsque le précédent a été envoyé :
        # si le client lit lentement, l'envoi attend, donc le LLM est lu moins vite (backpressure).
        event_id = 0
        async for event in service.stream(query, request.is_disconnected):
            event_id += 1
            yield {"id": str(event_id), "data": event.model_dump_json()}

    return EventSourceResponse(
        event_generator(),
        ping=settings.sse_ping_seconds,
        sep="\n",
        headers={"X-Session-ID": str(query.session_id), "Cache-Control": "no-cache",
                 "X-Accel-Buffering": "no"},
    )


@router.post("/stream", response_class=EventSourceResponse, responses=SSE_RESPONSES,
             summary="Poser une question (réponse en streaming SSE)")
async def chat_stream(
    query: QueryRequest,
    request: Request,
    service: Annotated[ChatService, Depends(get_chat_service)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> EventSourceResponse:
    """Ordre des événements : status (recherche) → sources → status (génération) → token* → done.
    En cas d'erreur pendant le flux : un événement `error`, puis fermeture."""
    return sse_response(service, query, request, settings)


@router.get("/stream", response_class=EventSourceResponse, response_model=None,
            responses={**SSE_RESPONSES, 204: {"description": "Reconnexion EventSource après "
                                                  "la fin du flux : rien à rejouer."}},
            summary="Même flux en GET (compatible EventSource du navigateur)")
async def chat_stream_get(
    request: Request,
    service: Annotated[ChatService, Depends(get_chat_service)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    prompt: Annotated[str, Query(min_length=3, max_length=2000,
                                 description="Question (3 à 2000 caractères).")],
    session_id: Annotated[str | None, Query(description="UUID ou [A-Za-z0-9_-]{1,64}.")] = None,
    top_k: Annotated[int, Query(ge=1, le=10, description="1 à 10.")] = 5,
    societe: str | None = None,
    exercice: int | None = None,
    category: str | None = None,
    lang: Literal["fr", "ar", "en"] | None = None,
    last_event_id: Annotated[str | None, Header(include_in_schema=False)] = None,
) -> EventSourceResponse | Response:
    """EventSource se reconnecte seul quand le serveur ferme le flux (après `done`) et envoie
    alors `Last-Event-ID`. Sans rejeu implémenté, on répond 204 : la norme SSE dit au navigateur
    d'arrêter de se reconnecter. Évite une 2e génération et une ligne en double."""
    if last_event_id is not None:
        return Response(status_code=204)
    filters = {k: v for k, v in {"societe": societe, "exercice": exercice,
                                 "category": category, "lang": lang}.items() if v is not None}
    try:
        query = QueryRequest.model_validate({"prompt": prompt, "session_id": session_id,
                                             "top_k": top_k, "filters": filters or None})
    except ValidationError as exc:
        raise RequestValidationError(
            [{**e, "loc": ("query", *e["loc"])} for e in exc.errors(include_url=False)]
        ) from None
    return sse_response(service, query, request, settings)
