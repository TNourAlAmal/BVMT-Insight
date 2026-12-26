"""GET /api/v1/sessions/{session_id}/messages : preuve que les échanges sont enregistrés."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db
from app.models.chat import ChatMessage, ChatSession
from app.schemas.chat import SESSION_ID_PATTERN, MessageDTO, SessionMessagesResponse
from app.schemas.common import ErrorResponse

router = APIRouter(prefix="/api/v1/sessions", tags=["sessions"])


@router.get("/{session_id}/messages", response_model=SessionMessagesResponse,
            responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
            summary="Historique d'une session (du plus ancien au plus récent)")
async def list_messages(
    session_id: Annotated[str, Path(pattern=SESSION_ID_PATTERN, examples=["test-123"])],
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> SessionMessagesResponse:
    if await db.get(ChatSession, session_id) is None:
        raise HTTPException(status_code=404, detail="Session inconnue.")
    rows = (await db.execute(
        select(ChatMessage).where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at).limit(limit)
    )).scalars().all()
    messages = [MessageDTO.model_validate(r) for r in rows]
    return SessionMessagesResponse(session_id=session_id, count=len(messages), messages=messages)
