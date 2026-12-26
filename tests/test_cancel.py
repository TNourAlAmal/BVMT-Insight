"""Annulation : client déconnecté en cours de flux -> LLM fermé, réponse partielle enregistrée."""
import asyncio
import json

import pytest
from sqlalchemy import select

from app.db.session import Database
from app.main import create_app
from app.models.chat import ChatMessage
from app.schemas.chat import QueryRequest
from app.services.chat_service import ChatService
from app.services.rag_async import AsyncRAGService
from tests.conftest import make_settings
from tests.fakes import FakeEngine, ScriptedLLM

TOKENS = [f"mot{i} " for i in range(50)]


async def _service(llm):
    db = Database("sqlite+aiosqlite:///:memory:")
    await db.create_all()
    return ChatService(AsyncRAGService(FakeEngine()), llm, db), db


async def _rows(db):
    async with db.sessionmaker() as session:
        return (await session.execute(select(ChatMessage))).scalars().all()


async def test_disconnect_check_stops_llm_and_persists_partial():
    llm = ScriptedLLM(TOKENS)
    service, db = await _service(llm)
    tokens_seen = 0

    async def is_disconnected():
        return tokens_seen >= 2

    events = []
    async for event in service.stream(QueryRequest(prompt="abc", session_id="c1"),
                                      is_disconnected):
        events.append(event)
        tokens_seen += event.type == "token"
    assert [e.type for e in events][-1] == "token" and tokens_seen == 2
    assert llm.closed is True
    (row,) = await _rows(db)
    assert row.status == "cancelled" and row.response == "mot0 mot1 "
    assert row.cited_chunk_ids == ["chunk-29", "chunk-30"]


async def test_task_cancellation_persists_partial():
    llm = ScriptedLLM(TOKENS, delay=0.02)
    service, db = await _service(llm)
    first_token = asyncio.Event()

    async def consume():
        async for event in service.stream(QueryRequest(prompt="abc", session_id="c2")):
            if event.type == "token":
                first_token.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(first_token.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    (row,) = await _rows(db)
    assert row.status == "cancelled" and row.response.startswith("mot0")
    assert llm.closed is True


async def test_http_disconnect_through_sse_stack():
    """Vraie déconnexion ASGI pendant le flux : sse-starlette annule le générateur."""
    llm = ScriptedLLM(TOKENS, delay=0.02)
    app = create_app(make_settings(), engine=FakeEngine(), llm=llm)
    body = json.dumps({"prompt": "abc", "session_id": "c3"}).encode()
    pending = [{"type": "http.request", "body": body, "more_body": False}]
    gone = asyncio.Event()
    chunks: list[bytes] = []

    async def receive():
        if pending:
            return pending.pop(0)
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
            if b'"type":"token"' in message.get("body", b""):
                gone.set()  # le client ferme l'onglet après le premier token

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": "POST", "path": "/api/v1/chat/stream",
             "raw_path": b"/api/v1/chat/stream", "query_string": b"", "root_path": "",
             "headers": [(b"content-type", b"application/json")], "scheme": "http",
             "client": ("127.0.0.1", 5000), "server": ("test", 80)}
    async with app.router.lifespan_context(app):
        await asyncio.wait_for(app(scope, receive, send), 5)
        rows = await _rows(app.state.db)
    streamed = b"".join(chunks)
    assert b'"type":"done"' not in streamed
    assert llm.closed is True
    assert len(rows) == 1 and rows[0].status == "cancelled"
    assert 0 < len(rows[0].response.split()) < len(TOKENS)


class SlowEngine(FakeEngine):
    """Recherche lente dans le thread, et compte les recherches simultanées."""

    def __init__(self):
        super().__init__()
        self.active = self.max_active = 0

    def search_with_trace(self, *args, **kwargs):
        import time

        self.active += 1
        self.max_active = max(self.max_active, self.active)
        time.sleep(0.3)  # dans le thread du moteur, pas dans la boucle
        self.active -= 1
        return super().search_with_trace(*args, **kwargs)


async def test_lock_held_until_thread_finishes_after_cancel():
    engine = SlowEngine()
    rag = AsyncRAGService(engine)
    first = asyncio.create_task(rag.search("q1"))
    await asyncio.sleep(0.05)
    first.cancel()
    second = asyncio.create_task(rag.search("q2"))
    with pytest.raises(asyncio.CancelledError):
        await first
    await second
    assert engine.max_active == 1  # jamais deux recherches en même temps
