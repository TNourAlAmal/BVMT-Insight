"""Persistance : chaque flux écrit une ligne `chat_messages` (réponse agrégée + ids des chunks)."""
from sqlalchemy import select

from app.models.chat import ChatMessage, ChatSession
from tests.conftest import parse_sse

URL = "/api/v1/chat/stream"


async def test_stream_writes_chat_message_row(make_client):
    async with make_client() as client:
        done = parse_sse((await client.post(URL, json={"prompt": "Résultat net ?",
                                                       "session_id": "test-123"})).text)[-1]
        async with client.app.state.db.sessionmaker() as session:
            rows = (await session.execute(select(ChatMessage))).scalars().all()
            assert await session.get(ChatSession, "test-123") is not None
    assert len(rows) == 1
    row = rows[0]
    assert str(row.id) == done["message_id"] and row.session_id == "test-123"
    assert row.prompt == "Résultat net ?"
    assert row.response == "Résultat net : 812 MD [BIAT_2024.pdf, p. 29]"
    assert row.cited_chunk_ids == ["chunk-29", "chunk-30"]
    assert row.status == "completed" and row.latency_ms == done["latency_ms"]
    assert row.ttft_ms == done["ttft_ms"]
    assert ChatMessage.__tablename__ == "chat_messages"


async def test_history_endpoint_lists_messages_in_order(make_client):
    async with make_client() as client:
        for prompt in ("Première question", "Deuxième question"):
            await client.post(URL, json={"prompt": prompt, "session_id": "s-1"})
        resp = await client.get("/api/v1/sessions/s-1/messages")
        missing = await client.get("/api/v1/sessions/inconnue/messages")
        invalid = await client.get("/api/v1/sessions/bad id/messages")
    data = resp.json()
    assert resp.status_code == 200 and data["count"] == 2
    assert [m["prompt"] for m in data["messages"]] == ["Première question", "Deuxième question"]
    assert data["messages"][0]["cited_chunk_ids"] == ["chunk-29", "chunk-30"]
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"
    assert invalid.status_code == 422


async def test_database_failure_does_not_break_stream(make_client):
    async with make_client() as client:
        await client.app.state.db.dispose()
        client.app.state.chat_service.db.sessionmaker = _broken_sessionmaker
        events = parse_sse((await client.post(URL, json={"prompt": "abc"})).text)
    assert events[-1]["type"] == "done" and events[-1]["message_id"] is None


def _broken_sessionmaker():
    raise ConnectionError("db down")
