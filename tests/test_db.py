"""Config et base async : conversion d'URL, création des tables, aller-retour d'un message."""
import pytest
from sqlalchemy import inspect, select

from app.core.config import Settings, to_async_url
from app.db.session import Database
from app.models.chat import ChatMessage, ChatSession


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgresql://u:p@h:5432/d", "postgresql+asyncpg://u:p@h:5432/d"),
        ("postgres://u:p@h/d", "postgresql+asyncpg://u:p@h/d"),
        ("postgresql+psycopg2://u:p@h/d", "postgresql+asyncpg://u:p@h/d"),
        ("postgresql+asyncpg://u:p@h/d", "postgresql+asyncpg://u:p@h/d"),
        ("sqlite+aiosqlite:///:memory:", "sqlite+aiosqlite:///:memory:"),
    ],
)
def test_to_async_url(url, expected):
    assert to_async_url(url) == expected


def test_settings_convert_url_and_empty_values():
    s = Settings(
        _env_file=None,
        database_url="postgresql://u:p@h/d",
        rag_collection="  ",
        llm_model="",
        llm_provider="OpenAI",
    )
    assert s.database_url.startswith("postgresql+asyncpg://")
    assert s.rag_collection is None and s.llm_model is None
    assert s.llm_provider == "openai"
    assert s.api_key_for("openai") is None


def test_api_key_for_reads_secret_without_exposing_it():
    s = Settings(_env_file=None, anthropic_api_key="sk-test")
    assert s.api_key_for("anthropic") == "sk-test"
    assert "sk-test" not in repr(s)


async def test_create_tables_and_roundtrip():
    db = Database("sqlite+aiosqlite:///:memory:")
    await db.create_all()
    await db.ping()
    async with db.engine.connect() as conn:
        tables = await conn.run_sync(lambda c: inspect(c).get_table_names())
    assert {"chat_sessions", "chat_messages"} <= set(tables)

    async with db.sessionmaker() as session:
        session.add(ChatSession(id="test-123"))
        session.add(ChatMessage(session_id="test-123", prompt="q", response="r",
                                cited_chunk_ids=["a", "b"], latency_ms=12.5))
        await session.commit()
    async with db.sessionmaker() as session:
        msg = (await session.execute(select(ChatMessage))).scalar_one()
    assert msg.cited_chunk_ids == ["a", "b"] and msg.status == "completed"
    await db.dispose()
