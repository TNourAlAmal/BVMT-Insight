"""Fixtures API : application complète, SQLite async en mémoire, moteur et LLM factices."""
from __future__ import annotations

import json
from contextlib import asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app
from tests.fakes import FakeEngine, ScriptedLLM


@pytest.fixture(autouse=True)
def _isolate_from_local_env(monkeypatch):
    """rag.config charge le .env du poste dans os.environ : les tests ne doivent pas en dépendre
    (même résultat en local et en CI, où il n'y a pas de .env)."""
    for name in ("LLM_PROVIDER", "LLM_MODEL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                 "MISTRAL_API_KEY", "OLLAMA_BASE_URL", "TRACE_FILE", "CORS_ORIGINS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MODEL_DEVICE", "cpu")  # pas de GPU en CI


def make_settings(**overrides) -> Settings:
    values = {"database_url": "sqlite+aiosqlite:///:memory:", "warmup_on_startup": False,
              "sse_ping_seconds": 0, "llm_provider": "fake", "trace_file": None,
              **overrides}
    return Settings(_env_file=None, **values)


@pytest.fixture
def make_client():
    @asynccontextmanager
    async def _make(engine=None, llm=..., routes=(), **settings):
        # llm=None : l'application choisit le fournisseur depuis la config (build_llm)
        app = create_app(make_settings(**settings), engine=engine or FakeEngine(),
                         llm=ScriptedLLM() if llm is ... else llm)
        for path, endpoint in routes:
            app.add_api_route(path, endpoint)
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app, raise_app_exceptions=False)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                client.app = app
                yield client

    return _make


def parse_sse(body: str) -> list[dict]:
    """Découpe un corps SSE en événements JSON (les commentaires `:` sont ignorés)."""
    events = []
    for block in body.split("\n\n"):
        data = [line[len("data: "):] for line in block.split("\n") if line.startswith("data: ")]
        if data:
            events.append(json.loads("\n".join(data)))
    return events
