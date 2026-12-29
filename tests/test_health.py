"""/health : 200 quand tout répond, 503 sinon, sans fuite de clé ni de message interne."""
from tests.fakes import FakeEngine


async def test_health_ok(make_client):
    async with make_client() as client:
        resp = await client.get("/health")
    data = resp.json()
    assert resp.status_code == 200 and data["status"] == "ok"
    assert set(data["components"]) == {"api", "qdrant", "postgres", "models", "llm"}
    assert data["components"]["qdrant"]["detail"] == {"collection": "bvmt_test",
                                                       "points_count": 372}
    assert data["components"]["postgres"]["ok"] is True
    assert all(c["latency_ms"] is not None for k, c in data["components"].items()
               if k in {"qdrant", "postgres"})


async def test_health_degraded_when_qdrant_down(make_client):
    async with make_client(engine=FakeEngine(qdrant_fail=True)) as client:
        resp = await client.get("/health")
    data = resp.json()
    assert resp.status_code == 503 and data["status"] == "degraded"
    assert data["components"]["qdrant"] == {**data["components"]["qdrant"], "ok": False,
                                            "error": "ConnectionError"}
    assert "qdrant down" not in resp.text


async def test_health_degraded_when_models_not_loaded(make_client):
    engine = FakeEngine()
    engine._embedder = None
    async with make_client(engine=engine) as client:
        data = (await client.get("/health")).json()
    assert data["components"]["models"]["ok"] is False
    assert data["components"]["models"]["detail"]["embedder"] is False


async def test_health_reports_llm_fallback_without_key(make_client):
    async with make_client(llm=None, llm_provider="openai", anthropic_api_key="sk-secret",
                           warmup_on_startup=True) as client:
        resp = await client.get("/health")
    llm = resp.json()["components"]["llm"]
    assert llm["detail"]["provider"] == "fake"
    assert llm["detail"]["configured_provider"] == "openai"
    assert "aucune clé" in llm["detail"]["fallback_reason"]
    assert "sk-secret" not in resp.text
