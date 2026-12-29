"""Endpoint SSE : format `data: {...}\\n\\n`, ordre des événements, filtres, erreurs en flux."""
from tests.conftest import parse_sse
from tests.fakes import FakeEngine, ScriptedLLM

URL = "/api/v1/chat/stream"
BODY = {"prompt": "Quelle est la rentabilité opérationnelle ?", "session_id": "test-123"}


async def test_stream_order_and_format(make_client):
    async with make_client() as client:
        resp = await client.post(URL, json=BODY)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["x-session-id"] == "test-123" and resp.headers["x-request-id"]
    body = resp.text
    assert "\r" not in body and body.endswith("\n\n")
    for block in body.strip("\n").split("\n\n"):
        lines = block.split("\n")
        assert lines[0].startswith("id: ") and lines[1].startswith("data: {")

    events = parse_sse(body)
    types = [e["type"] for e in events]
    assert types[:3] == ["status", "sources", "status"] and types[-1] == "done"
    assert set(types[3:-1]) == {"token"} and len(types[3:-1]) == 5
    assert events[0] == {"type": "status", "stage": "retrieval", "message": "Recherche..."}

    sources = events[1]["sources"]
    assert [s["chunk_id"] for s in sources] == ["chunk-29", "chunk-30"]
    assert sources[0]["source"] == "BIAT_2024.pdf" and sources[0]["page"] == 29
    assert events[1]["latencies_ms"]["rerank"] == 30.0 and events[1]["context_tokens"] > 0

    done = events[-1]
    assert done["latency_ms"] == done["total_latency_ms"] > 0
    assert 0 < done["ttft_ms"] <= done["latency_ms"]
    assert done["session_id"] == "test-123" and done["message_id"]
    assert done["llm_provider"] == "scripted" and len(done["sources"]) == 2


async def test_filters_and_top_k_reach_engine(make_client):
    engine = FakeEngine()
    llm = ScriptedLLM()
    async with make_client(engine=engine, llm=llm) as client:
        body = {**BODY, "top_k": 1, "filters": {"company": "biat", "year": 2024}}
        events = parse_sse((await client.post(URL, json=body)).text)
    assert engine.calls[-1][1:3] == (1, {"societe": "biat", "exercice": 2024})
    assert len(events[1]["sources"]) == 1
    question, contexts = llm.calls[-1]
    assert question == BODY["prompt"] and contexts.startswith("[1] [BIAT_2024.pdf, p. 29]")


async def test_get_variant_and_generated_session(make_client):
    async with make_client() as client:
        resp = await client.get(URL, params={"prompt": "résultat net ?", "societe": "biat"})
        bad = await client.get(URL, params={"prompt": "abc", "session_id": "bad id"})
    events = parse_sse(resp.text)
    assert events[-1]["type"] == "done" and len(events[-1]["session_id"]) == 36
    assert bad.status_code == 422
    assert bad.json()["error"]["details"][0]["loc"] == ["query", "session_id"]


async def test_llm_failure_mid_stream_sends_error_event(make_client):
    async with make_client(llm=ScriptedLLM(fail_after=2)) as client:
        resp = await client.post(URL, json=BODY)
        history = (await client.get("/api/v1/sessions/test-123/messages")).json()
    events = parse_sse(resp.text)
    assert [e["type"] for e in events] == ["status", "sources", "status", "token", "token",
                                           "error"]
    assert events[-1]["code"] == "internal_error"
    assert "secret" not in resp.text and "Traceback" not in resp.text
    assert history["messages"][0]["status"] == "error"
    assert history["messages"][0]["response"] == "Résultat net "


async def test_engine_failure_sends_error_without_internals(make_client):
    async with make_client(engine=FakeEngine(fail=True)) as client:
        resp = await client.post(URL, json=BODY)
    events = parse_sse(resp.text)
    assert [e["type"] for e in events] == ["status", "error"]
    assert "/path/to" not in resp.text and "secret" not in resp.text


async def test_no_hits_still_answers(make_client):
    async with make_client(engine=FakeEngine(hits=[]), llm=ScriptedLLM(("Rien",))) as client:
        events = parse_sse((await client.post(URL, json=BODY)).text)
    assert events[1]["sources"] == [] and events[-1]["type"] == "done"


async def test_get_reconnect_with_last_event_id_returns_204(make_client):
    async with make_client() as client:
        resp = await client.get("/api/v1/chat/stream", params={"prompt": "abc"},
                                headers={"Last-Event-ID": "57"})
    assert resp.status_code == 204
    assert resp.content == b""


async def test_get_query_constraints_in_openapi(make_client):
    async with make_client() as client:
        spec = (await client.get("/openapi.json")).json()
    get_op = spec["paths"]["/api/v1/chat/stream"]["get"]
    params = {p["name"]: p["schema"] for p in get_op["parameters"]}
    assert params["prompt"]["minLength"] == 3 and params["top_k"]["maximum"] == 10
