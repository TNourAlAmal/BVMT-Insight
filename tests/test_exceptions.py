"""Handlers globaux : 422 et 500 au même format JSON, request_id, aucun détail interne."""


async def _boom():
    raise RuntimeError("secret database password in /etc/app")


async def test_422_uniform_format(make_client):
    async with make_client() as client:
        resp = await client.post("/api/v1/chat/stream", json={"prompt": ""})
    body = resp.json()
    assert resp.status_code == 422
    assert set(body) == {"error", "request_id"}
    assert body["error"]["code"] == "validation_error"
    assert body["error"]["details"][0]["loc"] == ["body", "prompt"]
    assert body["request_id"] == resp.headers["x-request-id"]


async def test_422_invalid_session_and_malformed_json(make_client):
    async with make_client() as client:
        bad_session = await client.post("/api/v1/chat/stream",
                                        json={"prompt": "abc", "session_id": "pas valide!"})
        malformed = await client.post("/api/v1/chat/stream", content=b"{not json",
                                      headers={"content-type": "application/json"})
    assert bad_session.status_code == 422
    assert bad_session.json()["error"]["details"][0]["loc"] == ["body", "session_id"]
    assert malformed.status_code == 422
    assert malformed.json()["error"]["code"] == "validation_error"


async def test_500_hides_internals_and_keeps_request_id(make_client):
    async with make_client(routes=[("/boom", _boom)]) as client:
        resp = await client.get("/boom", headers={"X-Request-ID": "demo-42"})
    body = resp.json()
    assert resp.status_code == 500
    assert body == {"error": {"code": "internal_error", "message": "Erreur interne du serveur.",
                              "details": None}, "request_id": "demo-42"}
    assert resp.headers["x-request-id"] == "demo-42"
    assert "secret" not in resp.text


async def test_404_uniform_and_invalid_request_id_replaced(make_client):
    async with make_client() as client:
        resp = await client.get("/nope", headers={"X-Request-ID": "bad id\nwith newline"})
    assert resp.status_code == 404 and resp.json()["error"]["code"] == "not_found"
    assert len(resp.headers["x-request-id"]) == 32


async def test_openapi_has_no_empty_schema(make_client):
    async with make_client() as client:
        spec = (await client.get("/openapi.json")).json()
    schemas = spec["components"]["schemas"]
    for name in ("QueryRequest", "CitationDTO", "StreamChunkDTO", "TokenEvent", "DoneEvent",
                 "ErrorResponse", "HealthResponse", "SessionMessagesResponse"):
        assert schemas[name], name
    empty = [n for n, s in schemas.items() if s in ({}, {"type": "object"})]
    assert empty == []
    sse = spec["paths"]["/api/v1/chat/stream"]["post"]["responses"]["200"]["content"]
    assert "text/event-stream" in sse
