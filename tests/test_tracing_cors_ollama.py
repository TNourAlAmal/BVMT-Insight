"""Traces MLOps JSONL, CORS pour le frontend et fournisseur LLM local Ollama (sans réseau)."""
import json

import httpx
import pytest

from app.core.config import Settings
from app.services import llm as llm_mod
from app.services.tracing import TraceWriter
from tests.fakes import FakeEngine, ScriptedLLM

URL = "/api/v1/chat/stream"
BODY = {"prompt": "Quel est le résultat net de l'exercice 2024 ?", "session_id": "trace-1"}


async def test_each_request_writes_one_trace_with_rerank_stages(make_client, tmp_path):
    path = tmp_path / "traces.jsonl"
    async with make_client(trace_file=str(path)) as client:
        resp = await client.post(URL, json=BODY)
    assert resp.status_code == 200
    lines = path.read_text("utf-8").splitlines()
    assert len(lines) == 1
    trace = json.loads(lines[0])
    assert trace["prompt"] == BODY["prompt"] and trace["status"] == "completed"
    assert trace["llm_provider"] == "scripted" and trace["generated_fragments"] == 5
    assert set(trace["latencies_ms"]) == {"encode", "dense", "sparse", "rrf", "rerank"}
    assert trace["candidates_before_rerank"] and trace["final_after_rerank"]
    assert trace["final_after_rerank"][0]["page"] == 29
    assert trace["ttft_ms"] is not None and trace["total_ms"] >= trace["ttft_ms"]
    assert "content" not in json.dumps(trace["final_after_rerank"])  # pas de texte recopié


async def test_failed_request_is_traced_with_error_status(make_client, tmp_path):
    path = tmp_path / "traces.jsonl"
    async with make_client(engine=FakeEngine(fail=True), trace_file=str(path)) as client:
        await client.post(URL, json=BODY)
    trace = json.loads(path.read_text("utf-8"))
    assert trace["status"] == "error" and trace["final_after_rerank"] == []


async def test_trace_write_failure_never_breaks_the_stream(make_client, tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")  # un fichier là où il faudrait un dossier : l'écriture échoue
    async with make_client(trace_file=str(blocker / "traces.jsonl")) as client:
        resp = await client.post(URL, json=BODY)
    assert resp.status_code == 200 and '"type":"done"' in resp.text.replace(" ", "")


async def test_trace_writer_appends_lines(tmp_path):
    writer = TraceWriter(tmp_path / "sub" / "t.jsonl")
    await writer.write({"a": 1})
    await writer.write({"a": 2})
    rows = [json.loads(x) for x in (tmp_path / "sub" / "t.jsonl").read_text("utf-8").splitlines()]
    assert [r["a"] for r in rows] == [1, 2] and all("timestamp" in r for r in rows)


async def test_cors_preflight_allows_the_frontend_origin(make_client):
    async with make_client() as client:
        resp = await client.options(URL, headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        })
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == "http://localhost:3000"


async def test_cors_rejects_an_unknown_origin(make_client):
    async with make_client() as client:
        resp = await client.options(URL, headers={
            "Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in resp.headers


def ollama_client(lines: list[dict], seen: list[dict]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        body = "\n".join(json.dumps(x) for x in lines) + "\n"
        return httpx.Response(200, content=body.encode())

    return httpx.AsyncClient(base_url="http://ollama", transport=httpx.MockTransport(handler))


async def test_ollama_streamer_yields_message_contents_and_sends_context():
    seen: list[dict] = []
    lines = [{"message": {"content": "812 "}, "done": False},
             {"message": {"content": "MD"}, "done": False}, {"done": True}]
    streamer = llm_mod.OllamaStreamer("qwen2.5:3b", client=ollama_client(lines, seen))
    out = [t async for t in streamer.stream("Résultat net ?", "[1] [BIAT_2024.pdf, p. 29]\n812")]
    assert out == ["812 ", "MD"]
    assert seen[0]["model"] == "qwen2.5:3b" and seen[0]["stream"] is True
    assert seen[0]["messages"][0]["content"] == llm_mod.SYSTEM_PROMPT
    assert "BIAT_2024.pdf, p. 29" in seen[0]["messages"][1]["content"]


async def test_ollama_error_line_raises():
    streamer = llm_mod.OllamaStreamer("absent", client=ollama_client([{"error": "model not found"}],
                                                                     []))
    with pytest.raises(RuntimeError, match="model not found"):
        _ = [t async for t in streamer.stream("q", "c")]


def test_build_llm_ollama_needs_no_key_and_has_a_default_model():
    llm = llm_mod.build_llm(Settings(_env_file=None, llm_provider="ollama"))
    assert isinstance(llm, llm_mod.OllamaStreamer) and llm.model == "llama3.2:3b"
    custom = llm_mod.build_llm(Settings(_env_file=None, llm_provider="ollama",
                                        llm_model="qwen3:4b"))
    assert custom.model == "qwen3:4b"


async def test_scripted_llm_unchanged_by_tracing(make_client, tmp_path):
    llm = ScriptedLLM()
    async with make_client(llm=llm, trace_file=str(tmp_path / "t.jsonl")) as client:
        await client.post(URL, json=BODY)
    assert llm.calls and llm.calls[0][0] == BODY["prompt"]
