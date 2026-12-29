"""Wrapper RAG async et streamers LLM (clients factices : aucun appel réseau)."""
import asyncio
import threading
from types import SimpleNamespace

from app.core.config import Settings
from app.services import llm as llm_mod
from app.services.rag_async import AsyncRAGService
from tests.fakes import HITS, FakeEngine


async def test_search_runs_engine_in_a_thread():
    seen = {}

    class ThreadEngine(FakeEngine):
        def search_with_trace(self, *args, **kwargs):
            seen["thread"] = threading.current_thread() is not threading.main_thread()
            return super().search_with_trace(*args, **kwargs)

    rag = AsyncRAGService(ThreadEngine(), candidates=12)
    result = await rag.search("résultat net", {"societe": "biat"}, top_k=1)
    assert seen["thread"] is True
    assert [h["id"] for h in result.hits] == ["chunk-29"]
    assert result.latencies_ms["rerank"] == 30.0 and result.engine_ms == 47.1
    assert rag.engine.calls[-1] == ("résultat net", 1, {"societe": "biat"}, 12)


async def test_search_does_not_block_event_loop():
    class SlowEngine(FakeEngine):
        def search_with_trace(self, *args, **kwargs):
            import time
            time.sleep(0.2)  # calcul CPU simulé, dans le thread
            return super().search_with_trace(*args, **kwargs)

    rag = AsyncRAGService(SlowEngine())
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(ticker())
    await rag.search("q")
    task.cancel()
    assert ticks >= 10  # la boucle a continué de tourner pendant la recherche


async def test_warmup_success_and_failure():
    rag = AsyncRAGService(FakeEngine())
    await rag.warmup()
    assert rag.warmed_up and rag.warmup_error is None
    bad = AsyncRAGService(FakeEngine(fail=True))
    await bad.warmup()
    assert not bad.warmed_up and bad.warmup_error == "RuntimeError"


async def test_status_helpers_and_budget():
    rag = AsyncRAGService(FakeEngine())
    assert await rag.qdrant_status() == {"collection": "bvmt_test", "points_count": 372}
    assert rag.models_status() == {"embedder": True, "reranker": True, "bm25": True}
    kept, tokens = rag.select_within_budget(HITS, max_tokens=16)
    assert len(kept) == 1 and tokens == rag.estimate_tokens(kept)
    kept, _ = rag.select_within_budget(HITS, max_tokens=10_000)
    assert len(kept) == 2


def test_format_contexts_uses_parent_and_source():
    text = llm_mod.format_contexts(HITS)
    assert text.startswith("[1] [BIAT_2024.pdf, p. 29]\nCompte de résultat")
    assert "[2] [BIAT_2024.pdf, p. 30]\nProduit net bancaire" in text


async def test_fake_llm_streams_deterministic_answer():
    fake = llm_mod.FakeLLM(delay=0)
    tokens = [t async for t in fake.stream("q", llm_mod.format_contexts(HITS))]
    answer = "".join(tokens)
    assert len(tokens) > 5 and "[BIAT_2024.pdf, p. 29]" in answer
    assert "".join([t async for t in fake.stream("q", "")]) == llm_mod.NOT_FOUND


def test_build_llm_selection():
    def build(**kw):
        return llm_mod.build_llm(Settings(_env_file=None, **kw))

    assert build(llm_provider="fake").name == "fake"
    no_key = build(llm_provider="openai")
    assert no_key.name == "fake" and "aucune clé" in no_key.reason
    no_model = build(llm_provider="mistral", mistral_api_key="k")
    assert no_model.name == "fake" and "LLM_MODEL" in no_model.reason


class _AsyncIter:
    def __init__(self, items):
        self.items = list(items)
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.items:
            raise StopAsyncIteration
        return self.items.pop(0)

    async def close(self):
        self.closed = True


async def test_openai_streamer_parses_deltas_and_closes():
    def chunk(text):
        return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])

    stream = _AsyncIter([chunk("Bon"), chunk(None), SimpleNamespace(choices=[]), chunk("jour")])
    captured = {}

    async def create(**kwargs):
        captured.update(kwargs)
        return stream

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    streamer = llm_mod.OpenAIStreamer("m", client=client)
    assert [t async for t in streamer.stream("q", "ctx")] == ["Bon", "jour"]
    assert stream.closed and captured["stream"] is True
    assert captured["messages"][0]["content"] == llm_mod.SYSTEM_PROMPT


async def test_mistral_streamer_parses_events():
    def event(text):
        return SimpleNamespace(data=SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=text))]))

    async def stream_async(**kwargs):
        return _AsyncIter([event("Sa"), event(""), event("lut")])

    client = SimpleNamespace(chat=SimpleNamespace(stream_async=stream_async))
    streamer = llm_mod.MistralStreamer("m", client=client)
    assert [t async for t in streamer.stream("q", "ctx")] == ["Sa", "lut"]


class _AnthropicStream:
    def __init__(self, texts, stop_reason="end_turn"):
        self.text_stream = _AsyncIter(texts)
        self.stop_reason = stop_reason

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get_final_message(self):
        return SimpleNamespace(stop_reason=self.stop_reason)


async def test_anthropic_streamer_streams_and_handles_refusal():
    captured = {}

    def make(stop_reason):
        def stream(**kwargs):
            captured.update(kwargs)
            return _AnthropicStream(["Bon", "jour"], stop_reason)
        return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=stream)))

    ok = llm_mod.AnthropicStreamer("claude-opus-5-5", client=make("end_turn"))
    assert [t async for t in ok.stream("q", "ctx")] == ["Bon", "jour"]
    assert captured["fallbacks"] == "default" and captured["system"] == llm_mod.SYSTEM_PROMPT

    refused = llm_mod.AnthropicStreamer("claude-opus-5-5", client=make("refusal"))
    try:
        [t async for t in refused.stream("q", "ctx")]
    except RuntimeError as exc:
        assert "Refus" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("refus non signalé")
