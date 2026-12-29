"""Génération en streaming : une interface, trois fournisseurs cloud, Ollama (local) et un faux.

Sans clé pour le fournisseur choisi (ou avec LLM_PROVIDER=fake), on bascule sur FakeLLM : la démo
fonctionne sans coût et les tests n'appellent jamais de vrai LLM.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any, Protocol

from app.core.config import Settings

logger = logging.getLogger(__name__)

NOT_FOUND = "Information non trouvée dans les documents fournis."
DEFAULT_MODELS = {"anthropic": "claude-opus-5-5", "ollama": "llama3.2:3b"}

SYSTEM_PROMPT = f"""Tu es un analyste financier spécialisé dans les sociétés cotées à la Bourse
de Tunis.
Règles :
1. Réponds UNIQUEMENT à partir des extraits fournis, sans connaissance extérieure.
2. Termine chaque phrase factuelle par sa source au format [document, p. N]. Recopie les montants
   exactement, avec leur unité.
3. Si les extraits ne contiennent pas la réponse, dis-le en une phrase (en français :
   « {NOT_FOUND} »).
4. Réponds dans la langue de la question (français, arabe ou anglais), en cinq phrases au plus."""


def format_contexts(hits: list[dict[str, Any]]) -> str:
    """Extraits numérotés avec leur source ; le parent (contexte large) est envoyé au LLM."""
    blocks = []
    for i, hit in enumerate(hits, start=1):
        text = hit.get("parent_content") or hit.get("content") or ""
        source = hit.get("source") or hit.get("doc_id")
        blocks.append(f"[{i}] [{source}, p. {hit.get('page')}]\n{text}")
    return "\n\n".join(blocks)


def user_message(question: str, contexts: str) -> str:
    return f"Extraits :\n{contexts or '(aucun extrait)'}\n\nQuestion : {question}"


class LLMStreamer(Protocol):
    name: str
    model: str

    def stream(self, question: str, contexts: str) -> AsyncIterator[str]: ...


class FakeLLM:
    """Réponse déterministe construite à partir du premier extrait, émise mot par mot."""

    name = "fake"

    def __init__(self, delay: float = 0.01, reason: str | None = None):
        self.model = "fake-echo"
        self.delay = delay
        self.reason = reason  # pourquoi on est en mode fake (affiché par /health)

    def answer(self, contexts: str) -> str:
        if not contexts.strip():
            return NOT_FOUND
        header, _, body = contexts.partition("\n")
        source = header.split("] ", 1)[-1]  # "[BIAT_2024.pdf, p. 29]"
        words = " ".join(body.split()[:40])
        return f"(Réponse simulée, sans LLM) D'après {source} : {words} … {source}"

    async def stream(self, question: str, contexts: str) -> AsyncIterator[str]:
        for i, word in enumerate(self.answer(contexts).split(" ")):
            await asyncio.sleep(self.delay)  # non bloquant : rend la main à l'event loop
            yield word if i == 0 else " " + word


class OpenAIStreamer:
    name = "openai"

    def __init__(self, model: str, api_key: str | None = None, max_tokens: int = 1024,
                 client: Any = None):
        self.model, self.max_tokens = model, max_tokens
        if client is None:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=api_key)
        self.client = client

    async def stream(self, question: str, contexts: str) -> AsyncIterator[str]:
        response = await self.client.chat.completions.create(
            model=self.model,
            max_completion_tokens=self.max_tokens,
            stream=True,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": user_message(question, contexts)}],
        )
        try:
            async for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        finally:
            await response.close()  # annulation : on ferme la connexion HTTP au fournisseur


class AnthropicStreamer:
    name = "anthropic"

    def __init__(self, model: str, api_key: str | None = None, max_tokens: int = 1024,
                 client: Any = None):
        self.model, self.max_tokens = model, max_tokens
        if client is None:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic(api_key=api_key)
        self.client = client

    async def stream(self, question: str, contexts: str) -> AsyncIterator[str]:
        # Effort "low" : Q&A courte, on privilégie le temps du 1er token. Repli serveur sur un
        # autre modèle si le modèle refuse (même réglage que scripts/evaluate_ragas.py).
        async with self.client.beta.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message(question, contexts)}],
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            async for text in stream.text_stream:
                yield text
            final = await stream.get_final_message()
        if final.stop_reason == "refusal":
            raise RuntimeError(f"Refus du modèle ({self.model})")


class MistralStreamer:
    name = "mistral"

    def __init__(self, model: str, api_key: str | None = None, max_tokens: int = 1024,
                 client: Any = None):
        self.model, self.max_tokens = model, max_tokens
        if client is None:
            from mistralai import Mistral

            client = Mistral(api_key=api_key)
        self.client = client

    async def stream(self, question: str, contexts: str) -> AsyncIterator[str]:
        response = await self.client.chat.stream_async(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": user_message(question, contexts)}],
        )
        async for event in response:
            delta = event.data.choices[0].delta.content if event.data.choices else None
            if delta:
                yield delta


class OllamaStreamer:
    """LLM local servi par Ollama (API HTTP /api/chat, réponse NDJSON en streaming), sans clé."""

    name = "ollama"

    def __init__(self, model: str, base_url: str = "http://localhost:11434",
                 max_tokens: int = 1024, client: Any = None):
        self.model, self.max_tokens = model, max_tokens
        if client is None:
            import httpx

            # pas de délai de lecture : sur CPU, le 1er token d'un modèle local peut tarder
            client = httpx.AsyncClient(base_url=base_url, timeout=httpx.Timeout(10.0, read=None))
        self.client = client

    async def stream(self, question: str, contexts: str) -> AsyncIterator[str]:
        payload = {
            "model": self.model,
            "stream": True,
            "options": {"num_predict": self.max_tokens, "temperature": 0},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": user_message(question, contexts)}],
        }
        # `async with` : si le client SSE se déconnecte, la connexion à Ollama est fermée aussi
        async with self.client.stream("POST", "/api/chat", json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("error"):
                    raise RuntimeError(f"Ollama : {event['error']}")
                content = (event.get("message") or {}).get("content")
                if content:
                    yield content
                if event.get("done"):
                    break


STREAMERS = {"openai": OpenAIStreamer, "anthropic": AnthropicStreamer, "mistral": MistralStreamer}


def build_llm(settings: Settings) -> LLMStreamer:
    """Fournisseur selon LLM_PROVIDER ; FakeLLM si 'fake', clé absente ou modèle absent."""
    provider = settings.llm_provider
    if provider == "fake":
        return FakeLLM(reason="LLM_PROVIDER=fake")
    if provider == "ollama":  # local : pas de clé, modèle par défaut si LLM_MODEL est vide
        return OllamaStreamer(settings.llm_model or DEFAULT_MODELS["ollama"],
                              base_url=settings.ollama_base_url,
                              max_tokens=settings.llm_max_tokens)
    key = settings.api_key_for(provider)
    if key is None:
        reason = f"aucune clé pour {provider} : bascule sur fake"
        logger.warning("LLM : %s", reason)
        return FakeLLM(reason=reason)
    model = settings.llm_model or DEFAULT_MODELS.get(provider)
    if not model:
        reason = f"LLM_MODEL obligatoire pour {provider} : bascule sur fake"
        logger.warning("LLM : %s", reason)
        return FakeLLM(reason=reason)
    return STREAMERS[provider](model, api_key=key, max_tokens=settings.llm_max_tokens)
