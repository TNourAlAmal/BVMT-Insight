"""Test de bout en bout ASYNCHRONE contre l'API réellement lancée (Qdrant, PostgreSQL, modèles).

Contrairement à `pytest` (moteur, LLM et base simulés), ce script parle à la vraie pile :
  1. GET  /health                    -> 200, Qdrant et PostgreSQL joignables
  2. POST /api/v1/chat/stream        -> ordre status -> sources -> token... -> done
  3. POST avec prompt vide           -> 422 au format d'erreur uniforme
  4. annulation en cours de flux     -> connexion coupée, puis message `cancelled` en base
  5. GET  /api/v1/sessions/{id}/messages -> les deux échanges sont enregistrés

Prérequis : docker compose up -d ; uvicorn app.main:app --port 8000
  python scripts/e2e_smoke.py [--base-url http://localhost:8000]
Code de sortie 0 si tout passe, 1 sinon.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid

import httpx

QUESTION = "Quel est le loyer mensuel de l'immeuble HEXAGONE ?"


def sse_events(lines: list[str]) -> list[dict]:
    return [json.loads(line[len("data: "):]) for line in lines if line.startswith("data: ")]


async def stream_until(client: httpx.AsyncClient, body: dict, stop_after_tokens: int | None):
    """Lit le flux ; coupe la connexion après `stop_after_tokens` tokens (annulation client)."""
    events, tokens, started, ttft = [], 0, time.perf_counter(), None
    async with client.stream("POST", "/api/v1/chat/stream", json=body) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[len("data: "):])
            events.append(event)
            if event["type"] == "token":
                tokens += 1
                ttft = ttft or (time.perf_counter() - started) * 1000
                if stop_after_tokens is not None and tokens >= stop_after_tokens:
                    break  # sortir du `async with` ferme la connexion : le serveur voit la coupure
            if event["type"] in ("done", "error"):
                break
    return events, ttft, (time.perf_counter() - started) * 1000


async def main(base_url: str) -> int:
    session = f"e2e-{uuid.uuid4().hex[:8]}"
    checks: list[tuple[str, bool, str]] = []
    timeout = httpx.Timeout(10.0, read=None)  # le 1er token peut prendre longtemps sur CPU
    async with httpx.AsyncClient(base_url=base_url, timeout=timeout) as client:
        health = (await client.get("/health")).json()
        llm = health.get("components", {}).get("llm", {}).get("detail") or {}
        checks.append(("health", health.get("status") in ("ok", "degraded"),
                       f"status={health.get('status')} llm={llm.get('provider')}"))

        events, ttft, total = await stream_until(client, {"prompt": QUESTION,
                                                          "session_id": session}, None)
        types = [e["type"] for e in events]
        ordered = (types[:2] == ["status", "sources"] and "token" in types
                   and types[-1] == "done")
        sources = next((e["sources"] for e in events if e["type"] == "sources"), [])
        pages = [f"{s.get('doc_id')} p.{s.get('page')}" for s in sources]
        checks.append(("stream order", ordered, f"{len(events)} événements, TTFT client "
                       f"{ttft or 0:.0f} ms, total {total:.0f} ms, sources {pages}"))

        bad = await client.post("/api/v1/chat/stream", json={"prompt": "", "session_id": session})
        checks.append(("422", bad.status_code == 422
                       and bad.json().get("error", {}).get("code") == "validation_error",
                       f"HTTP {bad.status_code}"))

        events, _, _ = await stream_until(client, {"prompt": QUESTION, "session_id": session}, 2)
        checks.append(("cancel", any(e["type"] == "token" for e in events),
                       f"coupé après {sum(e['type'] == 'token' for e in events)} tokens"))

        statuses: list[str] = []
        for _ in range(20):  # la réponse partielle est enregistrée juste après la coupure
            await asyncio.sleep(0.5)
            history = await client.get(f"/api/v1/sessions/{session}/messages")
            if history.status_code == 200:
                statuses = [m["status"] for m in history.json()["messages"]]
                if len(statuses) >= 2:
                    break
        checks.append(("history", statuses[:1] == ["completed"] and "cancelled" in statuses,
                       f"statuts en base : {statuses}"))

    for name, ok, detail in checks:
        print(f"{'OK ' if ok else 'KO '} {name:<13} {detail}")
    failed = [n for n, ok, _ in checks if not ok]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} vérifications passées")
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    sys.exit(asyncio.run(main(parser.parse_args().base_url)))
