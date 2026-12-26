"""Mesure réelle du streaming SSE côté client : TTFB, TTFT et latence totale.

  TTFB  = délai jusqu'au premier événement SSE reçu (le `status` "Recherche...")
  TTFT  = délai jusqu'au premier événement `token` (premier morceau de réponse)
  total = délai jusqu'à l'événement `done`

Les temps sont mesurés par le client (httpx async, time.perf_counter) ; on affiche aussi le
découpage serveur (retrieval et ses étapes) pour savoir où part le temps.

  python scripts/bench_stream.py                      # 5 requêtes l'une après l'autre
  python scripts/bench_stream.py --concurrent 10      # 10 requêtes simultanées (asyncio.gather)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = [
    "Quelle est la rentabilité opérationnelle ?",
    "Quel est le résultat net de l'exercice 2024 ?",
    "Quel est le montant du capital social ?",
    "Comment évolue le produit net bancaire ?",
    "Quel est le total des dépôts de la clientèle ?",
]


async def one_request(client: httpx.AsyncClient, url: str, prompt: str, session: str) -> dict:
    started = time.perf_counter()
    ttfb = ttft = None
    sources: dict = {}
    done: dict = {}
    tokens = 0
    async with client.stream("POST", url, json={"prompt": prompt, "session_id": session}) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            now = (time.perf_counter() - started) * 1000
            event = json.loads(line[6:])
            ttfb = ttfb if ttfb is not None else now
            if event["type"] == "sources":
                sources = event
            elif event["type"] == "token":
                tokens += 1
                ttft = ttft if ttft is not None else now
            elif event["type"] in {"done", "error"}:
                done = event
    return {
        "prompt": prompt,
        "ttfb_ms": round(ttfb or 0, 1),
        "ttft_ms": round(ttft, 1) if ttft is not None else None,
        "total_ms": round((time.perf_counter() - started) * 1000, 1),
        "tokens": tokens,
        "end": done.get("type"),
        "server_ttft_ms": done.get("ttft_ms"),
        "server_total_ms": done.get("total_latency_ms"),
        "retrieval_ms": sources.get("retrieval_ms"),
        "engine_latencies_ms": sources.get("latencies_ms"),
        "llm": done.get("llm_provider"),
    }


def summary(rows: list[dict], key: str) -> str:
    values = [r[key] for r in rows if r[key] is not None]
    if not values:
        return f"{key}: non mesuré"
    return f"{key}: médiane {statistics.median(values):.0f} ms, max {max(values):.0f} ms"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000/api/v1/chat/stream")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--concurrent", type=int, default=0,
                        help="nombre de requêtes simultanées (0 = séquentiel)")
    parser.add_argument("--out", default=str(ROOT / "docs" / "journaux" / "bench_stream.json"))
    args = parser.parse_args()

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
        wall = time.perf_counter()
        if args.concurrent:
            jobs = [one_request(client, args.url, QUESTIONS[i % len(QUESTIONS)], f"bench-c{i}")
                    for i in range(args.concurrent)]
            rows = list(await asyncio.gather(*jobs))
            mode = f"{args.concurrent} requêtes simultanées"
        else:
            rows = [await one_request(client, args.url, QUESTIONS[i % len(QUESTIONS)],
                                      f"bench-s{i}") for i in range(args.n)]
            mode = f"{args.n} requêtes séquentielles"
        wall_ms = (time.perf_counter() - wall) * 1000

    print(f"\n{mode} (durée totale {wall_ms:.0f} ms)")
    print("| # | TTFB ms | TTFT ms | total ms | retrieval ms | tokens | fin |")
    print("| -: | -: | -: | -: | -: | -: | :- |")
    for i, r in enumerate(rows, 1):
        print(f"| {i} | {r['ttfb_ms']:.0f} | {r['ttft_ms'] or 0:.0f} | {r['total_ms']:.0f} | "
              f"{r['retrieval_ms'] or 0:.0f} | {r['tokens']} | {r['end']} |")
    for key in ("ttfb_ms", "ttft_ms", "total_ms", "retrieval_ms"):
        print(summary(rows, key))
    ttfts = [r["ttft_ms"] for r in rows if r["ttft_ms"] is not None]
    if ttfts:
        verdict = "atteinte" if statistics.median(ttfts) < 500 else "NON atteinte"
        print(f"Cible TTFT < 500 ms (médiane) : {verdict}")
    print("Détail moteur (1re requête) :", rows[0]["engine_latencies_ms"])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"mode": mode, "wall_ms": round(wall_ms, 1), "rows": rows},
                              ensure_ascii=False, indent=2), "utf-8")
    print(f"Détail écrit : {out}")


if __name__ == "__main__":
    asyncio.run(main())
