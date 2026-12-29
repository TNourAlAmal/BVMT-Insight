"""Doublures de test partagées : moteur RAG, client Qdrant et LLM sans réseau ni modèle."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

HITS = [
    {"id": "chunk-29", "doc_id": "BIAT_2024", "source": "BIAT_2024.pdf", "page": 29,
     "societe": "biat", "exercice": 2024, "lang": "fr", "chunk_type": "table",
     "category": "rapport_annuel", "content": "Résultat net de l'exercice 2024 : 812 MD.",
     "parent_content": "Compte de résultat. Résultat net de l'exercice 2024 : 812 MD.",
     "score_rrf": 0.032, "score_cross": 5.1},
    {"id": "chunk-30", "doc_id": "BIAT_2024", "source": "BIAT_2024.pdf", "page": 30,
     "societe": "biat", "exercice": 2024, "lang": "fr", "chunk_type": "text",
     "category": "rapport_annuel", "content": "Produit net bancaire en hausse.",
     "parent_content": None, "score_rrf": 0.030, "score_cross": 2.0},
]


class FakeQdrant:
    def __init__(self, fail: bool = False):
        self.fail = fail

    def get_collection(self, name):
        if self.fail:
            raise ConnectionError("qdrant down")
        return SimpleNamespace(points_count=372)


class FakeEngine:
    """Imite HybridRAGEngine.search_with_trace / estimate_context_tokens (synchrone)."""

    collection_name = "bvmt_test"

    def __init__(self, hits=None, fail: bool = False, qdrant_fail: bool = False):
        self.hits = HITS if hits is None else hits
        self.fail = fail
        self.calls: list[tuple] = []
        self.client = FakeQdrant(qdrant_fail)
        self._embedder = object()
        self._reranker = SimpleNamespace(_model=object())
        self.bm25 = object()

    def search_with_trace(self, query, final_top_k=5, filters=None, candidates=20):
        self.calls.append((query, final_top_k, filters, candidates))
        if self.fail:
            raise RuntimeError("secret internal failure /path/to/file.py")
        final = self.hits[:final_top_k]
        lat = {"encode": 10.0, "dense": 5.0, "sparse": 2.0, "rrf": 0.1, "rerank": 30.0}
        return {"query": query, "final": final, "fused": final, "dense": [], "sparse": [],
                "latencies_ms": lat, "total_ms": sum(lat.values())}

    @staticmethod
    def estimate_context_tokens(hits, use_parent=True):
        return round(sum(len(h.get("parent_content") or h.get("content") or "")
                         for h in hits) / 4)


class ScriptedLLM:
    """LLM factice : émet des tokens fixés, peut échouer ou attendre entre les tokens."""

    name = "scripted"
    model = "scripted-1"

    def __init__(self, tokens=("Résultat ", "net ", ": ", "812 MD ", "[BIAT_2024.pdf, p. 29]"),
                 delay: float = 0.0, fail_after: int | None = None):
        self.tokens = list(tokens)
        self.delay = delay
        self.fail_after = fail_after
        self.closed = False
        self.calls: list[tuple[str, str]] = []

    async def stream(self, question, contexts):
        self.calls.append((question, contexts))
        try:
            for i, tok in enumerate(self.tokens):
                if self.fail_after is not None and i == self.fail_after:
                    raise RuntimeError("provider exploded with secret details")
                await asyncio.sleep(self.delay)
                yield tok
        finally:
            self.closed = True
