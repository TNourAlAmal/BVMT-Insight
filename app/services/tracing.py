"""Traces MLOps : une ligne JSON par requête RAG (fichier JSONL), sans service externe.

Contenu d'une trace (cf. séance 3, « Ce que capture une trace de RAG ») : entrée utilisateur et
session, latences par étape (encodage, dense, BM25, RRF, reranking), candidats avant reranking et
Top-k après, taille du contexte envoyé au LLM, TTFT, latence totale, nombre de fragments générés,
fournisseur et modèle LLM, statut final.

L'écriture part dans un thread (`asyncio.to_thread`) et ses erreurs sont avalées : la télémétrie
ne bloque jamais l'event loop et ne casse jamais la réponse. Le format JSONL se relit avec pandas
(`pd.read_json(path, lines=True)`) ou s'importe dans Langfuse/MLflow plus tard.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def hit_summary(hit: dict[str, Any]) -> dict[str, Any]:
    """Champs utiles d'un extrait (le texte complet n'est pas recopié dans la trace)."""
    return {
        "chunk_id": str(hit.get("id")),
        "doc_id": hit.get("doc_id"),
        "page": hit.get("page"),
        "score_dense": hit.get("score_dense"),
        "score_sparse": hit.get("score_sparse"),
        "score_rrf": hit.get("score_rrf"),
        "score_cross": hit.get("score_cross"),
    }


class TraceWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()  # deux requêtes peuvent écrire en même temps

    def _append(self, line: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    async def write(self, record: dict[str, Any]) -> None:
        record = {"timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"), **record}
        try:
            line = json.dumps(record, ensure_ascii=False, default=str)
            await asyncio.to_thread(self._append, line)
        except Exception as exc:  # la télémétrie ne doit jamais casser le flux
            logger.warning("Trace non écrite : %s", type(exc).__name__)
