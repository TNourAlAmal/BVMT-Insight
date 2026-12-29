"""Choix du matériel pour les modèles locaux (embeddings et reranker).

MODEL_DEVICE = auto (défaut) : GPU NVIDIA s'il est utilisable, sinon CPU
               cpu | cuda    : choix forcé
Sur GPU, les poids sont chargés en demi-précision (fp16) : bge-m3 et bge-reranker-base tiennent
ensemble dans 4 Go de mémoire vidéo.
"""
from __future__ import annotations

import os
from typing import Any

DEVICES = ("auto", "cpu", "cuda")


def resolve_device() -> str:
    requested = (os.getenv("MODEL_DEVICE") or "auto").strip().lower()
    if requested not in DEVICES:
        raise ValueError(f"MODEL_DEVICE={requested!r} invalide (valeurs : {', '.join(DEVICES)})")
    if requested == "cpu":
        return "cpu"
    try:
        import torch

        available = torch.cuda.is_available()
    except ImportError:  # CI : torch n'est pas installé
        available = False
    if requested == "cuda" and not available:
        raise RuntimeError("MODEL_DEVICE=cuda, mais PyTorch ne voit aucun GPU utilisable")
    return "cuda" if available else "cpu"


def model_load_kwargs() -> dict[str, Any]:
    """Arguments de chargement ; vide sur CPU (comportement par défaut de la bibliothèque)."""
    if resolve_device() == "cpu":
        return {}
    import torch

    return {"device": "cuda", "model_kwargs": {"dtype": torch.float16}}
