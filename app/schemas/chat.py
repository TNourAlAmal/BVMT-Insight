"""DTOs Pydantic v2 de l'API chat : requête, citations, événements SSE, historique.

Les noms des filtres et des citations reprennent ceux du payload Qdrant (`rag/payload.py`) :
societe, exercice, category, lang. Les noms anglais de la consigne (company, year, doc_type) sont
acceptés en entrée comme alias.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"  # un UUID (hex + tirets) respecte aussi ce motif
SNIPPET_CHARS = 300


class MetadataFilters(BaseModel):
    """Filtres appliqués à la fois à Qdrant (dense) et à l'index BM25 (sparse)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    societe: str | None = Field(
        None,
        min_length=1,
        max_length=64,
        validation_alias=AliasChoices("societe", "company"),
        description="Société émettrice (payload `societe`, minuscules). Alias : `company`.",
        examples=["biat"],
    )
    exercice: int | None = Field(
        None,
        ge=1990,
        le=2100,
        validation_alias=AliasChoices("exercice", "year"),
        description="Exercice comptable (payload `exercice`). Alias : `year`.",
        examples=[2024],
    )
    category: str | None = Field(
        None,
        min_length=1,
        max_length=64,
        validation_alias=AliasChoices("category", "doc_type"),
        description="Catégorie du document = sous-dossier de data/raw. Alias : `doc_type`.",
        examples=["rapport_annuel"],
    )
    lang: Literal["fr", "ar", "en"] | None = Field(
        None, description="Langue du chunk détectée à l'ingestion.", examples=["fr"]
    )

    def to_engine(self) -> dict[str, Any]:
        """Dictionnaire attendu par HybridRAGEngine (clés du payload, valeurs non nulles)."""
        return self.model_dump(exclude_none=True)


class QueryRequest(BaseModel):
    """Question posée au moteur RAG, avec la session de conversation."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "examples": [
                {"prompt": "Quelle est la rentabilité opérationnelle ?", "session_id": "test-123"},
                {
                    "prompt": "Quel est le résultat net de l'exercice 2024 ?",
                    "session_id": "demo-biat",
                    "filters": {"societe": "biat", "exercice": 2024, "lang": "fr"},
                    "top_k": 5,
                },
            ]
        },
    )

    prompt: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Question en langage naturel (espaces de bord retirés avant contrôle).",
        examples=["Quelle est la rentabilité opérationnelle ?"],
    )
    session_id: str | None = Field(
        None,
        validate_default=True,  # le validateur génère l'UUID même quand le champ est omis
        pattern=SESSION_ID_PATTERN,
        description="UUID ou identifiant libre [A-Za-z0-9_-]{1,64} ; un UUID est généré si absent.",
        examples=["test-123"],
    )
    filters: MetadataFilters | None = Field(
        None, description="Filtres de métadonnées optionnels."
    )
    top_k: int = Field(5, ge=1, le=10, description="Nombre d'extraits gardés après reranking.")

    @field_validator("session_id")
    @classmethod
    def _default_session(cls, value: str | None) -> str:
        return value or str(uuid.uuid4())


class CitationDTO(BaseModel):
    """Un extrait retenu par le moteur (champs réels d'un `Hit` de rag/retrieval.py)."""

    chunk_id: str = Field(..., description="Identifiant du point Qdrant (= du chunk).")
    doc_id: str | None = Field(None, description="Nom du document sans extension.")
    source: str | None = Field(None, description="Fichier source.", examples=["BIAT_2024.pdf"])
    page: int | None = Field(None, ge=1, description="Page (1 = première page).")
    societe: str | None = Field(None, examples=["biat"])
    exercice: int | None = Field(None, examples=[2024])
    category: str | None = None
    lang: str | None = Field(None, examples=["fr"])
    chunk_type: str | None = Field(None, description="text ou table.", examples=["table"])
    score_rrf: float | None = Field(None, description="Score de fusion RRF (dense + BM25).")
    score_cross: float | None = Field(None, description="Score du Cross-Encoder (reranking).")
    snippet: str = Field(..., max_length=SNIPPET_CHARS + 1, description="Début du chunk.")
    content: str = Field("", description="Texte exact et complet du chunk indexé dans Qdrant.")

    @classmethod
    def from_hit(cls, hit: dict[str, Any]) -> CitationDTO:
        content = " ".join(str(hit.get("content") or "").split())
        snippet = content if len(content) <= SNIPPET_CHARS else content[:SNIPPET_CHARS] + "…"
        return cls(
            chunk_id=str(hit["id"]),
            doc_id=hit.get("doc_id"),
            source=hit.get("source"),
            page=hit.get("page"),
            societe=hit.get("societe"),
            exercice=hit.get("exercice"),
            category=hit.get("category"),
            lang=hit.get("lang"),
            chunk_type=hit.get("chunk_type"),
            score_rrf=hit.get("score_rrf"),
            score_cross=hit.get("score_cross"),
            snippet=snippet,
            content=str(hit.get("content") or ""),
        )


# --------------------------------------------------------------------------- événements SSE
class StatusEvent(BaseModel):
    type: Literal["status"] = "status"
    stage: Literal["retrieval", "generation"] = Field(..., description="Étape en cours.")
    message: str = Field(..., examples=["Recherche..."])


class SourcesEvent(BaseModel):
    type: Literal["sources"] = "sources"
    sources: list[CitationDTO] = Field(
        ..., description="Extraits retenus, envoyés avant la réponse."
    )
    retrieval_ms: float = Field(..., ge=0, description="Durée du retrieval (attente comprise).")
    latencies_ms: dict[str, float] = Field(
        default_factory=dict, description="Détail mesuré par le moteur : encode, dense, sparse..."
    )
    context_tokens: int = Field(..., ge=0, description="Estimation des tokens envoyés au LLM.")


class TokenEvent(BaseModel):
    type: Literal["token"] = "token"
    content: str = Field(..., description="Fragment de la réponse.")


class DoneEvent(BaseModel):
    type: Literal["done"] = "done"
    session_id: str
    message_id: str | None = Field(
        None, description="Ligne chat_messages créée (None si échec BDD)."
    )
    sources: list[CitationDTO]
    latency_ms: float = Field(..., ge=0, description="Durée totale (nom de la consigne).")
    total_latency_ms: float = Field(..., ge=0, description="Même valeur (nom de la fiche).")
    ttft_ms: float | None = Field(None, ge=0, description="Délai jusqu'au 1er token.")
    retrieval_ms: float = Field(..., ge=0)
    llm_provider: str = Field(..., examples=["fake"])


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    code: str = Field(..., examples=["internal_error"])
    message: str = Field(..., description="Message destiné à l'utilisateur, sans détail interne.")


StreamChunkDTO = Annotated[
    StatusEvent | SourcesEvent | TokenEvent | DoneEvent | ErrorEvent,
    Field(discriminator="type"),
]
# Noms utilisés par la consigne
StreamEventDTO = StreamChunkDTO
ChunkCitation = CitationDTO


# --------------------------------------------------------------------------- historique
class MessageDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    prompt: str
    response: str
    cited_chunk_ids: list[str]
    latency_ms: float | None
    ttft_ms: float | None
    status: Literal["completed", "cancelled", "error"]
    created_at: datetime


class SessionMessagesResponse(BaseModel):
    session_id: str
    count: int = Field(..., ge=0)
    messages: list[MessageDTO]
