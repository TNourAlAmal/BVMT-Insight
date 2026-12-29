"""DTOs Pydantic v2 : contraintes, alias des filtres, union discriminée, schéma JSON non vide."""
import json
import uuid

import pytest
from pydantic import TypeAdapter, ValidationError

from app.schemas.chat import (
    ChunkCitation,
    CitationDTO,
    MetadataFilters,
    QueryRequest,
    StreamChunkDTO,
    StreamEventDTO,
)


def test_minimal_request_generates_uuid_session():
    req = QueryRequest(prompt="  Quel résultat net ?  ")
    assert req.prompt == "Quel résultat net ?"
    uuid.UUID(req.session_id)
    assert req.top_k == 5


@pytest.mark.parametrize("prompt", ["", "ab", "   a  ", "x" * 2001])
def test_prompt_length_rejected(prompt):
    with pytest.raises(ValidationError):
        QueryRequest(prompt=prompt)


@pytest.mark.parametrize("session_id", ["test-123", str(uuid.uuid4()), "A_b-9"])
def test_session_id_accepted(session_id):
    assert QueryRequest(prompt="abc", session_id=session_id).session_id == session_id


@pytest.mark.parametrize("session_id", ["bad id", "x" * 65, "é", "a/b", ""])
def test_session_id_rejected(session_id):
    with pytest.raises(ValidationError):
        QueryRequest(prompt="abc", session_id=session_id)


@pytest.mark.parametrize("top_k", [0, 11])
def test_top_k_bounds(top_k):
    with pytest.raises(ValidationError):
        QueryRequest(prompt="abc", top_k=top_k)


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        QueryRequest(prompt="abc", promt="typo")


def test_filters_accept_english_aliases():
    f = MetadataFilters.model_validate({"company": "biat", "year": 2024, "doc_type": "rapport"})
    assert f.to_engine() == {"societe": "biat", "exercice": 2024, "category": "rapport"}
    f = MetadataFilters.model_validate({"societe": "biat", "lang": "fr"})
    assert f.to_engine() == {"societe": "biat", "lang": "fr"}


@pytest.mark.parametrize("bad", [{"lang": "de"}, {"exercice": 1800}, {"unknown": 1}])
def test_filters_rejected(bad):
    with pytest.raises(ValidationError):
        MetadataFilters.model_validate(bad)


def test_citation_from_hit_truncates_snippet():
    hit = {"id": "c1", "source": "BIAT_2024.pdf", "page": 29, "societe": "biat",
           "exercice": 2024, "content": "mot " * 200, "score_rrf": 0.03, "score_cross": 4.2}
    cit = CitationDTO.from_hit(hit)
    assert cit.chunk_id == "c1" and cit.page == 29 and cit.score_cross == 4.2
    assert len(cit.snippet) <= 301 and cit.snippet.endswith("…")
    assert ChunkCitation is CitationDTO


def test_stream_union_discriminates_on_type():
    adapter = TypeAdapter(StreamChunkDTO)
    assert type(adapter.validate_python({"type": "token", "content": "x"})).__name__ == "TokenEvent"
    with pytest.raises(ValidationError):
        adapter.validate_python({"type": "unknown"})
    assert StreamEventDTO is StreamChunkDTO


def _walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def test_json_schemas_have_no_empty_object():
    schemas = [QueryRequest.model_json_schema(), TypeAdapter(StreamChunkDTO).json_schema()]
    for schema in schemas:
        props = [n["properties"] for n in _walk(schema) if "properties" in n]
        assert props and all(props), json.dumps(schema)[:300]
    req = QueryRequest.model_json_schema()
    assert req["properties"]["prompt"]["minLength"] == 3
    assert req["properties"]["top_k"]["maximum"] == 10


def test_citation_keeps_the_exact_full_chunk_next_to_the_short_snippet():
    text = "| Fonds | Montant |\n| :-- | --: |\n" + "| Industrie | 10 000 |\n" * 40
    cit = CitationDTO.from_hit({"id": "c1", "content": text})
    assert cit.content == text and len(cit.snippet) < len(text)
