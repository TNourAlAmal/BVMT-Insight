"""Métriques façon Ragas, avec un juge simulé (aucun appel réseau)."""
import json

import pytest

from scripts import evaluate_ragas as er

HITS = [{"doc_id": "BIAT_2024", "source": "BIAT_2024.pdf", "page": 5,
         "content": "loyer mensuel de 69.000 dinars", "parent_content": "Le loyer mensuel de "
         "69.000 dinars H.TVA."}]


def scripted(*replies):
    """Juge simulé : renvoie les réponses dans l'ordre et garde les prompts reçus."""
    queue, seen = list(replies), []

    def call(system, user):
        seen.append((system, user))
        return queue.pop(0)

    call.seen = seen
    return call


def test_generation_prompt_is_strict_and_cites_sources():
    assert "UNIQUEMENT" in er.GENERATION_SYSTEM
    assert "[document, page]" in er.GENERATION_SYSTEM
    assert er.REFUSAL in er.GENERATION_SYSTEM
    llm = scripted("69.000 dinars [BIAT_2024.pdf, p. 5]")
    er.generate_answer(llm, "Quel loyer ?", er.format_contexts(HITS))
    assert "[BIAT_2024.pdf, p. 5]" in llm.seen[0][1]  # la source est fournie au modèle
    assert "H.TVA" in llm.seen[0][1]                  # le parent est envoyé, pas l'enfant


def test_faithfulness_counts_supported_claims():
    judge = scripted('{"claims": ["a", "b"]}', '```json\n{"verdicts": [1, 0]}\n```')
    assert er.faithfulness(judge, "réponse", "ctx") == 0.5


def test_faithfulness_is_undefined_for_a_refusal_without_claims():
    assert er.faithfulness(scripted('{"claims": []}'), er.REFUSAL, "ctx") is None


def test_faithfulness_rejects_mismatched_verdicts():
    with pytest.raises(ValueError):
        er.faithfulness(scripted('{"claims": ["a", "b"]}', '{"verdicts": [1]}'), "r", "c")


def test_answer_relevance_uses_embeddings_and_zero_when_noncommittal():
    judge = scripted('{"questions": ["q1", "q2"], "noncommittal": 0}')

    def embed(texts):
        return [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]][: len(texts)]

    assert er.answer_relevance(judge, embed, "q", "r", n=2) == pytest.approx(0.5)
    evasive = scripted('{"questions": ["q1"], "noncommittal": 1}')
    assert er.answer_relevance(evasive, embed, "q", "r") == 0.0


def test_context_recall_ratio():
    judge = scripted(json.dumps({"sentences": ["s1", "s2", "s3", "s4"],
                                 "verdicts": [1, 1, 1, 0]}))
    assert er.context_recall(judge, "gt", "ctx") == 0.75


def test_missing_key_blocks_measurement(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    assert er.missing_key("anthropic") == "ANTHROPIC_API_KEY"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert er.missing_key("anthropic") is None
    with pytest.raises(ValueError):
        er.missing_key("inconnu")


def test_mean_ignores_undefined_values_and_table_marks_them():
    assert er.mean([1.0, None, 0.5]) == 0.75
    table = er.results_table([{"id": "g1", "faithfulness": None, "answer_relevance": 0.9,
                               "context_recall": 1.0}])
    assert "n/d" in table and "**Moyenne**" in table


def test_ollama_is_keyless_and_judge_requests_json():
    import httpx

    assert er.missing_key("ollama") is None
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": '{"claims": []}'}})

    client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler))
    judge = er.ollama_llm("qwen2.5:3b", "http://ollama", json_mode=True, client=client)
    assert er.faithfulness(judge, er.REFUSAL, "ctx") is None
    assert seen[0]["format"] == "json" and seen[0]["stream"] is False
    gen = er.ollama_llm("qwen2.5:3b", "http://ollama", client=client)
    gen("s", "u")
    assert "format" not in seen[1]
    assert all(call["options"]["num_predict"] > 0 for call in seen)  # jamais sans limite


def test_unusable_judge_reply_is_reported_as_not_measured():
    item = {"id": "g01", "question": "q", "ground_truth": "vérité"}
    row = er.evaluate_item(item, [], lambda s, u: "réponse", lambda s, u: '{"claims": ["a', None)
    assert row["faithfulness"] is None and row["context_recall"] is None
    assert set(row["judge_errors"]) == {"faithfulness", "answer_relevance", "context_recall"}
    assert "| Notes valides | 0/1 | 0/1 | 0/1 |" in er.results_table([row])
